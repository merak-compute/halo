"""Host offload of the lean Glimmer blocks' MLP sets (the adapted gate and up projections a layer's backward reads),
for a row so long that the device cannot keep them all."""
# Host offload of the lean Glimmer blocks' MLP sets (the adapted gate and up projections a layer's backward reads), for
# a row so long that the device cannot keep them all: a set is copied to pinned host memory on a side stream while the
# forward goes on, and copied back one layer ahead of the backward that reads it, instead of being recomputed (two of
# the layer's three widest GEMMs). The copies run over PCIe beside the compute: on an H200, 51.6 GiB/s each way under a
# GEMM, which slowed by 6%.
#
# The pool is pinned on background threads from the first step of a shape that needs it (after the model has loaded and
# the data loader's workers have forked), and each pass offloads as many sets as the pool holds by then, the rest
# recomputed. The values are the same bytes the device would have kept.

from __future__ import annotations

import logging
import threading
import time

import torch

logger = logging.getLogger(__name__)

# Host memory left to the rest of the process beside a pool.
_HOST_MARGIN_BYTES = 48 << 30


_HUGE_PAGE = 2 << 20
_MADV_DONTFORK = 10
# Threads that fault a slot's pages in (pure CPU work, no CUDA call; ~2 GiB/s each with base pages), beside the one
# that registers them.
_TOUCH_THREADS = 8


def _registered_slot(nbytes: int):
    """``(mmap, address, size)`` of ``nbytes`` of anonymous memory faulted in on this thread, for the caller to
    register with CUDA as pinned. ``cudaHostAlloc`` faulted and pinned the same memory under the driver's lock at
    1.7 GiB/s on the scoring host, stalling every other CUDA call; faulting first needs no lock, and registering
    faulted base pages runs at 13.6 GiB/s."""
    import ctypes  # noqa: PLC0415
    import mmap  # noqa: PLC0415

    size = -(-nbytes // _HUGE_PAGE) * _HUGE_PAGE
    region = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    address = ctypes.addressof(ctypes.c_char.from_buffer(region))
    libc = ctypes.CDLL(None)
    # Not inherited by a fork (the data loader's workers): Linux copies DMA-pinned private pages into the child at
    # fork time, which took ~68 s for a 63.5 GiB pool, as cudaHostAlloc's own memory is kept out of forks too.
    libc.madvise(ctypes.c_void_p(address), ctypes.c_size_t(size), ctypes.c_int(_MADV_DONTFORK))
    # Base pages: asking for huge ones (MADV_HUGEPAGE, under the host's defrag=madvise) made the kernel reclaim page
    # cache to assemble them, which evicted the cached checkpoint and slowed the next model load to 2.9 shards/s.
    ctypes.memset(address, 0, size)
    return region, address, size


class HostPool:
    """Pinned host slots of ``slot_bytes`` each, faulted in on side threads and registered one after another."""

    def __init__(self, slot_bytes: int, slots: int):
        self.slot_bytes = slot_bytes
        self.target = slots
        self._buffers: list[torch.Tensor] = []
        self._regions: list = []
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._pin, daemon=True)
        self._thread.start()

    def _pin(self) -> None:
        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

        started = time.perf_counter()
        cudart = torch.cuda.cudart()
        try:
            with ThreadPoolExecutor(max_workers=_TOUCH_THREADS) as pool:
                for region, address, size in pool.map(_registered_slot, [self.slot_bytes] * self.target):
                    error = cudart.cudaHostRegister(address, size, 0)
                    if int(getattr(error, "value", error)) != 0:
                        raise RuntimeError(f"cudaHostRegister returned {error}")
                    buffer = torch.frombuffer(region, dtype=torch.uint8)
                    with self._lock:
                        self._regions.append(region)
                        self._buffers.append(buffer)
        except Exception as error:  # noqa: BLE001 — a pool that stops short offloads fewer sets
            logger.info(f"Lean offload pool stopped at {len(self._buffers)} slots: {type(error).__name__}: {error}")
        logger.info(
            f"Lean offload pool: {len(self._buffers)} slots of {self.slot_bytes / 2**30:.2f} GiB pinned in "
            f"{time.perf_counter() - started:.1f} s."
        )

    def ready(self) -> int:
        with self._lock:
            return len(self._buffers)

    def buffer(self, index: int) -> torch.Tensor:
        with self._lock:
            return self._buffers[index]


_pools: list[HostPool] = []


def start_host_pool(slot_bytes: int, slots: int) -> None:
    """Start pinning a pool once per process (a later, larger request replaces nothing: the first pool stands)."""
    if _pools or slots <= 0 or slot_bytes <= 0 or not torch.cuda.is_available():
        return
    try:
        import psutil  # noqa: PLC0415

        available = psutil.virtual_memory().available
    except Exception:  # noqa: BLE001
        return
    slots = min(slots, max(0, (available - _HOST_MARGIN_BYTES) // slot_bytes))
    if slots <= 0:
        return
    _pools.append(HostPool(slot_bytes, int(slots)))
    logger.info(f"Lean offload pool: pinning {slots} slots of {slot_bytes / 2**30:.2f} GiB on a side thread.")


# Row groups of fewer tokens than this keep every set on an H200 (2048x8's 8192-token groups did): no pool.
OFFLOAD_MIN_TOKENS = 12288


def host_pool(slot_bytes: int) -> HostPool | None:
    """The process's pool when its slots hold ``slot_bytes``, else ``None``."""
    if _pools and _pools[0].slot_bytes >= slot_bytes:
        return _pools[0]
    return None


class _Offloaded:
    __slots__ = ("slot", "shape", "dtype", "saved", "ready", "device_copy")

    def __init__(self, slot: int, shape, dtype, saved):
        self.slot, self.shape, self.dtype, self.saved = slot, shape, dtype, saved
        self.ready = None
        self.device_copy = None


class Offloader:
    """One run's offloads. An offloading layer's pair (gate and up) lives on the device only in one of two ring
    slots, by the layer's parity: the forward's GEMMs write it there and the side stream copies it to the layer's
    host slot; the backward copies it back into the same ring slot one layer ahead of its use. Fixed device buffers,
    so the allocator never holds blocks a copy is still reading (with fresh tensors per layer, reserved memory ran
    17 GiB over allocated, within 1 GiB of the device)."""

    def __init__(self, pool: HostPool):
        self.pool = pool
        self.stream = torch.cuda.Stream()
        self.slots: dict[int, int] = {}
        self._saved: dict[int, _Offloaded] = {}
        self._ring: list[torch.Tensor] = []
        # The side-stream event after which each ring slot's last host copy has read it.
        self._ring_free: list = [None, None]

    def assign(self, layers: list[int]) -> None:
        """The layers that offload, each to its own host slot (as many as the pool holds now)."""
        ready = self.pool.ready()
        self.slots = {layer: slot for slot, layer in enumerate(layers[:ready])}

    def offloads(self, index: int) -> bool:
        return index in self.slots

    def buffers(self, index: int, shape, dtype, device) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The ring slot an offloading layer's forward writes its pair into, once the slot's last copy to the host
        has read it (the current stream waits on the device), or ``None`` for a layer that does not offload."""
        if index not in self.slots:
            return None
        ring = self._ring_slot(index, shape, dtype, device)
        free = self._ring_free[index % 2]
        if free is not None:
            torch.cuda.current_stream().wait_event(free)
        return ring[0], ring[1]

    def save(self, index: int, first: torch.Tensor, second: torch.Tensor) -> None:
        """Copy the layer's pair (its ring slot) to its host slot after the work queued so far, on the side stream."""
        host = self._host_view(self.slots[index], first.shape, first.dtype)
        produced = torch.cuda.Event()
        produced.record()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(produced)
            host[0].copy_(first, non_blocking=True)
            host[1].copy_(second, non_blocking=True)
            saved = torch.cuda.Event()
            saved.record()
        self._ring_free[index % 2] = saved
        self._saved[index] = _Offloaded(self.slots[index], tuple(first.shape), first.dtype, saved)

    def prefetch(self, index: int) -> None:
        """Start copying layer ``index``'s pair back into its ring slot, if it offloaded and has not started."""
        entry = self._saved.get(index)
        if entry is not None and entry.device_copy is None:
            self._copy_back(index, entry)

    def _copy_back(self, index: int, entry: _Offloaded) -> None:
        ring = self._ring_slot(index, entry.shape, entry.dtype, torch.device("cuda", torch.cuda.current_device()))
        # Everything queued so far on the current stream (the last reader of this slot among it) comes first.
        queued = torch.cuda.Event()
        queued.record()
        host = self._host_view(entry.slot, entry.shape, entry.dtype)
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(queued)
            ring.copy_(host, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record()
        entry.device_copy, entry.ready = ring, ready

    def fetch(self, index: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Layer ``index``'s pair in its ring slot (the current stream waits for the copy), or ``None`` if it did not
        offload in this pass."""
        entry = self._saved.pop(index, None)
        if entry is None:
            return None
        if entry.device_copy is None:
            self._copy_back(index, entry)
        torch.cuda.current_stream().wait_event(entry.ready)
        pair = entry.device_copy
        return pair[0], pair[1]

    def reset(self) -> None:
        """Forget a pass's records (an abandoned backward); the copies in flight finish on their own."""
        self._saved.clear()

    def release(self) -> None:
        """Hand the ring back to the allocator (a shape that offloads no more)."""
        torch.cuda.current_stream().wait_stream(self.stream)
        self._ring.clear()
        self._ring_free = [None, None]

    def _ring_slot(self, index: int, shape, dtype, device) -> torch.Tensor:
        shape = (2, *shape)
        if not self._ring or tuple(self._ring[0].shape) != shape or self._ring[0].dtype != dtype:
            self._ring = [torch.empty(shape, dtype=dtype, device=device) for _ in range(2)]
            self._ring_free = [None, None]
        return self._ring[index % 2]

    def _host_view(self, slot: int, shape, dtype) -> torch.Tensor:
        buffer = self.pool.buffer(slot)
        count = 2 * int(torch.Size(shape).numel())
        return buffer[: count * torch.empty((), dtype=dtype).element_size()].view(dtype)[:count].view(2, *shape)
