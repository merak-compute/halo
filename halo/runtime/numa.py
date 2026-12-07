"""NUMA placement of a rank: its threads, and the memory it touches from then on, on the node its GPU hangs off, on
physical cores no other rank of the host runs on. (From the Gemma 4 line's reference change, the fleet's j000153.)"""
# A launcher starts every rank with the whole CPU set, so the scheduler places a rank's main and autograd threads on
# either socket, sometimes on the sibling hyperthread of another rank's busy thread, and the rank's host memory (first
# touched by whichever thread got there) ends up split between the sockets. Every rank waits for the slowest at each
# collective, so one badly placed thread sets the step for all of them. On a 2-socket 8x H200 node (Gemma 4 26B-A4B,
# ep8, 1,024 tokens a rank, a host-bound step): a rank's pages were 21% to 92% on node 0 whichever node its GPU sits
# on, and a memory-bound loop over the other node's memory ran 1.5x slower; a step took 265 to 270 ms against 249 to
# 255 with each rank on its GPU's node; and about one launch in five ran 330 to 400 ms from its first step to its last,
# two ranks' busy threads having landed on one core, which a guest that hides its hyperthreads cannot avoid.

from __future__ import annotations

import ctypes
import logging
import os
import platform
from pathlib import Path

import torch

from halo.env import rank_numa_binding

logger = logging.getLogger(__name__)

# Physical cores a rank is left with at the least: its main thread and its autograd thread each spin on one, beside
# the launcher's helpers and the data workers. A node with fewer per rank leaves its ranks unbound.
_MIN_CORES_PER_RANK = 4
# x86-64's migrate_pages(2); other machines keep the pages they have.
_SYS_MIGRATE_PAGES = {"x86_64": 256}

_bound = False


def _parse_cpu_list(text: str) -> set[int]:
    """The CPUs of a kernel list such as ``0-63,128-191``."""
    cpus: set[int] = set()
    for part in text.strip().split(","):
        if not part:
            continue
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def _gpu_numa_node(device_index: int) -> int | None:
    """The NUMA node of a CUDA device from its PCI address, or None where the kernel reports none (one socket, a
    virtual machine)."""
    properties = torch.cuda.get_device_properties(device_index)
    address = f"{properties.pci_domain_id:04x}:{properties.pci_bus_id:02x}:{properties.pci_device_id:02x}.0"
    node = int(Path(f"/sys/bus/pci/devices/{address}/numa_node").read_text().strip())
    return node if node >= 0 else None


def _ranks_on_this_host() -> int:
    for name in ("LOCAL_WORLD_SIZE", "SLURM_NTASKS_PER_NODE"):
        value = os.environ.get(name, "")
        if value.isdigit() and int(value) > 0:
            return int(value)
    return max(torch.cuda.device_count(), 1)


def _physical_cores(cpus: set[int]) -> list[list[int]]:
    """``cpus`` grouped by physical core (hyperthreads together), in the order of each core's first CPU."""
    cores: dict[str, list[int]] = {}
    for cpu in sorted(cpus):
        try:
            siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
        except OSError:
            siblings = str(cpu)
        cores.setdefault(siblings, []).append(cpu)
    return list(cores.values())


def _pairing_closed_share(cpus: list[int], position: int, shares: int) -> set[int] | None:
    """Share ``position`` of ``shares`` over a node's sorted ``cpus`` whose topology names no hyperthreads, closed
    under the two ways a hypervisor lays hidden ones out: thread ``i`` beside ``i + half`` (each core's first threads,
    then their seconds) and beside ``i ^ 1`` (adjacent). A share is a run of the first half and the same run of the
    second, less any CPU whose adjacent partner fell outside it, so under either layout, or with no hyperthreads at
    all, no two shares hold threads of one core. None where a share would hold under :data:`_MIN_CORES_PER_RANK`
    pairs."""
    half = len(cpus) // 2
    run = (half // shares) & ~1
    if run < _MIN_CORES_PER_RANK:
        return None
    first = position * run
    indices = set(range(first, first + run)) | set(range(half + first, half + first + run))
    return {cpus[index] for index in indices if index ^ 1 in indices}


def _rank_share(device_index: int, node: int, local: set[int]) -> set[int] | None:
    """This rank's CPUs among ``local`` (the CPUs held on its GPU's node), dealt so that no two ranks whose GPUs hang
    off the node run on one physical core: equal runs of the cores the kernel reports, or, where it reports every CPU
    as a core of its own (a machine without hyperthreads, or a guest whose host hides them: the 8x H200 node above
    reports 106 one-thread cores a socket while CPU ``i`` slows 1.7x under a spinner on CPU ``i + 53``),
    :func:`_pairing_closed_share`. Every rank of the host computes the same deal. None where a rank would get under
    :data:`_MIN_CORES_PER_RANK` cores."""
    ranks = _ranks_on_this_host()
    peers = [index for index in range(ranks) if index == device_index or _gpu_numa_node(index) == node]
    position = peers.index(device_index)
    cores = _physical_cores(local)
    if all(len(core) == 1 for core in cores):
        return _pairing_closed_share(sorted(local), position, len(peers))
    per_rank = len(cores) // len(peers)
    if per_rank < _MIN_CORES_PER_RANK:
        return None
    first = position * per_rank
    return {cpu for core in cores[first : first + per_rank] for cpu in core}


def _migrate_own_pages_to(node: int) -> None:
    """Best effort: move the pages only this process maps (the interpreter's heap from before the bind) from the other
    nodes to ``node``. A kernel, container policy or machine that refuses the call leaves them where they are."""
    number = _SYS_MIGRATE_PAGES.get(platform.machine())
    nodes = len(list(Path("/sys/devices/system/node").glob("node[0-9]*")))
    if number is None or not 1 < nodes < 64:
        return
    others = ctypes.c_ulong(((1 << nodes) - 1) & ~(1 << node))
    target = ctypes.c_ulong(1 << node)
    ctypes.CDLL(None, use_errno=True).syscall(number, os.getpid(), 64, ctypes.byref(others), ctypes.byref(target))


def bind_rank_to_gpu_node(device_index: int) -> None:
    """Narrow this process's CPU affinity, once and for every thread it has, to its share of the CPUs it holds on the
    NUMA node of CUDA device ``device_index`` (:func:`_rank_share`), and move its own pages there. Threads and
    processes started later inherit the affinity, and with the default local allocation policy the memory they touch
    lands on that node while it has room. Rank-local, no collective; every rank of a host must call it with its own
    device, as the launchers' one-device-per-rank layout has them. Left alone: a GPU with no node, a node whose cores
    do not go round, and anything but Linux. ``HALO_RANK_NUMA_BINDING=0`` switches it off."""
    global _bound
    if _bound or not rank_numa_binding() or not hasattr(os, "sched_setaffinity"):
        return
    _bound = True
    try:
        node = _gpu_numa_node(device_index)
        if node is None:
            return
        held = os.sched_getaffinity(0)
        local = held & _parse_cpu_list(Path(f"/sys/devices/system/node/node{node}/cpulist").read_text())
        share = _rank_share(device_index, node, local)
        if share is None:
            return
        for task in os.listdir("/proc/self/task"):
            try:
                os.sched_setaffinity(int(task), share)
            except (OSError, ValueError):
                # A thread that exited since the listing.
                continue
        _migrate_own_pages_to(node)
    except (OSError, ValueError, AttributeError, RuntimeError, IndexError) as error:
        logger.debug("Rank left unbound to its GPU's NUMA node: %s", error)
        return
    logger.debug("Bound to %d CPUs on NUMA node %d, cuda:%d's", len(share), node, device_index)
