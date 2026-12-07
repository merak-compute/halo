"""CPU tests for the sm_100+ single-reduction gate in ``halo.kernels.mamba2_ssd``."""

from unittest import mock

import pytest
import torch

from halo.kernels import mamba2_ssd


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((8, 0), False),
        ((8, 9), False),
        ((9, 0), False),
        ((10, 0), True),
        ((10, 3), True),
        ((12, 0), True),
    ],
)
def test_flat_scalar_sum_capability_gate(capability: tuple[int, int], expected: bool) -> None:
    mamba2_ssd._flat_scalar_sum.cache_clear()
    with mock.patch.object(torch.cuda, "get_device_capability", return_value=capability):
        assert mamba2_ssd._flat_scalar_sum(0) is expected
    mamba2_ssd._flat_scalar_sum.cache_clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
