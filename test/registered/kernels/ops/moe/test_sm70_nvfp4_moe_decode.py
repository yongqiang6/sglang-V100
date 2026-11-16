"""Compact partial storage must preserve every existing half2 dot product.

The arithmetic is portable to CUDA SM70+ for validation; production dispatch
continues to select these Marlin layouts only on SM70.
"""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.moe import sm70_nvfp4_moe_decode as sm70
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.sm70_nvfp4_moe import (
    allocate_buffers,
    make_inputs,
    make_weights,
    unalign_scales,
)

register_cuda_ci(est_time=90, stage="nightly", runner_config="1-gpu-large")


@pytest.fixture(scope="module")
def weights():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (7, 0):
        pytest.skip("requires CUDA SM70+")
    torch.manual_seed(37)
    return make_weights()


@pytest.mark.parametrize("tokens", [1, 4, 16, 64])
@pytest.mark.parametrize("scalar_scales", [False, True])
@torch.inference_mode()
def test_compact_gate_partials_match_fp32_storage(weights, tokens, scalar_scales):
    inputs = make_inputs(
        tokens,
        unalign_scales(weights) if scalar_scales else weights,
        inactive_routes=True,
    )
    native = sm70._load_ops()
    assert native is not None, "SM70 NVFP4 extension did not build"

    class CaptureNative:
        """Observe real native buffers while executing the actual CUDA code."""

        def decode(self, *args):
            self.args = args
            native.decode(*args)

    proxy = CaptureNative()
    captured = []
    with patch.object(sm70, "_load_ops", return_value=proxy):
        for compact in (False, True):
            with envs.SGLANG_V100_NVFP4_MOE_HALF_PARTIALS.override(compact):
                out = sm70.sm70_nvfp4_moe_decode(*inputs)
                captured.append((out, proxy.args))
    torch.cuda.synchronize()
    (expected, reference), (actual, packed) = captured
    assert reference[-4].dtype == torch.float32
    assert packed[-4].dtype == torch.float16
    assert packed[-4].nbytes * 2 == reference[-4].nbytes
    valid = ((inputs[7] >= 0) & (inputs[7] < sm70.NUM_EXPERTS)).reshape(-1)
    torch.testing.assert_close(
        packed[-4][:, valid].float(), reference[-4][:, valid], rtol=0, atol=0
    )
    for observed, baseline in zip(packed[-3:], reference[-3:]):
        torch.testing.assert_close(observed, baseline, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    # Switching captured graphs must retain the storage dtype and alignment.
    frozen = expected.clone()
    graphs = []
    with patch.object(sm70, "_load_ops", return_value=proxy):
        for compact in (False, True):
            graph = torch.cuda.CUDAGraph()
            with (
                envs.SGLANG_V100_NVFP4_MOE_HALF_PARTIALS.override(compact),
                torch.cuda.graph(graph),
            ):
                graph_out = sm70.sm70_nvfp4_moe_decode(*inputs)
            graphs.append((graph, graph_out, proxy.args[-4]))
    assert graphs[0][2].dtype == torch.float32
    assert graphs[1][2].dtype == torch.float16
    for index in (1, 0, 1, 0, 1):
        graphs[index][0].replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graphs[1][1], frozen, rtol=0, atol=0, equal_nan=True)


def test_compact_partials_reject_misaligned_output(weights):
    inputs = make_inputs(1, weights)
    args = list(allocate_buffers(inputs, torch.float16))
    storage = torch.empty(args[-4].numel() + 1, dtype=torch.float16, device="cuda")
    args[-4] = storage[1:].reshape(args[-4].shape)
    native = sm70._load_ops()
    assert native is not None
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        native.decode(*args)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
