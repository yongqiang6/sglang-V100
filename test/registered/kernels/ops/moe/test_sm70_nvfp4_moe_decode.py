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
def test_fused_and_legacy_decode_match(weights, tokens, scalar_scales):
    """The fused two-kernel path and the legacy four-kernel paths (FP32 and
    compact FP16 gate/up partials, vector or scalar scale loads) must agree bit
    for bit. Compact partials always take the legacy launch."""
    inputs = make_inputs(
        tokens,
        unalign_scales(weights) if scalar_scales else weights,
        inactive_routes=True,
    )
    native = sm70._load_ops()
    assert native is not None, "SM70 NVFP4 extension did not build"

    class CaptureNative:
        """Observe real native buffers while executing the actual CUDA code."""

        def __init__(self):
            self.method = None
            self.args = None

        def decode(self, *args):
            self.method = "decode"
            self.args = args
            native.decode(*args)

        def decode_legacy(self, *args):
            self.method = "decode_legacy"
            self.args = args
            native.decode_legacy(*args)

    proxy = CaptureNative()
    captured = []
    with patch.object(sm70, "_load_ops", return_value=proxy):
        for compact in (False, True):
            with envs.SGLANG_V100_NVFP4_MOE_HALF_PARTIALS.override(compact):
                out = sm70.sm70_nvfp4_moe_decode(*inputs)
                captured.append((out, proxy.method, proxy.args))
    torch.cuda.synchronize()
    (expected, expected_method, expected_args), (
        actual,
        actual_method,
        packed,
    ) = captured
    if scalar_scales:
        assert expected_method == "decode_legacy"
        assert expected_args[-4].dtype == torch.float32
    else:
        assert expected_method == "decode"
        num_routes = tokens * sm70.TOP_K
        assert expected_args[-4].shape == (num_routes, 320)
        assert expected_args[-4].dtype == torch.float32
    assert actual_method == "decode_legacy"
    assert packed[-4].dtype == torch.float16
    legacy_fp32_numel = (
        expected_args[-4].numel()
        if scalar_scales
        else sm70._GATE_UP_SPLITS * tokens * sm70.TOP_K * 320
    )
    assert packed[-4].nbytes * 2 == legacy_fp32_numel * 4
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    # Switching captured graphs must retain the dispatch choice and outputs.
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
            graphs.append((graph, graph_out, proxy.method, proxy.args))
    assert graphs[0][2] == ("decode_legacy" if scalar_scales else "decode")
    assert graphs[1][2] == "decode_legacy"
    assert graphs[1][3][-4].dtype == torch.float16
    for index in (1, 0, 1, 0, 1):
        graphs[index][0].replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graphs[1][1], frozen, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(graphs[0][1], frozen, rtol=0, atol=0, equal_nan=True)


def test_compact_partials_reject_misaligned_output(weights):
    inputs = make_inputs(1, weights)
    args = list(allocate_buffers(inputs, torch.float16))
    storage = torch.empty(args[-4].numel() + 1, dtype=torch.float16, device="cuda")
    args[-4] = storage[1:].reshape(args[-4].shape)
    native = sm70._load_ops()
    assert native is not None
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        native.decode(*args)


@pytest.mark.parametrize("tokens", [5, 24, 64])
@torch.inference_mode()
def test_paired_gate_bitwise(weights, tokens):
    inputs = make_inputs(tokens, weights, inactive_routes=True)
    ids = inputs[-2]
    ids[:, :2] = 511
    ids[0, 0] = -1
    native = sm70._load_ops()
    routes = ids.numel()
    pre = torch.empty((routes, 320), device=ids.device, dtype=torch.float32)
    empty = torch.empty(0, device=ids.device, dtype=torch.float16)
    scratch = torch.empty(5 * routes + 1, device=ids.device, dtype=torch.int32)
    ref, out = torch.empty_like(inputs[0]), torch.empty_like(inputs[0])
    paired = torch.empty_like(pre)
    native.decode(*inputs, pre, empty, empty, ref)
    native.decode(*inputs, paired, scratch, empty, out)
    valid = ((ids >= 0) & (ids < 512)).flatten()
    assert torch.equal(pre.view(torch.int32)[valid], paired.view(torch.int32)[valid])
    assert torch.equal(ref.view(torch.int16), out.view(torch.int16))


@torch.inference_mode()
def test_down_shared_store_bitwise(weights):
    from sglang.kernels.ops.elementwise.elementwise import (
        fused_gate_sigmoid_mul_add,
        shared_gate_values,
    )

    inputs = make_inputs(17, weights, inactive_routes=True)
    hidden, ids, scores = inputs[0], inputs[-2], inputs[-1]
    ids[1].fill_(-1)
    shared = torch.randn_like(hidden)
    weight = torch.randn_like(hidden[0]) * 0.0001
    gate = shared_gate_values(hidden, weight)
    native = sm70._load_ops()
    buffers = sm70.fused_buffers(ids.numel(), hidden.device)
    ref, out = torch.empty_like(hidden), torch.empty_like(hidden)
    native.decode(*inputs, *buffers, ref)
    fused_gate_sigmoid_mul_add(hidden, weight, shared, ref)
    pre = buffers[0].view(17, sm70.TOP_K, -1)
    _, w2, _, scales, _, global_scale = weights
    for chunk in (slice(None, 8), slice(8, None)):
        native.down_rows_shared(
            pre[chunk],
            w2,
            scales,
            global_scale,
            ids[chunk],
            scores[chunk],
            out[chunk],
            shared[chunk],
            gate[chunk],
        )
    assert torch.equal(ref.view(torch.int16), out.view(torch.int16))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
