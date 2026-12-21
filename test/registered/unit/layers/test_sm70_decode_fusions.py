"""Dispatch of the V100 (SM70) decode kernels for Qwen3.8 Flash Next and the
opt-in greedy TP top-1 exchange. Each fast path hard-codes one layout or skips
work other consumers need, so the gates must refuse every input it would
compute wrongly."""

import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.linear import sm70_gdn_decode
from sglang.kernels.ops.elementwise import qwen4_gate, sm70_hc_combine_norm
from sglang.kernels.ops.gemm import (
    sm70_dense_gemv,
    sm70_hc_mix,
    sm70_hc_sharded,
    sm70_qwen_fusions,
)
from sglang.srt.environ import envs
from sglang.srt.layers import greedy_tp_top1
from sglang.srt.layers.hyperconnection import GatedResidual
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _CudaTensor:
    """The metadata the gates read from a CUDA tensor, without a GPU."""

    def __init__(
        self, *shape, dtype=torch.float16, contiguous=True, offset=0, strides=None
    ):
        self.shape = torch.Size(shape)
        self.ndim = len(shape)
        self.dtype = dtype
        self.is_cuda = True
        self.device = torch.device("cuda", 0)
        self._contiguous = contiguous
        self._ptr = 1 << 20 | offset
        if strides is None:
            computed = []
            stride = 1
            for size in reversed(shape):
                computed.append(stride)
                stride *= size
            self._strides = tuple(reversed(computed))
        else:
            self._strides = tuple(strides)

    def dim(self):
        return self.ndim

    def numel(self):
        count = 1
        for size in self.shape:
            count *= size
        return count

    def stride(self, dim=None):
        if dim is None:
            return self._strides
        return self._strides[dim]

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self._ptr


def _on_sm70(sm70: bool = True):
    return patch.object(sm70_dense_gemv, "_is_sm70_index", lambda index: sm70)


def _packed_gdn_inputs(batch=1, h=4, hv=12, slots=3):
    qkv_dim = 256 * h + 128 * hv
    return {
        "mixed_qkv": _CudaTensor(batch, qkv_dim),
        "a": _CudaTensor(batch, hv),
        "b": _CudaTensor(batch, hv),
        "A_log": _CudaTensor(hv, dtype=torch.float32),
        "dt_bias": _CudaTensor(hv, dtype=torch.float32),
        "initial_state": _CudaTensor(slots, hv, 128, 128),
        "out": _CudaTensor(batch, 1, hv, 128),
        "ssm_state_indices": _CudaTensor(batch, dtype=torch.int32),
    }


def _can_packed(inputs=None, **overrides):
    values = _packed_gdn_inputs() if inputs is None else dict(inputs)
    values.update(overrides)
    return sm70_gdn_decode.can_packed_decode(**values)


def _verify_gdn_inputs(requests=1, steps=4, h=4, hv=12, slots=3):
    tokens = requests * steps
    return {
        "A_log": _CudaTensor(hv, dtype=torch.float32),
        "a": _CudaTensor(tokens, hv),
        "dt_bias": _CudaTensor(hv, dtype=torch.float32),
        "q": _CudaTensor(1, tokens, h, 128),
        "k": _CudaTensor(1, tokens, h, 128),
        "v": _CudaTensor(1, tokens, hv, 128),
        "b": _CudaTensor(tokens, hv),
        "initial_state_source": _CudaTensor(slots, hv, 128, 128),
        "initial_state_indices": _CudaTensor(requests, dtype=torch.int32),
        "intermediate_states_buffer": _CudaTensor(slots, steps, hv, 128, 128),
        "intermediate_state_indices": _CudaTensor(requests, dtype=torch.int32),
        "cu_seqlens": _CudaTensor(requests + 1, dtype=torch.int32),
        "is_kda": False,
        "retrieve_parent_token": None,
        "lower_bound": None,
        "cache_ring": False,
        "match_cutedsl_decode": False,
    }


def _can_verify(inputs=None, **overrides):
    values = _verify_gdn_inputs() if inputs is None else dict(inputs)
    values.update(overrides)
    return sm70_gdn_decode.can_verify(
        values["A_log"],
        values["a"],
        values["dt_bias"],
        values["q"],
        values["k"],
        values["v"],
        values["b"],
        values["initial_state_source"],
        values["initial_state_indices"],
        values["intermediate_states_buffer"],
        values["intermediate_state_indices"],
        values["is_kda"],
        values["retrieve_parent_token"],
        cu_seqlens=values["cu_seqlens"],
        lower_bound=values["lower_bound"],
        cache_ring=values["cache_ring"],
        match_cutedsl_decode=values["match_cutedsl_decode"],
    )


def _conv_mw_inputs(N=1, T=4, H=4, HV=12, slots=3, inter_slots=3, steps=4):
    dim = (2 * H + HV) * 128
    return {
        "raw_qkv": _CudaTensor(N * T, dim),
        "conv_states": _CudaTensor(slots, dim, 3),
        "conv_w": _CudaTensor(dim, 4),
        "conv_bias": _CudaTensor(dim),
        "inter_conv_window": _CudaTensor(inter_slots, steps, dim, 3),
        "activation": "silu",
        "a": _CudaTensor(N * T, HV),
        "b": _CudaTensor(N * T, HV),
        "A_log": _CudaTensor(HV, dtype=torch.float32),
        "dt_bias": _CudaTensor(HV, dtype=torch.float32),
        "ssm_states": _CudaTensor(slots, HV, 128, 128),
        "cache_indices": _CudaTensor(N, dtype=torch.int32),
        "inter_ssm": _CudaTensor(inter_slots, steps, HV, 128, 128),
        "inter_indices": _CudaTensor(N, dtype=torch.int32),
        "H": H,
        "HV": HV,
        "N": N,
        "T_step": T,
    }


def _can_conv_mw(inputs=None, **overrides):
    values = _conv_mw_inputs() if inputs is None else dict(inputs)
    values.update(overrides)
    return sm70_gdn_decode.can_verify_conv_mw(
        values["raw_qkv"],
        values["conv_states"],
        values["conv_w"],
        values["conv_bias"],
        values["inter_conv_window"],
        values["activation"],
        values["a"],
        values["b"],
        values["A_log"],
        values["dt_bias"],
        values["ssm_states"],
        values["cache_indices"],
        values["inter_ssm"],
        values["inter_indices"],
        values["H"],
        values["HV"],
        values["N"],
        values["T_step"],
    )


class TestSm70DecodeFusionGates(CustomTestCase):
    def test_dense_linear_takes_only_measured_bias_free_aligned_shapes(self):
        x1, x4 = _CudaTensor(1, 2560), _CudaTensor(4, 2560)
        with _on_sm70():
            self.assertTrue(sm70_dense_gemv.supported(x1, _CudaTensor(4096, 2560)))
            self.assertTrue(sm70_dense_gemv.supported(x1, _CudaTensor(62080, 2560)))
            self.assertTrue(sm70_dense_gemv.supported(x4, _CudaTensor(320, 2560)))
            # Longer MTP chains verify up to seven rows on the four-row launch.
            for rows in (3, 5, 6, 7):
                self.assertTrue(
                    sm70_dense_gemv.supported(
                        _CudaTensor(rows, 2560), _CudaTensor(320, 2560)
                    ),
                    rows,
                )
            rejected = {
                "bias": sm70_dense_gemv.supported(
                    x1, _CudaTensor(4096, 2560), bias=_CudaTensor(4096)
                ),
                "bf16": sm70_dense_gemv.supported(
                    _CudaTensor(1, 2560, dtype=torch.bfloat16),
                    _CudaTensor(4096, 2560, dtype=torch.bfloat16),
                ),
                "unaligned weight": sm70_dense_gemv.supported(
                    x1, _CudaTensor(4096, 2560, offset=2)
                ),
                "strided input": sm70_dense_gemv.supported(
                    _CudaTensor(4, 2560, contiguous=False), _CudaTensor(320, 2560)
                ),
                "eight rows": sm70_dense_gemv.supported(
                    _CudaTensor(8, 2560), _CudaTensor(320, 2560)
                ),
                # Only four-row shapes extend to the other row counts.
                "five rows of a two-row shape": sm70_dense_gemv.supported(
                    _CudaTensor(5, 2560), _CudaTensor(1, 2560)
                ),
                "unmeasured shape": sm70_dense_gemv.supported(
                    x1, _CudaTensor(1000, 2560)
                ),
                "unmeasured row count": sm70_dense_gemv.supported(
                    x4, _CudaTensor(1, 2560)
                ),
            }
            with envs.SGLANG_SM70_DENSE_GEMV.override(False):
                rejected["disabled"] = sm70_dense_gemv.supported(
                    x1, _CudaTensor(4096, 2560)
                )
        with _on_sm70(False):
            rejected["not SM70"] = sm70_dense_gemv.supported(
                x1, _CudaTensor(4096, 2560)
            )
        for label, accepted in rejected.items():
            self.assertFalse(accepted, label)

    def test_fusions_take_only_their_rows_and_layouts(self):
        down, up = _CudaTensor(320, 10240), _CudaTensor(10240, 320)
        qkvz, ba = _CudaTensor(4096, 2560), _CudaTensor(24, 2560)
        with _on_sm70():
            self.assertTrue(sm70_hc_mix.mix_supported(_CudaTensor(1, 10240), down, up))
            self.assertTrue(sm70_hc_mix.mix_supported(_CudaTensor(4, 10240), down, up))
            self.assertTrue(sm70_hc_mix.mix_supported(_CudaTensor(7, 10240), down, up))
            self.assertTrue(
                sm70_hc_mix.gate_supported(_CudaTensor(7, 10240), _CudaTensor(4, 10240))
            )
            self.assertTrue(
                sm70_qwen_fusions.qkvzba_supported(_CudaTensor(7, 2560), qkvz, ba)
            )
            self.assertTrue(
                sm70_hc_mix.gate_supported(_CudaTensor(2, 10240), _CudaTensor(4, 10240))
            )
            self.assertTrue(
                sm70_qwen_fusions.qkv_ba_supported(_CudaTensor(1, 2560), qkvz, ba)
            )
            self.assertTrue(
                sm70_qwen_fusions.qkvzba_supported(_CudaTensor(4, 2560), qkvz, ba)
            )
            self.assertTrue(
                sm70_qwen_fusions.gate_up_supported(
                    _CudaTensor(1, 2560), _CudaTensor(320, 2560)
                )
            )
            rejected = {
                "hc 65 rows": sm70_hc_mix.mix_supported(
                    _CudaTensor(65, 10240), down, up
                ),
                "hc gate 65 rows": sm70_hc_mix.gate_supported(
                    _CudaTensor(65, 10240), _CudaTensor(4, 10240)
                ),
                # GDN chunking is opt-in: cuBLAS reads the weights once.
                "qkvzba eight rows": sm70_qwen_fusions.qkvzba_supported(
                    _CudaTensor(8, 2560), qkvz, ba
                ),
                # One row's combine computes its own gates.
                "hc gate one row": sm70_hc_mix.gate_supported(
                    _CudaTensor(1, 10240), _CudaTensor(4, 10240)
                ),
                "qkv_ba two rows": sm70_qwen_fusions.qkv_ba_supported(
                    _CudaTensor(2, 2560), qkvz, ba
                ),
                "qkvzba one row": sm70_qwen_fusions.qkvzba_supported(
                    _CudaTensor(1, 2560), qkvz, ba
                ),
                "other ba heads": sm70_qwen_fusions.qkv_ba_supported(
                    _CudaTensor(1, 2560), qkvz, _CudaTensor(32, 2560)
                ),
                "gate_up two rows": sm70_qwen_fusions.gate_up_supported(
                    _CudaTensor(2, 2560), _CudaTensor(320, 2560)
                ),
            }
            with envs.SGLANG_SM70_QWEN_FUSIONS.override(False):
                rejected["disabled"] = sm70_hc_mix.mix_supported(
                    _CudaTensor(1, 10240), down, up
                )
            # Several requests' verify rows run as chunked launches.
            x16 = _CudaTensor(16, 10240)
            self.assertTrue(sm70_hc_mix.mix_supported(x16, down, up))
            # 6 requests x 6 draft tokens.
            self.assertTrue(sm70_hc_mix.mix_supported(_CudaTensor(36, 10240), down, up))
            self.assertTrue(sm70_hc_mix.gate_supported(x16, _CudaTensor(4, 10240)))
            with envs.SGLANG_SM70_HC_MIX_MAX_ROWS.override(7):
                rejected["hc capped"] = sm70_hc_mix.mix_supported(x16, down, up)
                # The cap never drops below one launch's rows.
                self.assertTrue(
                    sm70_hc_mix.mix_supported(_CudaTensor(7, 10240), down, up)
                )
            with envs.SGLANG_SM70_HC_MIX_MAX_ROWS.override(128):
                # The apply kernel's own bound still holds.
                rejected["hc beyond the kernel bound"] = sm70_hc_mix.mix_supported(
                    _CudaTensor(65, 10240), down, up
                )
            with envs.SGLANG_SM70_GDN_PROJ_MAX_ROWS.override(16):
                self.assertTrue(
                    sm70_qwen_fusions.qkvzba_supported(_CudaTensor(16, 2560), qkvz, ba)
                )
                rejected["qkvzba 17 rows"] = sm70_qwen_fusions.qkvzba_supported(
                    _CudaTensor(17, 2560), qkvz, ba
                )
        for label, accepted in rejected.items():
            self.assertFalse(accepted, label)

    def test_chunked_launches_cover_every_row_once(self):
        """Rows beyond one launch are split across launches that write into
        slices of shared outputs; a wrong offset would leave rows unwritten or
        written from another request's input."""
        for launch_rows in (7, 8, 16):
            for rows in range(1, 65):
                chunks = sm70_dense_gemv.verify_row_chunks(rows, launch_rows)
                self.assertEqual(sum(chunks), rows)
                self.assertLessEqual(max(chunks), launch_rows)
                # Each launch re-reads the weights, so use as few as fit.
                self.assertEqual(len(chunks), -(-rows // launch_rows))
                if rows >= 2:
                    # The inject-gate and GDN launches have no one-row form.
                    self.assertGreaterEqual(min(chunks), 2, rows)

        launches = []

        class RowWise:
            """Stands in for a kernel module: each output row depends only on
            its own input row."""

            def __init__(self, count):
                self.count = count

            def _check(self, x):
                self.assert_rows(x.shape[0], self.count)
                launches.append(self.count)

            def down(self, x, weight, *outputs):
                self._check(x)
                outputs[-2 if len(outputs) == 3 else -1].copy_(x[:, :320] + 1)
                if len(outputs) == 3:
                    outputs[-1].copy_(x[:, :32].reshape(-1, 8, 4).float())

            def up(self, activated, x, weight, output):
                self._check(x)
                output.copy_(activated.repeat(1, 8) + x[:, :2560])

            def run(self, x, w, t, qkv, z, b, a):
                self._check(x)
                qkv.copy_(x)
                z.copy_(x[:, :1536] * 2)
                b.copy_(x[:, :12] + 3)
                a.copy_(x[:, :12] + 4)

        RowWise.assert_rows = lambda _, got, want: self.assertEqual(got, want)
        rows = 13
        x = torch.arange(rows * 10240, dtype=torch.float32).reshape(rows, 10240)
        with (
            patch.object(sm70_hc_mix, "_module", RowWise),
            patch.object(sm70_hc_mix, "_gate_module", RowWise),
            patch.object(sm70_qwen_fusions, "_qkvzba_module", RowWise),
        ):
            activated = sm70_hc_mix.hc_down(x, None)
            self.assertTrue(torch.equal(activated, x[:, :320] + 1))
            self.assertTrue(
                torch.equal(
                    sm70_hc_mix.hc_up(activated, x, None),
                    activated.repeat(1, 8) + x[:, :2560],
                )
            )
            gated, partials = sm70_hc_mix.hc_down_with_gate(x, None, None)
            self.assertTrue(torch.equal(gated, activated))
            self.assertTrue(torch.equal(partials, x[:, :32].reshape(-1, 8, 4)))
            hidden = x[:, :2560].contiguous()
            qkv, z, b, a = sm70_qwen_fusions.qkvzba(hidden, None, None)
            self.assertTrue(torch.equal(qkv, hidden))
            self.assertTrue(torch.equal(z.flatten(1), hidden[:, :1536] * 2))
            self.assertTrue(torch.equal(b, hidden[:, :12] + 3))
            self.assertTrue(torch.equal(a, hidden[:, :12] + 4))
        # One launch holds seven rows by default.
        self.assertEqual(launches, [7, 6] * 4)

        def hc_launches(launch_rows, rows=13):
            del launches[:]
            with (
                patch.object(sm70_hc_mix, "_module", RowWise),
                envs.SGLANG_SM70_HC_MIX_LAUNCH_ROWS.override(launch_rows),
            ):
                sm70_hc_mix.hc_down(torch.zeros(rows, 10240), None)
            return list(launches)

        self.assertEqual(hc_launches(16), [13])
        # The setting is held to what the kernels are templated for.
        self.assertEqual(hc_launches(64, rows=20), [10, 10])
        self.assertEqual(hc_launches(4), [7, 6])

    def test_batched_hc_mix_runs_as_gemms(self):
        """Batches beyond one request's verify rows take two GEMMs; the result
        must be the mix the row kernels define, with weight_up's rows taken
        stream-major, and combine() must then compute its own gates."""
        torch.manual_seed(0)
        rows = 9
        x = torch.randn(rows, 10240).half()
        down = (torch.randn(320, 10240) / 100).half()
        up = (torch.randn(10240, 320) / 4).half()
        activated = torch.nn.functional.silu(x.double() @ down.double().T / 4)
        gate = torch.sigmoid(activated @ up.double().T)
        expected = (gate.view(rows, 4, 2560) * x.double().view(rows, 4, 2560)).mean(1)
        mixed = sm70_hc_mix.hc_mix_gemm(x, down, up)
        self.assertEqual(mixed.dtype, torch.float16)
        self.assertEqual(tuple(mixed.shape), (rows, 2560))
        self.assertLess((mixed.double() - expected).abs().max().item(), 5e-3)
        # The other pairing of gate and stream is far outside rounding.
        swapped = (
            gate.view(rows, 2560, 4).transpose(1, 2) * x.double().view(rows, 4, 2560)
        ).mean(1)
        self.assertGreater((swapped - expected).abs().max().item(), 0.2)

        self.assertTrue(sm70_hc_mix.use_gemm(8))
        self.assertFalse(sm70_hc_mix.use_gemm(7))
        with envs.SGLANG_SM70_HC_MIX_GEMM_MIN_ROWS.override(65):
            self.assertFalse(sm70_hc_mix.use_gemm(64))

        layer = SimpleNamespace(
            _sm70_inject_gate=True,
            input_mix_weight_down=SimpleNamespace(weight=down),
            input_mix_weight_up=SimpleNamespace(weight=up),
            block_inject_weight=SimpleNamespace(weight=_CudaTensor(4, 10240)),
        )
        with patch.object(sm70_hc_mix, "hc_down_with_gate") as row_kernels:
            result, partials = GatedResidual._sm70_mix_forward(layer, x)
        row_kernels.assert_not_called()
        self.assertIsNone(partials)
        self.assertTrue(torch.equal(result, mixed))

    def test_small_gemm_and_gdn_wrappers_forward_tuned_launch(self):
        """The V2 small-GEMM and GDN wrappers must pass the tuned launch
        geometry (lanes, rows per group, prefetch) to the JIT templates."""
        calls = []

        class Module:
            def run(self, *args):
                calls.append(args)

        def fake_small(rows, threads, lanes, rows_per_group, prefetch):
            calls.append(("small", rows, threads, lanes, rows_per_group, prefetch))
            return Module()

        x4 = torch.empty(4, 2560, dtype=torch.float16)
        w4 = torch.empty(4096, 2560, dtype=torch.float16)
        with patch.object(sm70_dense_gemv, "_small_gemm_module", fake_small):
            out = sm70_dense_gemv.linear(x4, w4)
            # Rows 3/5/6/7 reuse the row-4 tuned launch.
            out7 = sm70_dense_gemv.linear(
                torch.empty(7, 1536, dtype=torch.float16),
                torch.empty(2560, 1536, dtype=torch.float16),
            )
        self.assertEqual(tuple(out.shape), (4, 4096))
        self.assertEqual(tuple(out7.shape), (7, 2560))
        self.assertEqual(calls[0], ("small", 4, 256, 128, 1, 0))
        self.assertIs(calls[1][0], x4)
        self.assertEqual(calls[2], ("small", 7, 128, 32, 2, 1))

        seen = {}

        def fake_load_jit(name, *args, **kwargs):
            seen["name"] = name
            seen["args"] = args
            seen["kwargs"] = kwargs
            return Module()

        with patch.object(sm70_qwen_fusions, "load_jit", fake_load_jit):
            qkv, z, b, a = sm70_qwen_fusions.qkvzba(
                torch.empty(5, 2560, dtype=torch.float16),
                torch.empty(4096, 2560, dtype=torch.float16),
                torch.empty(24, 2560, dtype=torch.float16),
            )
        self.assertEqual(seen["name"], "sm70_qwen_gdn")
        self.assertEqual(
            seen["kwargs"]["cuda_wrappers"],
            [
                (
                    "run",
                    "sglang::sm70_qwen_gdn::run<5,128,2560,2560,1536,12,64>",
                )
            ],
        )
        self.assertEqual(tuple(qkv.shape), (5, 2560))
        self.assertEqual(tuple(z.shape), (5, 12, 128))
        self.assertEqual(tuple(b.shape), (5, 12))
        self.assertEqual(tuple(a.shape), (5, 12))

    def test_row_bounds_match_the_compiled_kernels(self):
        """Each kernel asserts its own row bound when it is built on a V100, so
        a Python gate that admits more rows fails there and nowhere else."""
        from sglang.kernels.jit.utils import KERNEL_PATH
        from sglang.kernels.ops.attention.tilelang_fa_v100 import _decode_cuda
        from sglang.kernels.ops.moe import sm70_nvfp4_moe_decode

        def bounds(relative_path, pattern):
            source = (KERNEL_PATH / "csrc" / relative_path).read_text()
            found = {int(bound) for bound in re.findall(pattern, source)}
            self.assertTrue(found, relative_path)
            return found

        rows = {sm70_dense_gemv.MAX_VERIFY_ROWS}
        for path in ("gemm/sm70_small_gemm.cuh", "gemm/sm70_qwen_gdn.cuh"):
            self.assertEqual(bounds(path, r"M <= (\d+)\);"), rows, path)
        for path in ("elementwise/sm70_hc_batch.cuh", "elementwise/sm70_hc_gate.cuh"):
            self.assertEqual(
                bounds(path, r"M <= (\d+)\);"), {sm70_hc_mix.MAX_LAUNCH_ROWS}, path
            )
        self.assertEqual(
            bounds("elementwise/sm70_hc_gate.cuh", r"rows\.unwrap\(\) <= (\d+)"),
            {sm70_hc_mix.MAX_ROWS},
        )
        self.assertEqual(
            bounds("moe/sm70_nvfp4_moe_decode.cu", r"kMaxTokens = (\d+);"),
            {sm70_nvfp4_moe_decode.MAX_TOKENS},
        )
        self.assertEqual(
            bounds("attention/sm70_qsa_combine.cuh", r"batch\.unwrap\(\) <= (\d+)"),
            {_decode_cuda._NATIVE_COMBINE_MAX_BATCH},
        )

    def test_qsa_combine_batch_switch_clamps_to_kernel_bound(self):
        from sglang.kernels.ops.attention.tilelang_fa_v100 import _decode_cuda

        self.assertEqual(_decode_cuda._native_combine_batch_limit(), 256)
        with envs.SGLANG_SM70_QSA_COMBINE_MAX_BATCH.override(64):
            self.assertEqual(_decode_cuda._native_combine_batch_limit(), 64)
        with envs.SGLANG_SM70_QSA_COMBINE_MAX_BATCH.override(0):
            self.assertEqual(_decode_cuda._native_combine_batch_limit(), 0)
        with envs.SGLANG_SM70_QSA_COMBINE_MAX_BATCH.override(1000):
            self.assertEqual(_decode_cuda._native_combine_batch_limit(), 256)

    def test_qsa_combine_dispatches_gated_and_checks_gate_layout(self):
        from sglang.kernels.ops.attention import sm70_qsa_combine

        calls = []

        class Module:
            def combine(self, *args):
                calls.append(("plain", args))

            def combine_gated(self, *args):
                calls.append(("gated", args))

        batch, heads, splits = 2, 4, 80
        partial = torch.empty(batch, splits, heads, 256, dtype=torch.float16)
        lse = torch.empty(batch, splits, heads, dtype=torch.float32)
        lengths = torch.tensor([100, 50], dtype=torch.int32)
        with patch.object(sm70_qsa_combine, "_module", lambda: Module()):
            out = sm70_qsa_combine.combine(partial, lse, lengths, 512, 32)
        kind, args = calls[-1]
        self.assertEqual(kind, "plain")
        self.assertIs(args[0], partial)
        self.assertIs(args[1], lse)
        self.assertIs(args[2], lengths)
        self.assertEqual(tuple(args[3].shape), (batch, heads, 256))
        self.assertEqual(args[4:], (512, 32))
        self.assertIs(out, args[3])

        class Gate:
            is_cuda = True
            dtype = torch.float16
            ndim = 3
            shape = (batch, heads, 256)

            def stride(self, dim):
                return (heads * 256, 256, 1)[dim]

        gate = Gate()
        with patch.object(sm70_qsa_combine, "_module", lambda: Module()):
            out = sm70_qsa_combine.combine(partial, lse, lengths, 512, 32, gate=gate)
        kind, args = calls[-1]
        self.assertEqual(kind, "gated")
        self.assertIs(args[3], gate)
        self.assertEqual(tuple(args[4].shape), (batch, heads, 256))
        self.assertEqual(args[5:], (512, 32))
        self.assertIs(out, args[4])

        bad_gates = {
            "cpu": torch.empty(batch, heads, 256, dtype=torch.float16),
            "dtype": SimpleNamespace(
                is_cuda=True,
                dtype=torch.float32,
                ndim=3,
                shape=(batch, heads, 256),
                stride=lambda dim: (heads * 256, 256, 1)[dim],
            ),
            "shape": SimpleNamespace(
                is_cuda=True,
                dtype=torch.float16,
                ndim=3,
                shape=(batch, heads, 128),
                stride=lambda dim: (heads * 256, 256, 1)[dim],
            ),
            "last stride": SimpleNamespace(
                is_cuda=True,
                dtype=torch.float16,
                ndim=3,
                shape=(batch, heads, 256),
                stride=lambda dim: (heads * 512, 512, 2)[dim],
            ),
        }
        for name, bad in bad_gates.items():
            with self.subTest(name), self.assertRaises(ValueError):
                sm70_qsa_combine.combine(partial, lse, lengths, 512, 32, gate=bad)

    def test_fast_topk_splitk_dispatch_covers_small_batch_boundaries(self):
        from sglang.kernels.ops.attention import fast_topk as fast_topk_mod

        calls = []

        class Module:
            def fast_topk(self, *args):
                calls.append(("single", args))

            def fast_topk_splitk(self, *args):
                calls.append(("splitk", args))

            def fast_topk_f16(self, *args):
                calls.append(("f16", args))

        class LegacyModule:
            def fast_topk(self, *args):
                calls.append(("legacy", args))

        ws = (object(), object(), object(), object())

        def run(
            batch,
            width,
            *,
            dtype=torch.float32,
            env_on=True,
            workspace=ws,
            v2_on=True,
        ):
            calls.clear()
            score = torch.empty(batch, width, dtype=dtype)
            lengths = torch.ones(batch, dtype=torch.int32)
            starts = torch.zeros(batch, dtype=torch.int32)
            with (
                patch.object(
                    fast_topk_mod, "_jit_fast_topk_module", lambda topk: Module()
                ),
                patch.object(
                    fast_topk_mod,
                    "_jit_fast_topk_legacy_module",
                    lambda topk: LegacyModule(),
                ),
                patch.object(
                    fast_topk_mod, "_get_splitk_workspace", lambda device: workspace
                ),
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    lambda device: SimpleNamespace(multi_processor_count=80),
                ),
                envs.SGLANG_FAST_TOPK_SPLITK.override(env_on),
                envs.SGLANG_FAST_TOPK_V2.override(v2_on),
            ):
                out = fast_topk_mod.fast_topk(score, lengths, 512, row_starts=starts)
            return out, calls[-1]

        out, (kind, args) = run(4, 4096)
        self.assertEqual(kind, "splitk")
        self.assertEqual(tuple(out.shape), (4, 512))
        self.assertEqual(tuple(args[2].shape), (4, 512))
        self.assertEqual(args[8], 40)
        for ws_tensor, expect in zip(args[4:8], ws):
            self.assertIs(ws_tensor, expect)

        _, (kind, args) = run(10, 4096)
        self.assertEqual(kind, "splitk")
        self.assertEqual(args[8], 16)

        _, (kind, args) = run(32, 4096)
        self.assertEqual(kind, "splitk")
        self.assertEqual(args[8], 5)

        for batch, width, dtype, env_on, example, expected in (
            (33, 4096, torch.float32, True, ws, "single"),
            (4, 4095, torch.float32, True, ws, "single"),
            (4, 4096, torch.float16, True, ws, "f16"),
            (4, 4096, torch.float32, False, ws, "single"),
            (4, 4096, torch.float32, True, None, "single"),
        ):
            with self.subTest(
                batch=batch, width=width, dtype=dtype, env_on=env_on, ws=example
            ):
                _, (kind, _) = run(
                    batch, width, dtype=dtype, env_on=env_on, workspace=example
                )
                self.assertEqual(kind, expected)

        for dtype in (torch.float32, torch.float16):
            with self.subTest(v2_on=False, dtype=dtype):
                _, (kind, args) = run(4, 4096, dtype=dtype, v2_on=False)
                self.assertEqual(kind, "legacy")
                self.assertEqual(args[0].dtype, torch.float32)
                self.assertEqual(tuple(args[2].shape), (4, 512))

    def test_gdn_verify_small_value_tile_covers_every_mtp_chain_length(self):
        """The 48-CTA default launch is the slow one on V100, so each supported
        MTP verify length must select a narrower value tile, and nothing else
        may. Multi-request verify widens to BV=16 above four requests."""
        from sglang.kernels.ops.attention.linear import (
            fused_sigmoid_gating_recurrent as recurrent,
        )

        def launch(steps, n=1, verify=True):
            return recurrent._select_recurrent_launch_config(
                n, 4, 12, 128, 128, False, verify, cache_steps=steps
            )

        with patch.object(recurrent, "_is_sm70", True):
            for steps in range(2, sm70_dense_gemv.MAX_VERIFY_ROWS + 1):
                self.assertEqual(launch(steps), (8, 1), steps)
            self.assertEqual(launch(8), (32, 1))
            for steps in (2, 4):
                for requests in (1, 2, 3, 4):
                    self.assertEqual(
                        launch(steps, n=requests), (8, 1), (steps, requests)
                    )
                for requests in (5, 8, 64):
                    self.assertEqual(
                        launch(steps, n=requests), (16, 1), (steps, requests)
                    )
            self.assertEqual(launch(3, n=2), (32, 1))
            self.assertEqual(launch(2, n=0), (32, 1))
            self.assertEqual(launch(4, verify=False), (32, 1))
        with patch.object(recurrent, "_is_sm70", False):
            self.assertEqual(launch(4), (32, 1))

    def test_fp16_ple_gate_value_fuses_only_on_sm70(self):
        """The FP16 rounding branch of the PLE gate/value kernel matches eager
        FP16 only as validated on V100; BF16 keeps its own contract."""
        gate, value = _CudaTensor(1, 4, 1), _CudaTensor(1, 2560)
        with _on_sm70():
            self.assertTrue(qwen4_gate.can_fuse_qwen4_gate_value(gate, value))
            with envs.SGLANG_SM70_QWEN_FUSIONS.override(False):
                self.assertFalse(qwen4_gate.can_fuse_qwen4_gate_value(gate, value))
        with _on_sm70(False):
            self.assertFalse(qwen4_gate.can_fuse_qwen4_gate_value(gate, value))
            bf16 = dict(dtype=torch.bfloat16)
            self.assertTrue(
                qwen4_gate.can_fuse_qwen4_gate_value(
                    _CudaTensor(1, 4, 1, **bf16), _CudaTensor(1, 2560, **bf16)
                )
            )

    def test_sm70_inject_gate_partials_are_applied_without_a_gate_stream(self):
        """Partials from the SM70 mix must reach the SM70 apply kernel; the
        other partials path waits on a gate stream SM70 never creates."""
        layer = SimpleNamespace(_gate_stream=None, hidden_size=2560)
        layer.combine = lambda output, residuals: GatedResidual.combine(
            layer, output, residuals
        )
        residuals = (torch.zeros(2, 10240), torch.zeros(2, 10240), torch.zeros(2, 8, 4))
        fp16_norm = SimpleNamespace(
            group_size=2560, weight=torch.zeros(1, dtype=torch.float16)
        )
        with patch.object(
            sm70_hc_mix, "hc_apply_gate", lambda output, residual, partials: "sm70"
        ):
            self.assertEqual(
                GatedResidual.combine(layer, torch.zeros(2, 2560), residuals), "sm70"
            )
            self.assertEqual(
                GatedResidual.combine_and_normalize(
                    layer, torch.zeros(2, 2560), residuals, fp16_norm
                ),
                ("sm70", None),
            )

    def test_sm70_hc_combine_norm_gate_and_dispatch(self):
        """The fused combine+norm path takes only its FP16 SM70 shape and is
        opt-in; the existing combine path stays unchanged while disabled."""
        layer = SimpleNamespace(
            hc_count=4,
            hidden_size=2560,
            block_inject_weight=SimpleNamespace(weight=_CudaTensor(4, 10240)),
        )
        y = _CudaTensor(4, 2560)
        residual = _CudaTensor(4, 10240)
        normed = _CudaTensor(4, 10240)
        norm = SimpleNamespace(
            group_size=2560,
            weight=_CudaTensor(10240),
            variance_epsilon=1e-6,
        )
        partials = _CudaTensor(4, 8, 4, dtype=torch.float32)
        with _on_sm70():
            self.assertFalse(
                sm70_hc_combine_norm.supported(layer, y, (residual, normed), norm)
            )
            with envs.SGLANG_SM70_HC_COMBINE_NORM.override(True):
                self.assertTrue(
                    sm70_hc_combine_norm.supported(
                        layer, y, (residual, normed), norm
                    )
                )
                self.assertTrue(
                    sm70_hc_combine_norm.supported(
                        layer, y, (residual, normed, partials), norm
                    )
                )
                rejected = {
                    "wrong group": (
                        layer,
                        y,
                        (residual, normed),
                        SimpleNamespace(
                            group_size=5120,
                            weight=_CudaTensor(10240),
                            variance_epsilon=1e-6,
                        ),
                    ),
                    "too many rows": (
                        layer,
                        _CudaTensor(129, 2560),
                        (_CudaTensor(129, 10240), _CudaTensor(129, 10240)),
                        norm,
                    ),
                    "bf16": (
                        layer,
                        _CudaTensor(4, 2560, dtype=torch.bfloat16),
                        (
                            _CudaTensor(4, 10240, dtype=torch.bfloat16),
                            _CudaTensor(4, 10240, dtype=torch.bfloat16),
                        ),
                        norm,
                    ),
                    "bad partials": (
                        layer,
                        y,
                        (residual, normed, _CudaTensor(4, 8, 4)),
                        norm,
                    ),
                }
            with envs.SGLANG_SM70_HC_COMBINE_NORM.override(True):
                for label, args in rejected.items():
                    self.assertFalse(
                        sm70_hc_combine_norm.supported(*args), label
                    )

        layer._gate_stream = None
        layer.combine = lambda output, residuals: "fallback"
        block_output = _CudaTensor(4, 2560)
        with (
            _on_sm70(),
            envs.SGLANG_SM70_HC_COMBINE_NORM.override(True),
            patch.object(
                sm70_hc_combine_norm,
                "combine_norm",
                lambda layer_, y_, residuals_, norm_: (
                    "fused",
                    len(residuals_),
                ),
            ),
        ):
            self.assertEqual(
                GatedResidual.combine_and_normalize(
                    layer, block_output, (residual, normed, None), norm
                ),
                ("fused", 2),
            )
            self.assertEqual(
                GatedResidual.combine_and_normalize(
                    layer, block_output, (residual, normed, partials), norm
                ),
                ("fused", 3),
            )

    def test_sm70_sharded_hc_gate_and_sequence(self):
        """Sharded HC admits only the four-rank FP16 decode rows and calls the
        two ring all-reduces in down, post, up, sum order."""
        x = _CudaTensor(4, 10240)
        down = _CudaTensor(320, 10240)
        up = _CudaTensor(10240, 320)
        inject = _CudaTensor(4, 10240)
        with _on_sm70():
            self.assertFalse(
                sm70_hc_sharded.mix_supported(x, down, up, inject)
            )
            with envs.SGLANG_SM70_SHARDED_HC.override(True):
                self.assertTrue(
                    sm70_hc_sharded.mix_supported(x, down, up, inject)
                )
                rejected = {
                    "nine rows": sm70_hc_sharded.mix_supported(
                        _CudaTensor(9, 10240), down, up, inject
                    ),
                    "bf16": sm70_hc_sharded.mix_supported(
                        _CudaTensor(4, 10240, dtype=torch.bfloat16),
                        down,
                        up,
                        inject,
                    ),
                    "bad down": sm70_hc_sharded.mix_supported(
                        x, _CudaTensor(256, 10240), up, inject
                    ),
                    "bad inject": sm70_hc_sharded.mix_supported(
                        x, down, up, _CudaTensor(4, 10240, dtype=torch.bfloat16)
                    ),
                }
                for label, accepted in rejected.items():
                    self.assertFalse(accepted, label)
        with _on_sm70(False), envs.SGLANG_SM70_SHARDED_HC.override(True):
            self.assertFalse(
                sm70_hc_sharded.mix_supported(x, down, up, inject)
            )

        calls = []

        class _Module:
            def down_partial(self, x_, w_, out_, rank_):
                calls.append(("down", tuple(x_.shape), rank_))

            def post(self, down_sum_, x_, inject_, down_silu_, partials_):
                calls.append(("post", tuple(down_sum_.shape), tuple(partials_.shape)))

            def up_partial(self, down_silu_, w_, x_, out_, rank_):
                calls.append(("up", tuple(down_silu_.shape), rank_))

        def all_reduce(t):
            calls.append(("all_reduce", tuple(t.shape)))
            return t

        rows = 4
        x_cpu = torch.zeros(rows, 10240, dtype=torch.float16)
        down_cpu = torch.zeros(320, 10240, dtype=torch.float16)
        up_cpu = torch.zeros(10240, 320, dtype=torch.float16)
        inject_cpu = torch.zeros(4, 10240, dtype=torch.float16)
        with patch.object(sm70_hc_sharded, "_module", lambda: _Module()):
            mixed, partials = sm70_hc_sharded.sharded_mix(
                x_cpu, down_cpu, up_cpu, inject_cpu, 2, all_reduce
            )
        self.assertEqual(tuple(mixed.shape), (rows, 2560))
        self.assertEqual(tuple(partials.shape), (rows, 8, 4))
        self.assertEqual(
            calls,
            [
                ("down", (rows, 10240), 2),
                ("all_reduce", (rows, 320)),
                ("post", (rows, 320), (rows, 8, 4)),
                ("up", (rows, 320), 2),
                ("all_reduce", (rows, 2560)),
            ],
        )

    def test_sm70_sharded_hc_mix_dispatch(self):
        """The sharded branch replaces only the SM70 mix, passes the TP rank
        and all-reduce, and drops gate partials for a single row."""
        down = SimpleNamespace(weight=_CudaTensor(320, 10240))
        up = SimpleNamespace(weight=_CudaTensor(10240, 320))
        inject = SimpleNamespace(weight=_CudaTensor(4, 10240))
        group = SimpleNamespace(rank_in_group=2, all_reduce=lambda t: t)
        layer = SimpleNamespace(
            hc_count=4,
            hidden_size=2560,
            params_dtype=torch.float16,
            config=SimpleNamespace(hc_per_branch_norm=True),
            _sm70_mix=True,
            _sm70_pair_sharded=False,
            _sm70_mix_supported=lambda x: True,
            _sm70_sharded_hc_runtime=lambda x: group,
            _gate_stream=None,
            input_mix_weight_down=down,
            input_mix_weight_up=up,
            block_inject_weight=inject,
        )
        calls = []

        def sharded_mix(x, down, up, inject, rank, all_reduce):
            calls.append((tuple(x.shape), rank))
            rows = x.shape[0]
            return (
                torch.zeros(rows, 2560, dtype=torch.float16),
                torch.zeros(rows, 8, 4, dtype=torch.float32),
            )

        for rows in (4, 1):
            hyper = torch.zeros(rows, 10240, dtype=torch.float16)
            normed = torch.zeros_like(hyper)
            with patch.object(sm70_hc_sharded, "sharded_mix", sharded_mix):
                mixed, residuals = GatedResidual.mix(
                    layer, hyper, normalized_input=normed
                )
            self.assertEqual(tuple(mixed.shape), (rows, 2560))
            self.assertIs(residuals[0], hyper)
            self.assertIs(residuals[1], normed)
            self.assertEqual(residuals[2] is None, rows == 1)
        self.assertEqual(
            calls,
            [((4, 10240), 2), ((1, 10240), 2)],
        )

    def test_greedy_tp_top1_matches_the_gathered_argmax(self):
        """Exchanging one candidate per rank must give the argmax of the full
        gathered logits: padding rows ignored, the lower id on a tie between
        ranks, and ids past FP16 precision exact through the FP32 exchange."""
        shard_rows, padded_rows = 5, 6
        # Rank 1 starts past 2048, where FP16 no longer holds odd integers.
        shard_starts = (0, 37985)
        hidden = torch.zeros(3, 1)
        full = torch.tensor(
            [
                [0.1, 0.9, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.0],
                [0.0, 0.1, 0.2, 0.3, 0.7, 0.7, 0.1, 0.2, 0.3, 0.4],
                [-3.0, -2.0, -4.0, -5.0, -6.0, -1.0, -7.0, -8.0, -9.0, -1.5],
            ],
            dtype=torch.float16,
        )
        candidates = []
        for rank, start in enumerate(shard_starts):
            shard = SimpleNamespace(
                org_vocab_start_index=start, num_org_elements=shard_rows
            )
            lm_head = SimpleNamespace(shard_indices=shard)
            local = torch.full((3, padded_rows), 100.0, dtype=torch.float16)
            local[:, :shard_rows] = full[:, rank * shard_rows : (rank + 1) * shard_rows]
            candidates.append(
                greedy_tp_top1.local_top1_candidates(
                    hidden, lm_head, lambda states, head, local=local: local
                )
            )
        ids = greedy_tp_top1.pick_global_top1(
            torch.cat(candidates, -1), len(shard_starts)
        )
        expected = [
            shard_starts[col // shard_rows] + col % shard_rows
            for col in full.float().argmax(-1).tolist()
        ]
        self.assertEqual(expected, [1, 4, 37985])
        self.assertEqual(ids.tolist(), expected)

    def test_greedy_tp_top1_only_for_batches_nothing_else_reads(self):
        def batch(**overrides):
            sampling = dict(
                is_all_greedy=True,
                grammars=None,
                has_custom_logit_processor=False,
                logit_bias=None,
                vocab_mask=None,
                acc_additive_penalties=None,
                acc_scaling_penalties=None,
                penalizer_orchestrator=SimpleNamespace(is_required=False),
                has_watermark_candidates=False,
            )
            fields = dict(
                is_prefill_only=False,
                forward_mode=ForwardMode.DECODE,
                spec_algorithm=None,
                global_num_tokens_cpu=None,
                return_logprob=False,
                top_logprobs_nums=None,
                token_ids_logprobs=None,
            )
            for key, value in overrides.items():
                (sampling if key in sampling else fields)[key] = value
            return SimpleNamespace(sampling_info=SimpleNamespace(**sampling), **fields)

        self.assertFalse(greedy_tp_top1.is_strict_greedy_batch(batch()), "opt-in")
        with envs.SGLANG_V100_GREEDY_TP_TOP1.override(True):
            self.assertTrue(greedy_tp_top1.is_strict_greedy_batch(batch()))
            self.assertTrue(
                greedy_tp_top1.is_strict_greedy_batch(
                    batch(forward_mode=ForwardMode.EXTEND)
                )
            )
            rejected = {
                "sampling": dict(is_all_greedy=False),
                "logprobs": dict(return_logprob=True),
                "top logprobs": dict(top_logprobs_nums=[0, 2]),
                "token logprobs": dict(token_ids_logprobs=[None, [3]]),
                "verify": dict(forward_mode=ForwardMode.TARGET_VERIFY),
                "speculative": dict(
                    spec_algorithm=SimpleNamespace(is_none=lambda: False)
                ),
                "MLP-sync padding": dict(global_num_tokens_cpu=[1, 1]),
                "prefill only": dict(is_prefill_only=True),
                "grammar": dict(grammars=[None, object()]),
                "penalties": dict(
                    penalizer_orchestrator=SimpleNamespace(is_required=True)
                ),
                "logit bias": dict(logit_bias=torch.zeros(1)),
                "vocab mask": dict(vocab_mask=torch.zeros(1)),
                "custom processor": dict(has_custom_logit_processor=True),
                "watermark": dict(has_watermark_candidates=True),
            }
            for label, overrides in rejected.items():
                self.assertFalse(
                    greedy_tp_top1.is_strict_greedy_batch(batch(**overrides)), label
                )

    def test_gdn_verify_split_only_for_target_verify_ratio_three(self):
        """The fused split writes the ratio-three [Q, K, V | Z | B | A] layout;
        decode keeps the raw projections for the fused projection/conv path."""
        weights = (_CudaTensor(4096, 2560), _CudaTensor(24, 2560))

        def layer(value_dim=6144):
            return SimpleNamespace(
                key_dim=2048,
                value_dim=value_dim,
                num_v_heads=value_dim // 128,
                head_k_dim=128,
                head_v_dim=128,
                attn_tp_size=4,
                _sm70_input_proj_weights=lambda hidden_states: weights,
            )

        def split(mode, value_dim=6144):
            batch = SimpleNamespace(forward_mode=mode)
            return Qwen3_5GatedDeltaNet._sm70_verify_split(
                layer(value_dim), _CudaTensor(4, 2560), batch
            )

        with (
            _on_sm70(),
            patch.object(sm70_qwen_fusions, "qkvzba", lambda x, qkvz, ba: "split"),
        ):
            self.assertEqual(split(ForwardMode.TARGET_VERIFY), "split")
            self.assertIsNone(split(ForwardMode.DECODE))
            self.assertIsNone(split(ForwardMode.EXTEND))
            self.assertIsNone(split(ForwardMode.TARGET_VERIFY, value_dim=4096))

    def test_sm70_cuda_gdn_packed_decode_gate(self):
        """Packed GDN decode admits only 1..8 FP16 rows with the dense state
        and packed-QKV layouts the kernel indexes directly."""
        with _on_sm70():
            for batch in (1, 2, 8):
                self.assertTrue(_can_packed(_packed_gdn_inputs(batch=batch)), batch)
            rejected = {
                "nine rows": _can_packed(_packed_gdn_inputs(batch=9)),
                "zero rows": _can_packed(_packed_gdn_inputs(batch=0)),
                "bf16 mixed_qkv": _can_packed(
                    mixed_qkv=_CudaTensor(1, 2560, dtype=torch.bfloat16)
                ),
                "fp32 state": _can_packed(
                    initial_state=_CudaTensor(
                        3, 12, 128, 128, dtype=torch.float32
                    )
                ),
                "bad qkv width": _can_packed(mixed_qkv=_CudaTensor(1, 2432)),
                "state head stride": _can_packed(
                    initial_state=_CudaTensor(
                        3, 12, 128, 128, strides=(12 * 16384, 16384, 1, 128)
                    ),
                ),
                "out rank": _can_packed(out=_CudaTensor(1, 12, 128)),
                "strided out": _can_packed(
                    out=_CudaTensor(1, 1, 12, 128, contiguous=False)
                ),
                "unaligned mixed_qkv": _can_packed(
                    mixed_qkv=_CudaTensor(1, 2560, offset=2)
                ),
                "a shape": _can_packed(a=_CudaTensor(1, 10)),
                "A_log dtype": _can_packed(
                    A_log=_CudaTensor(12, dtype=torch.int32)
                ),
                "index dtype": _can_packed(
                    ssm_state_indices=_CudaTensor(1, dtype=torch.float16)
                ),
            }
            with envs.SGLANG_SM70_CUDA_GDN_DECODE.override(False):
                rejected["disabled"] = _can_packed()
        with _on_sm70(False):
            rejected["not SM70"] = _can_packed()
        for label, accepted in rejected.items():
            self.assertFalse(accepted, label)

    def test_sm70_cuda_gdn_verify_gate(self):
        """Target verify admits only FP16 SM70 chain updates and rejects inputs
        whose layouts or extra modes the kernel does not implement."""
        with _on_sm70():
            self.assertTrue(_can_verify())
            self.assertTrue(
                _can_verify(
                    _verify_gdn_inputs(requests=4, steps=2),
                )
            )
            self.assertTrue(
                _can_verify(
                    a=_CudaTensor(1, 4, 12),
                    b=_CudaTensor(1, 4, 12),
                )
            )
            self.assertTrue(
                _can_verify(
                    _verify_gdn_inputs(requests=1, steps=1),
                    cu_seqlens=None,
                    intermediate_states_buffer=None,
                    intermediate_state_indices=None,
                )
            )
            rejected = {
                "kda": _can_verify(is_kda=True),
                "tree verify": _can_verify(retrieve_parent_token=object()),
                "lower bound": _can_verify(lower_bound=0.5),
                "ring write": _can_verify(cache_ring=True),
                "cute parity": _can_verify(match_cutedsl_decode=True),
                "missing state": _can_verify(initial_state_source=None),
                "missing indices": _can_verify(initial_state_indices=None),
                "fp32 state": _can_verify(
                    initial_state_source=_CudaTensor(
                        3, 12, 128, 128, dtype=torch.float32
                    )
                ),
                "state stride": _can_verify(
                    initial_state_source=_CudaTensor(
                        3, 12, 128, 128, strides=(12 * 16384, 16384, 1, 128)
                    )
                ),
                "fp32 intermediate": _can_verify(
                    intermediate_states_buffer=_CudaTensor(
                        3, 4, 12, 128, 128, dtype=torch.float32
                    )
                ),
                "missing intermediate indices": _can_verify(
                    intermediate_state_indices=None
                ),
                "intermediate shape": _can_verify(
                    intermediate_states_buffer=_CudaTensor(3, 4, 12, 128, 64)
                ),
                "cu length": _can_verify(
                    cu_seqlens=_CudaTensor(3, dtype=torch.int32)
                ),
                "cu dtype": _can_verify(
                    cu_seqlens=_CudaTensor(2, dtype=torch.float32)
                ),
                "a shape": _can_verify(a=_CudaTensor(4, 10)),
                "q head stride": _can_verify(
                    q=_CudaTensor(1, 4, 4, 128, strides=(2048, 512, 64, 1))
                ),
                "q inner stride": _can_verify(
                    q=_CudaTensor(1, 4, 4, 128, strides=(2048, 512, 128, 2))
                ),
                "unaligned q": _can_verify(q=_CudaTensor(1, 4, 4, 128, offset=2)),
                "state index dtype": _can_verify(
                    initial_state_indices=_CudaTensor(1, dtype=torch.int16)
                ),
                "intermediate index dtype": _can_verify(
                    intermediate_state_indices=_CudaTensor(1, dtype=torch.int64)
                ),
            }
            with envs.SGLANG_SM70_CUDA_GDN_DECODE.override(False):
                rejected["disabled"] = _can_verify()
        with _on_sm70(False):
            rejected["not SM70"] = _can_verify()
        for label, accepted in rejected.items():
            self.assertFalse(accepted, label)

    def test_sm70_cuda_gdn_verify_accepts_longer_index_tables(self):
        """Target verify receives the padded intermediate-index table, so the
        gate must allow tables longer than the request count and the wrapper
        must slice them to the batch the kernel indexes."""
        with _on_sm70():
            self.assertTrue(
                _can_verify(
                    initial_state_indices=_CudaTensor(4, dtype=torch.int32),
                    intermediate_state_indices=_CudaTensor(4, dtype=torch.int32),
                )
            )
            self.assertFalse(
                _can_verify(
                    intermediate_state_indices=_CudaTensor(4, 2, dtype=torch.int32)
                )
            )
        calls = []

        class Module:
            def verify(self, *args):
                calls.append(args)

        h, hv, slots = 4, 12, 3
        tokens = 2
        q = torch.empty(1, tokens, h, 128, dtype=torch.float16)
        k = torch.empty_like(q)
        v = torch.empty(1, tokens, hv, 128, dtype=torch.float16)
        a = torch.empty(tokens, hv, dtype=torch.float16)
        b = torch.empty_like(a)
        A_log = torch.empty(hv, dtype=torch.float32)
        dt_bias = torch.empty(hv, dtype=torch.float32)
        state = torch.empty(slots, hv, 128, 128, dtype=torch.float16)
        h0 = torch.zeros(4, dtype=torch.int32)
        cu = torch.tensor([0, tokens], dtype=torch.int32)
        inter = torch.empty(slots, tokens, hv, 128, 128, dtype=torch.float16)
        inter_idx = torch.zeros(4, dtype=torch.int32)
        with patch.object(sm70_gdn_decode, "_module", lambda: Module()):
            sm70_gdn_decode.verify(
                A_log,
                a,
                dt_bias,
                1.0,
                20.0,
                q,
                k,
                v,
                b,
                state,
                h0,
                cu_seqlens=cu,
                disable_state_update=True,
                intermediate_states_buffer=inter,
                intermediate_state_indices=inter_idx,
            )
        self.assertEqual(calls[0][8].shape, (1,))
        self.assertEqual(calls[0][11].shape, (1,))
        self.assertIs(calls[0][8].dtype, torch.int32)
        self.assertIs(calls[0][11].dtype, torch.int32)

    def test_sm70_cuda_gdn_verify_replay_gate(self):
        """Compact replay records require an FP16 SM70 state and 16-byte aligned
        intermediate slots; every other state layout keeps full snapshots."""
        state = _CudaTensor(3, 12, 128, 128)
        inter = _CudaTensor(3, 4, 12, 128, 128)
        with _on_sm70():
            self.assertTrue(
                sm70_gdn_decode.use_replay_ssm_for_verify(state, inter, T_step=4)
            )
            self.assertFalse(
                sm70_gdn_decode.use_replay_ssm_for_verify(
                    state, inter, disable_state_update=False
                )
            )
            self.assertFalse(
                sm70_gdn_decode.use_replay_ssm_for_verify(
                    state, inter, T_step=5
                )
            )
            with envs.SGLANG_SM70_GDN_REPLAY_SSM.override(False):
                self.assertFalse(
                    sm70_gdn_decode.use_replay_ssm_for_verify(state, inter)
                )
            self.assertFalse(
                sm70_gdn_decode.use_replay_ssm_for_verify(
                    state, _CudaTensor(3, 4, 12, 128, 128, dtype=torch.bfloat16)
                )
            )
            self.assertFalse(
                sm70_gdn_decode.use_replay_ssm_for_verify(
                    _CudaTensor(3, 12, 128, 128, dtype=torch.bfloat16), inter
                )
            )
            self.assertFalse(
                sm70_gdn_decode.use_replay_ssm_for_verify(
                    state, _CudaTensor(3, 4, 12, 128, 128, offset=2)
                )
            )
            self.assertFalse(
                sm70_gdn_decode.use_replay_ssm_for_verify(
                    state, _CudaTensor(3, 4, 10, 128, 128)
                )
            )
            self.assertFalse(
                sm70_gdn_decode.use_replay_ssm_for_verify(
                    state, _CudaTensor(3, 4, 12, 128, 128, dtype=torch.float32)
                )
            )
        with _on_sm70(False):
            self.assertFalse(
                sm70_gdn_decode.use_replay_ssm_for_verify(state, inter)
            )

    def test_sm70_cuda_gdn_conv_mw_gate(self):
        """The fused conv+verify kernel admits only its four-request FP16 chain
        layout and falls back for every other shape or mode."""
        with _on_sm70():
            self.assertTrue(_can_conv_mw())
            self.assertTrue(
                _can_conv_mw(_conv_mw_inputs(N=4, T=2), conv_bias=None)
            )
            rejected = {
                "five requests": _can_conv_mw(_conv_mw_inputs(N=5)),
                "five steps": _can_conv_mw(_conv_mw_inputs(T=5)),
                "activation": _can_conv_mw(activation="gelu"),
                "qkv width": _can_conv_mw(
                    raw_qkv=_CudaTensor(4, (2 * 4 + 12) * 128 - 128)
                ),
                "conv state shape": _can_conv_mw(
                    conv_states=_CudaTensor(3, 2560, 4)
                ),
                "conv weight stride": _can_conv_mw(
                    conv_w=_CudaTensor(2560, 4, contiguous=False)
                ),
                "conv weight align": _can_conv_mw(
                    conv_w=_CudaTensor(2560, 4, offset=2)
                ),
                "bias dtype": _can_conv_mw(
                    conv_bias=_CudaTensor(2560, dtype=torch.bfloat16)
                ),
                "window short": _can_conv_mw(
                    inter_conv_window=_CudaTensor(3, 3, 2560, 3)
                ),
                "a layout": _can_conv_mw(a=_CudaTensor(1, 4, 10)),
                "state dtype": _can_conv_mw(
                    ssm_states=_CudaTensor(3, 12, 128, 128, dtype=torch.bfloat16)
                ),
                "inter steps": _can_conv_mw(
                    inter_conv_window=_CudaTensor(3, 4, 2560, 3),
                    inter_ssm=_CudaTensor(3, 3, 12, 128, 128),
                ),
                "inter slots": _can_conv_mw(
                    inter_conv_window=_CudaTensor(2, 4, 2560, 3),
                ),
                "index short": _can_conv_mw(
                    cache_indices=_CudaTensor(0, dtype=torch.int32)
                ),
                "index dtype": _can_conv_mw(
                    inter_indices=_CudaTensor(1, dtype=torch.int64)
                ),
            }
            with envs.SGLANG_SM70_GDN_VERIFY_CONV_MW.override(False):
                rejected["disabled"] = _can_conv_mw()
            with envs.SGLANG_SM70_CUDA_GDN_DECODE.override(False):
                rejected["gdn disabled"] = _can_conv_mw()
        with _on_sm70(False):
            rejected["not SM70"] = _can_conv_mw()
        for label, accepted in rejected.items():
            self.assertFalse(accepted, label)

    def test_sm70_cuda_gdn_conv_mw_wrapper_arguments(self):
        """The conv+verify wrapper allocates the backend output shape, trims
        padded index tables and forwards the replay mode."""
        calls = []

        class Module:
            def verify_conv_mw(self, *args):
                calls.append(args)

        N, T, H, HV, dim = 2, 3, 4, 12, (2 * 4 + 12) * 128
        raw = torch.empty(N * T, dim, dtype=torch.float16)
        conv_states = torch.empty(3, dim, 3, dtype=torch.float16)
        conv_w = torch.empty(dim, 4, dtype=torch.float16)
        conv_bias = torch.empty(dim, dtype=torch.float16)
        inter_conv = torch.empty(3, T, dim, 3, dtype=torch.float16)
        a = torch.empty(N * T, HV, dtype=torch.float16)
        b = torch.empty_like(a)
        A_log = torch.empty(HV, dtype=torch.float32)
        dt_bias = torch.empty(HV, dtype=torch.float32)
        ssm = torch.empty(3, HV, 128, 128, dtype=torch.float16)
        cache_idx = torch.zeros(6, dtype=torch.int32)
        inter_ssm = torch.empty(3, T, HV, 128, 128, dtype=torch.float16)
        inter_idx = torch.zeros(6, dtype=torch.int32)
        with (
            patch.object(sm70_gdn_decode, "_module", lambda: Module()),
            patch.object(
                sm70_gdn_decode,
                "use_replay_ssm_for_verify",
                lambda *a, **k: True,
            ),
        ):
            out = sm70_gdn_decode.verify_conv_mw(
                raw,
                conv_states,
                conv_w,
                conv_bias,
                inter_conv,
                "silu",
                a,
                b,
                A_log,
                dt_bias,
                ssm,
                cache_idx,
                inter_ssm,
                inter_idx,
                scale=0.125,
                softplus_beta=1.0,
                softplus_threshold=20.0,
                H=H,
                HV=HV,
                N=N,
                T_step=T,
            )
        args = calls[0]
        self.assertEqual(tuple(out.shape), (1, N * T, HV, 128))
        self.assertIs(out.dtype, torch.float16)
        self.assertEqual(tuple(args[10].shape), (N,))
        self.assertEqual(tuple(args[12].shape), (N,))
        self.assertEqual(args[17:], (N, T, H, HV, True, True))

    def test_sm70_cuda_gdn_replay_commit_gate_and_dispatch(self):
        """Replay commit accepts strided dedup conv windows and slices longer
        index tables; unsupported layouts refuse the launch."""
        calls = []

        class Module:
            def mamba_state_replay_commit_all(self, *args):
                calls.append(args)

        L, dim = 2, (2 * 4 + 12) * 128
        ssm_dst = _CudaTensor(L, 5, 12, 128, 128)
        ssm_src = _CudaTensor(L, 3, 4, 12, 128, 128)
        conv_dst = _CudaTensor(L, 5, dim, 3)
        # Dedup window view strides: (layer, slot, step, dim, win).
        conv_src = _CudaTensor(
            L,
            3,
            4,
            dim,
            3,
            contiguous=False,
            strides=(
                3 * dim * 6,
                dim * 6,
                1,
                6,
                1,
            ),
        )
        state_idx = _CudaTensor(4, dtype=torch.int32)
        step = _CudaTensor(4, dtype=torch.int32)
        track_idx = _CudaTensor(4, dtype=torch.int32)
        track_step = _CudaTensor(4, dtype=torch.int32)
        with _on_sm70(), patch.object(sm70_gdn_decode, "_module", lambda: Module()):
            accepted = sm70_gdn_decode.mamba_state_replay_commit_all(
                ssm_dst,
                ssm_src,
                conv_dst,
                conv_src,
                state_idx,
                step,
                track_idx,
                track_step,
            )
            self.assertTrue(accepted)
            self.assertEqual(len(calls), 1)
            self.assertIs(calls[0][4], state_idx)
            bad_track = sm70_gdn_decode.mamba_state_replay_commit_all(
                ssm_dst, ssm_src, conv_dst, conv_src, state_idx, step,
                track_idx, None,
            )
            self.assertFalse(bad_track)
            bad_conv = sm70_gdn_decode.mamba_state_replay_commit_all(
                ssm_dst,
                ssm_src,
                _CudaTensor(
                    L, 5, dim, 3, contiguous=False, strides=(5 * dim * 3, dim * 3, 4, 1)
                ),
                conv_src,
                state_idx,
                step,
            )
            self.assertFalse(bad_conv)
            with envs.SGLANG_SM70_GDN_REPLAY_SSM.override(False):
                self.assertFalse(
                    sm70_gdn_decode.mamba_state_replay_commit_all(
                        ssm_dst, ssm_src, conv_dst, conv_src, state_idx, step
                    )
                )
        with _on_sm70(False):
            self.assertFalse(
                sm70_gdn_decode.mamba_state_replay_commit_all(
                    ssm_dst, ssm_src, conv_dst, conv_src, state_idx, step
                )
            )

    def test_sm70_mtp_linear_dispatch(self):
        """MTP pre-fusion projections use the SM70 FP16 GEMV for contiguous
        CUDA FP16 inputs and keep the fallback for bias or unsupported shapes."""
        from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

        class FakeX:
            is_cuda = True
            dtype = torch.float16
            shape = (2, 4, 2560)

            def __init__(self):
                self.reshape_calls = []

            def reshape(self, *shape):
                self.reshape_calls.append(shape)
                return self

            def is_contiguous(self):
                return True

        class Linear:
            bias = None
            weight = _CudaTensor(320, 2560)

            def __call__(self, value):
                return "fallback"

        x = FakeX()
        seen = {}
        with (
            patch.object(sm70_dense_gemv, "supported", lambda a, b: True),
            patch.object(
                sm70_dense_gemv,
                "linear",
                lambda a, w: (seen.setdefault("x", a), torch.zeros(8, 320))[1],
            ),
        ):
            got = Qwen4ExpForCausalLMMTP._sm70_fp16_linear(object(), x, Linear())
        self.assertEqual(tuple(got.shape), (2, 4, 320))
        self.assertEqual(x.reshape_calls, [(-1, 2560)])
        self.assertIs(seen["x"], x)

        called = {}

        class BiasLinear(Linear):
            bias = _CudaTensor(320)

            def __call__(self, value):
                called["value"] = value
                return "fallback"

        self.assertEqual(
            Qwen4ExpForCausalLMMTP._sm70_fp16_linear(object(), x, BiasLinear()),
            "fallback",
        )
        self.assertIs(called["value"], x)
        with patch.object(sm70_dense_gemv, "supported", lambda a, b: False):
            self.assertEqual(
                Qwen4ExpForCausalLMMTP._sm70_fp16_linear(object(), x, Linear()),
                "fallback",
            )

    def test_sm70_cuda_gdn_wrappers_forward_arguments(self):
        """The wrappers pass the inferred head config, state layout and
        target-verify flags through to the JIT module."""
        calls = []

        class Module:
            def packed_decode(self, *args):
                calls.append(("packed", args))

            def verify(self, *args):
                calls.append(("verify", args))

        batch, h, hv, slots = 2, 4, 12, 2
        mixed_qkv = torch.empty(batch, 256 * h + 128 * hv, dtype=torch.float16)
        a = torch.empty(batch, hv, dtype=torch.float16)
        b = torch.empty_like(a)
        A_log = torch.empty(hv, dtype=torch.float32)
        dt_bias = torch.empty(hv, dtype=torch.float32)
        state = torch.empty(slots, hv, 128, 128, dtype=torch.float16)
        out = torch.empty(batch, 1, hv, 128, dtype=torch.float16)
        indices = torch.zeros(batch, dtype=torch.int32)
        with patch.object(sm70_gdn_decode, "_module", lambda: Module()):
            packed_out, packed_state = sm70_gdn_decode.packed_decode(
                mixed_qkv, a, b, A_log, dt_bias, 0.125, state, out, indices, True
            )
        self.assertIs(packed_out, out)
        self.assertIs(packed_state, state)
        kind, args = calls[0]
        self.assertEqual(kind, "packed")
        self.assertIs(args[0], mixed_qkv)
        self.assertEqual(args[8:], (0.125, h, hv, True))

        tokens = 4
        q = torch.empty(1, tokens, h, 128, dtype=torch.float16)
        k = torch.empty_like(q)
        v = torch.empty(1, tokens, hv, 128, dtype=torch.float16)
        a2 = torch.empty(tokens, hv, dtype=torch.float16)
        b2 = torch.empty_like(a2)
        state2 = torch.empty(slots, hv, 128, 128, dtype=torch.float16)
        indices2 = torch.zeros(1, dtype=torch.int32)
        cu = torch.tensor([0, tokens], dtype=torch.int32)
        inter = torch.empty(slots, tokens, hv, 128, 128, dtype=torch.float16)
        inter_idx = torch.zeros(1, dtype=torch.int32)
        with patch.object(sm70_gdn_decode, "_module", lambda: Module()):
            result = sm70_gdn_decode.verify(
                A_log,
                a2,
                dt_bias,
                1.0,
                20.0,
                q,
                k,
                v,
                b2,
                state2,
                indices2,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu,
                disable_state_update=True,
                intermediate_states_buffer=inter,
                intermediate_state_indices=inter_idx,
            )
        kind, args = calls[1]
        self.assertEqual(kind, "verify")
        self.assertIs(args[0], q)
        self.assertIs(args[9], cu)
        self.assertIs(args[10], inter)
        self.assertIs(result, args[12])
        self.assertEqual(tuple(result.shape), tuple(v.shape))
        self.assertAlmostEqual(args[13], 128**-0.5)
        self.assertEqual(
            args[14:], (1.0, 20.0, 1, tokens, h, hv, True, True, True, False)
        )

    def test_sm70_cuda_gdn_hooks_short_circuit_triton(self):
        """Both GDN entry points dispatch to the SM70 kernels when their gate
        accepts the call, before any Triton launch setup runs."""
        from sglang.kernels.ops.attention.fla import fused_recurrent
        from sglang.kernels.ops.attention.linear import (
            fused_sigmoid_gating_recurrent as recurrent,
        )

        sentinel = object()
        packed_args = {}
        verify_kwargs = {}

        def can_packed(*args):
            packed_args["args"] = args
            return True

        def fake_packed(**kwargs):
            packed_args["kwargs"] = kwargs
            return sentinel

        batch, h, hv = 1, 4, 12
        qkv_dim = 256 * h + 128 * hv
        mixed_qkv = torch.empty(batch, qkv_dim, dtype=torch.float16)
        a = torch.empty(batch, hv, dtype=torch.float16)
        b = torch.empty_like(a)
        A_log = torch.empty(hv, dtype=torch.float32)
        dt_bias = torch.empty(hv, dtype=torch.float32)
        state = torch.empty(2, hv, 128, 128, dtype=torch.float16)
        out = torch.empty(batch, 1, hv, 128, dtype=torch.float16)
        indices = torch.zeros(batch, dtype=torch.int32)
        with (
            patch.object(sm70_gdn_decode, "can_packed_decode", can_packed),
            patch.object(sm70_gdn_decode, "packed_decode", fake_packed),
        ):
            result = fused_recurrent.fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv,
                a,
                b,
                A_log,
                dt_bias,
                0.125,
                state,
                out,
                indices,
                use_qk_l2norm_in_kernel=True,
            )
        self.assertIs(result, sentinel)
        self.assertEqual(len(packed_args["args"]), 8)
        self.assertEqual(packed_args["kwargs"]["scale"], 0.125)
        self.assertTrue(packed_args["kwargs"]["use_qk_l2norm_in_kernel"])

        seen_verify = {}

        def can_verify(*args, **kwargs):
            seen_verify["args"] = args
            seen_verify["kwargs"] = kwargs
            return True

        def fake_verify(**kwargs):
            seen_verify["call"] = kwargs
            return sentinel

        q = torch.empty(1, 2, h, 128, dtype=torch.float16)
        k = torch.empty_like(q)
        v = torch.empty(1, 2, hv, 128, dtype=torch.float16)
        a2 = torch.empty(2, hv, dtype=torch.float16)
        b2 = torch.empty_like(a2)
        state2 = torch.empty(2, hv, 128, 128, dtype=torch.float16)
        indices2 = torch.zeros(1, dtype=torch.int32)
        cu = torch.tensor([0, 2], dtype=torch.int32)
        with (
            patch.object(sm70_gdn_decode, "can_verify", can_verify),
            patch.object(sm70_gdn_decode, "verify", fake_verify),
        ):
            result = recurrent.fused_sigmoid_gating_delta_rule_update(
                A_log=A_log,
                a=a2,
                dt_bias=dt_bias,
                softplus_beta=1.0,
                softplus_threshold=20.0,
                q=q,
                k=k,
                v=v,
                b=b2,
                initial_state_source=state2,
                initial_state_indices=indices2,
                cu_seqlens=cu,
                disable_state_update=True,
            )
        self.assertIs(result, sentinel)
        self.assertIs(seen_verify["kwargs"]["cu_seqlens"], cu)
        self.assertIs(seen_verify["call"]["q"], q)
        self.assertIs(seen_verify["call"]["cu_seqlens"], cu)


if __name__ == "__main__":
    unittest.main()
