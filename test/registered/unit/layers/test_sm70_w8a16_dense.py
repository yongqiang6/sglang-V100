"""CPU contracts of the opt-in SM70 W8A16 dense quantization and dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import torch
from torch import nn

from sglang.kernels.ops.gemm import sm70_w8a16_dense as w8
from sglang.srt.environ import envs
from sglang.srt.layers import hyperconnection
from sglang.srt.layers.quantization import unquant
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.models import dflash
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _fake_cuda_weight(shape, dtype=torch.float16):
    return torch.empty(shape, dtype=dtype)


class TestSm70W8A16Dense(CustomTestCase):
    def test_quantize_gate_accepts_only_allowlisted_fp16_dense_shapes(self):
        layer = SimpleNamespace(
            prefix="model.layers.0.linear_attn.in_proj_qkvz",
            weight=_fake_cuda_weight((320, 2560)),
        )
        with (
            patch.object(w8, "w8a16_dense_enabled", lambda: True),
            patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock) as cuda,
        ):
            cuda.return_value = True
            self.assertTrue(w8.should_quantize_linear(layer))
            for suffix in (
                ".out_proj",
                ".qkv_proj",
                ".o_proj",
                ".shared_expert.gate_up_proj",
                ".shared_expert.down_proj",
            ):
                layer.prefix = "model.layers.0.attn" + suffix
                with self.subTest(suffix=suffix):
                    self.assertTrue(w8.should_quantize_linear(layer))

            rejected = {
                "not allowed": (
                    "model.layers.0.mlp.gate_up_proj",
                    _fake_cuda_weight((320, 2560), torch.float16),
                ),
                "indexer": (
                    "model.layers.0.indexer.qkv_proj",
                    _fake_cuda_weight((320, 2560), torch.float16),
                ),
                "lm_head": (
                    "lm_head.qkv_proj",
                    _fake_cuda_weight((320, 2560), torch.float16),
                ),
                "vision": (
                    "vision.qkv_proj",
                    _fake_cuda_weight((320, 2560), torch.float16),
                ),
                "ple": (
                    "model.layers.0.ple.out_proj",
                    _fake_cuda_weight((320, 2560), torch.float16),
                ),
                "embed": (
                    "model.embed.out_proj",
                    _fake_cuda_weight((320, 2560), torch.float16),
                ),
                "conv1d": (
                    "model.layers.0.conv1d.out_proj",
                    _fake_cuda_weight((320, 2560), torch.float16),
                ),
                "dtype": (
                    "model.layers.0.attn.qkv_proj",
                    _fake_cuda_weight((320, 2560), torch.bfloat16),
                ),
                "ndim": (
                    "model.layers.0.attn.qkv_proj",
                    _fake_cuda_weight((4, 8, 32)),
                ),
                "small n": (
                    "model.layers.0.attn.qkv_proj",
                    _fake_cuda_weight((152, 2560)),
                ),
                "small k": (
                    "model.layers.0.attn.qkv_proj",
                    _fake_cuda_weight((320, 128)),
                ),
                "k unaligned": (
                    "model.layers.0.attn.qkv_proj",
                    _fake_cuda_weight((320, 2576)),
                ),
                "n unaligned": (
                    "model.layers.0.attn.qkv_proj",
                    _fake_cuda_weight((324, 2560)),
                ),
            }
            for name, (prefix, weight) in rejected.items():
                with self.subTest(name):
                    self.assertFalse(
                        w8.should_quantize_linear(
                            SimpleNamespace(prefix=prefix, weight=weight)
                        )
                    )
            cuda.return_value = False
            layer.prefix = "model.layers.0.linear_attn.in_proj_qkvz"
            self.assertFalse(w8.should_quantize_linear(layer))
        with patch.object(w8, "w8a16_dense_enabled", lambda: False):
            self.assertFalse(w8.should_quantize_linear(layer))

    def test_enabled_requires_flag_and_sm70(self):
        with envs.SGLANG_SM70_W8A16_DENSE.override(False):
            self.assertFalse(w8.w8a16_dense_enabled())
        with (
            envs.SGLANG_SM70_W8A16_DENSE.override(True),
            patch.object(torch.cuda, "get_device_capability", lambda device: (7, 0)),
        ):
            self.assertTrue(w8.w8a16_dense_enabled())
        with (
            envs.SGLANG_SM70_W8A16_DENSE.override(True),
            patch.object(torch.cuda, "get_device_capability", lambda device: (8, 0)),
        ):
            self.assertFalse(w8.w8a16_dense_enabled())

    def test_quantize_weight_is_symmetric_int8_with_fp16_row_scales(self):
        w_f16 = torch.randn(16, 64, dtype=torch.float16)
        w_f16[0].zero_()
        w_u8, scales = w8.quantize_w8a16_weight(w_f16)
        self.assertEqual(w_u8.shape, w_f16.shape)
        self.assertEqual(w_u8.dtype, torch.uint8)
        self.assertEqual(scales.shape, (16,))
        self.assertEqual(scales.dtype, torch.float16)
        self.assertTrue(w_u8.is_contiguous())
        self.assertTrue(scales.is_contiguous())
        self.assertEqual(scales[0].item(), 0.0)
        self.assertTrue((scales[1:] > 0).all())
        dequant = (w_u8.to(torch.int16) - 128).to(torch.float16) * scales[:, None]
        # Each dequantized row is within half a quantized step of the source.
        err = (w_f16.float() - dequant.float()).abs()
        self.assertTrue((err <= scales.float()[:, None] * 0.55 + 1e-3).all())

    def test_linear_dispatch_covers_every_kernel_band(self):
        calls = []

        class FakeExt:
            def w8a16_gemv(self, x, w, sc, bias):
                calls.append(("gemv", x.shape, bias))
                return torch.zeros((x.shape[0], w.shape[0]), dtype=x.dtype)

            def w8a16_hmma(self, x, w, sc, bias, partials, counters, epi, scale):
                calls.append(("hmma", x.shape, bias, epi, scale))
                return torch.zeros((x.shape[0], w.shape[0]), dtype=x.dtype)

            def dequant_u8(self, w, sc):
                calls.append(("dequant",))
                return torch.zeros(w.shape, dtype=torch.float16)

        ws = (torch.empty(0), torch.empty(0))
        with (
            patch.object(w8, "_load_ext", lambda: FakeExt()),
            patch.object(w8, "_get_workspace", lambda device: ws),
        ):
            x = torch.zeros(2, 64, dtype=torch.float16)
            w_u8 = torch.empty(320, 64, dtype=torch.uint8)
            scales = torch.ones(320, dtype=torch.float16)
            self.assertEqual(
                tuple(w8.w8a16_linear(x, w_u8, scales).shape), (2, 320)
            )
            self.assertEqual(calls[-1][0], "gemv")

            calls.clear()
            x4 = torch.zeros(4, 64, dtype=torch.float16)
            w8.w8a16_linear(x4, w_u8, scales)
            self.assertEqual(calls[-1][0], "gemv")

            calls.clear()
            x5 = torch.zeros(5, 64, dtype=torch.float16)
            w_big = torch.empty(8192, 64, dtype=torch.uint8)
            s_big = torch.ones(8192, dtype=torch.float16)
            with envs.SGLANG_SM70_W8A16_HMMA_MIN_M.override(4):
                w8.w8a16_linear(x4, w_u8, scales)
                self.assertEqual(calls[-1][0], "hmma")
                calls.clear()
                w8.w8a16_linear(x, w_u8, scales)
                self.assertEqual(calls[-1][0], "gemv")
                calls.clear()
                w8.w8a16_linear(x5, w_big, s_big)
                self.assertEqual(calls[-1][0], "gemv")
                calls.clear()
                misaligned = torch.zeros(4 * 64 + 1, dtype=torch.float16)[1:].view(
                    4, 64
                )
                w8.w8a16_linear(misaligned, w_u8, scales)
                self.assertEqual(calls[-1][0], "gemv")

            calls.clear()
            w8.w8a16_linear(x5, w_big, s_big)
            self.assertEqual(calls[-1][0], "gemv")

            calls.clear()
            w_small = torch.empty(640, 64, dtype=torch.uint8)
            s_small = torch.ones(640, dtype=torch.float16)
            w8.w8a16_linear(
                x5, w_small, s_small, bias=torch.zeros(640, dtype=torch.float16)
            )
            self.assertEqual(calls[-1][0], "hmma")
            self.assertEqual(calls[-1][3:], (0, 1.0))

            calls.clear()
            x64 = torch.zeros(64, 64, dtype=torch.float16)
            w8.w8a16_linear(x64, w_small, s_small)
            self.assertEqual(calls[-1][0], "hmma")

            calls.clear()
            x65 = torch.zeros(65, 64, dtype=torch.float16)
            out = w8.w8a16_linear(x65, w_small, s_small)
            self.assertEqual(calls[0], ("dequant",))
            self.assertEqual(tuple(out.shape), (65, 640))

            calls.clear()
            x0 = torch.zeros(0, 64, dtype=torch.float16)
            out0 = w8.w8a16_linear(x0, w_small, s_small)
            self.assertEqual(tuple(out0.shape), (0, 640))
            self.assertEqual(calls, [])

    def test_hc_mix_dispatch_covers_small_hmma_and_dequant(self):
        calls = []

        class FakeExt:
            def w8a16_hc_mix_small(self, x, wd, sd, wu, su, hc, hs):
                calls.append(("small", x.shape, hc, hs))
                return torch.zeros((x.shape[0], hs), dtype=x.dtype)

            def w8a16_hmma(self, x, w, sc, bias, partials, counters, epi, scale):
                calls.append(("hmma", x.shape, w.shape, epi, scale))
                return torch.zeros((x.shape[0], w.shape[0]), dtype=x.dtype)

            def hc_sigmoid_mul_mean(self, up, x, hc, hs):
                calls.append(("epilogue", up.shape, x.shape))
                return torch.zeros((up.shape[0], hs), dtype=x.dtype)

            def dequant_u8(self, w, sc):
                calls.append(("dequant", w.shape))
                return torch.zeros(w.shape, dtype=torch.float16)

        ws = (torch.empty(0), torch.empty(0))
        with (
            patch.object(w8, "_load_ext", lambda: FakeExt()),
            patch.object(w8, "_get_workspace", lambda device: ws),
        ):
            wd = torch.empty(8, 8, dtype=torch.uint8)
            wu = torch.empty(8, 8, dtype=torch.uint8)
            s = torch.ones(8, dtype=torch.float16)
            x = torch.zeros(2, 8, dtype=torch.float16)
            out = w8.w8a16_hc_mix(x, wd, s, wu, s, 2, 4)
            self.assertEqual(calls[-1][0], "small")
            self.assertEqual(tuple(out.shape), (2, 4))

            calls.clear()
            x4 = torch.zeros(4, 8, dtype=torch.float16)
            w8.w8a16_hc_mix(x4, wd, s, wu, s, 2, 4)
            self.assertEqual(calls[-1][0], "small")

            calls.clear()
            with envs.SGLANG_SM70_W8A16_HMMA_MIN_M.override(4):
                w8.w8a16_hc_mix(x4, wd, s, wu, s, 2, 4)
                self.assertEqual(
                    [c[0] for c in calls], ["hmma", "hmma", "epilogue"]
                )

            calls.clear()
            x5 = torch.zeros(5, 8, dtype=torch.float16)
            w8.w8a16_hc_mix(x5, wd, s, wu, s, 2, 4)
            self.assertEqual([c[0] for c in calls], ["hmma", "hmma", "epilogue"])
            self.assertEqual(calls[0][3], 1)
            self.assertAlmostEqual(calls[0][4], 0.5)
            self.assertEqual(calls[1][3], 0)

            calls.clear()
            x65 = torch.zeros(65, 8, dtype=torch.float16)
            w8.w8a16_hc_mix(x65, wd, s, wu, s, 2, 4)
            self.assertEqual([c[0] for c in calls], ["dequant", "dequant", "epilogue"])

    def test_gated_residual_post_load_quantizes_weights_and_frees_fp16(self):
        buffers = {}

        class FakeResidual:
            def __init__(self):
                self._sm70_pair_sharded = False
                self.hc_count = 4
                self.hidden_size = 16
                self.input_mix_weight_down = nn.Linear(
                    64, 64, bias=False, dtype=torch.float16
                )
                self.input_mix_weight_up = nn.Linear(
                    64, 64, bias=False, dtype=torch.float16
                )

            def register_buffer(self, name, value):
                buffers[name] = value

        residual = FakeResidual()
        old_wd = residual.input_mix_weight_down.weight
        old_wu = residual.input_mix_weight_up.weight
        with (
            patch.object(w8, "w8a16_dense_enabled", lambda: True),
            patch.object(w8, "preinit_w8a16_runtime", lambda device: True),
            patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock) as cuda,
        ):
            cuda.return_value = True
            hyperconnection.GatedResidual._sm70_w8a16_post_load(residual)
        self.assertEqual(residual.input_mix_weight_down.weight.dtype, torch.uint8)
        self.assertEqual(residual.input_mix_weight_up.weight.dtype, torch.uint8)
        self.assertIn("input_mix_weight_down_scale", buffers)
        self.assertIn("input_mix_weight_up_scale", buffers)
        self.assertEqual(old_wd.data.numel(), 0)
        self.assertEqual(old_wu.data.numel(), 0)

        rejected = FakeResidual()
        rejected_wd = rejected.input_mix_weight_down.weight
        with patch.object(w8, "w8a16_dense_enabled", lambda: True):
            hyperconnection.GatedResidual._sm70_w8a16_post_load(rejected)
        self.assertIs(rejected.input_mix_weight_down.weight, rejected_wd)
        self.assertEqual(buffers.keys(), {
            "input_mix_weight_down_scale",
            "input_mix_weight_up_scale",
        })

    def test_gated_residual_mix_routes_uint8_weights_to_w8a16_kernel(self):
        seen = {}

        def fake_mix(x, wd, sd, wu, su, hc, hs):
            seen["args"] = (x, wd, sd, wu, su, hc, hs)
            return torch.zeros((x.shape[0], hs), dtype=torch.float16)

        residual = SimpleNamespace(
            _sm70_pair_sharded=False,
            hc_count=2,
            hidden_size=4,
            params_dtype=torch.float16,
            input_mix_weight_down=SimpleNamespace(
                weight=torch.empty(8, 8, dtype=torch.uint8)
            ),
            input_mix_weight_up=SimpleNamespace(
                weight=torch.empty(8, 8, dtype=torch.uint8)
            ),
            input_mix_weight_down_scale=torch.ones(8, dtype=torch.float16),
            input_mix_weight_up_scale=torch.ones(8, dtype=torch.float16),
            config=SimpleNamespace(hc_per_branch_norm=True),
            _gate_stream=None,
        )
        x = torch.zeros(2, 8, dtype=torch.float16)
        with patch.object(w8, "w8a16_hc_mix", fake_mix):
            mixed, residuals = hyperconnection.GatedResidual.mix(
                residual, x, normalized_input=x
            )
        self.assertEqual(tuple(mixed.shape), (2, 4))
        self.assertEqual(seen["args"][5:], (2, 4))
        self.assertIs(residuals[2], None)

    def test_unquantized_linear_process_and_apply_use_w8a16(self):
        layer = nn.Module()
        layer.prefix = "model.layers.0.linear_attn.in_proj_qkvz"
        layer.weight = nn.Parameter(torch.randn(32, 32, dtype=torch.float16))
        method = UnquantizedLinearMethod()
        calls = []

        class FakeExt:
            pass

        with (
            patch.object(unquant, "_is_cpu", False),
            patch.object(unquant, "_is_cpu_amx_available", False),
            patch.object(w8, "should_quantize_linear", lambda mod: mod is layer),
            patch.object(w8, "preinit_w8a16_runtime", lambda device: True),
            patch.object(
                w8,
                "w8a16_linear",
                lambda x, weight, scale, bias=None: calls.append(
                    (x, weight, scale, bias)
                )
                or torch.zeros((x.shape[0], weight.shape[0]), dtype=x.dtype),
            ),
        ):
            method.process_weights_after_loading(layer)
            self.assertEqual(layer.weight.dtype, torch.uint8)
            self.assertIsNotNone(layer.w8a16_scale)
            x = torch.zeros(2, 32, dtype=torch.float16)
            out = method.apply(layer, x)
            self.assertEqual(tuple(out.shape), (2, 32))
            self.assertIs(calls[-1][1], layer.weight)
            self.assertIs(calls[-1][2], layer.w8a16_scale)
            out_storage = torch.empty_like(out)
            method.apply_into(layer, x, out_storage)
            self.assertEqual(len(calls), 2)

        layer2 = nn.Module()
        layer2.prefix = "model.layers.0.linear_attn.in_proj_qkvz"
        layer2.weight = nn.Parameter(torch.randn(32, 32, dtype=torch.float16))
        with (
            patch.object(unquant, "_is_cpu", False),
            patch.object(unquant, "_is_cpu_amx_available", False),
            patch.object(w8, "should_quantize_linear", lambda mod: True),
            patch.object(w8, "preinit_w8a16_runtime", lambda device: False),
            patch.object(
                unquant,
                "maybe_pad_weight_for_gfx115",
                lambda weight: weight,
            ),
        ):
            method.process_weights_after_loading(layer2)
        self.assertEqual(layer2.weight.dtype, torch.float16)

    def test_loader_calls_sm70_post_load_hook(self):
        calls = []

        class Child(nn.Module):
            def _sm70_w8a16_post_load(self):
                calls.append("post_load")

        model = nn.Module()
        model.child = Child()
        DefaultModelLoader.postprocess_weights(model, torch.device("cpu"))
        self.assertEqual(calls, ["post_load"])

    def test_dflash_w8_draft_logits_uses_quantized_head_and_falls_back(self):
        class FakeLogitsExt:
            pass

        lm_head = SimpleNamespace(
            weight=torch.empty(8, 4, dtype=torch.float16),
            org_vocab_size=6,
        )
        draft_model = SimpleNamespace(
            lm_head=lm_head,
            _sm70_w8_lm_head_checked=True,
            _sm70_w8_lm_head_u8=torch.zeros(6, 4, dtype=torch.uint8),
            _sm70_w8_lm_head_scale=torch.ones(6, dtype=torch.float16),
        )
        hidden = torch.zeros(2, 4, dtype=torch.float16)
        fake_logits = torch.randn(2, 6)
        with (
            patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock) as cuda,
            patch(
                "sglang.srt.models.dflash.get_parallel",
                lambda: SimpleNamespace(tp_size=1),
            ),
            patch(
                "sglang.kernels.ops.gemm.sm70_w8a16_dense.w8a16_linear",
                lambda x, w, s: fake_logits,
            ),
        ):
            cuda.return_value = True
            got = dflash._sm70_w8_draft_logits(draft_model, hidden)
        self.assertIs(got, fake_logits)

        # Without a quantized head the helper returns None and candidate_topk
        # keeps the dense matmul path.
        self.assertIsNone(
            dflash._sm70_w8_draft_logits(
                SimpleNamespace(lm_head=lm_head), hidden
            )
        )

        model = SimpleNamespace(
            lm_head=lm_head,
            candidate_selector=SimpleNamespace(top_k=3),
            _sm70_w8_lm_head_checked=True,
            _sm70_w8_lm_head_u8=torch.zeros(6, 4, dtype=torch.uint8),
            _sm70_w8_lm_head_scale=torch.ones(6, dtype=torch.float16),
            _transform_unary_logits=lambda logits: logits.float(),
        )
        with (
            patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock) as cuda,
            patch(
                "sglang.srt.models.dflash.get_parallel",
                lambda: SimpleNamespace(tp_size=1),
            ),
            patch(
                "sglang.kernels.ops.gemm.sm70_w8a16_dense.w8a16_linear",
                lambda x, w, s: fake_logits,
            ),
            patch.object(dflash, "_flashinfer_top_k", None),
        ):
            cuda.return_value = True
            ids, vals = dflash.DFlash2DraftModel.compute_candidates(model, hidden)
        expected_vals, expected_ids = torch.topk(fake_logits, 3, dim=-1)
        self.assertTrue(torch.equal(ids, expected_ids))
        self.assertTrue(torch.equal(vals, expected_vals.float()))

    def test_dflash_maybe_init_w8_head_is_opt_in(self):
        fake = SimpleNamespace(
            lm_head=SimpleNamespace(
                weight=torch.empty(8, 4, dtype=torch.float16)
            ),
            _sm70_w8_lm_head_checked=False,
            _sm70_w8_lm_head_u8=None,
            _sm70_w8_lm_head_scale=None,
            _sm70_w8_lm_head_src_ptr=0,
        )
        with envs.SGLANG_SM70_W8A16_DENSE.override(False):
            self.assertFalse(
                dflash.DFlash2DraftModel.maybe_init_sm70_w8_lm_head(fake)
            )
        self.assertTrue(fake._sm70_w8_lm_head_checked)


if __name__ == "__main__":
    unittest.main()
