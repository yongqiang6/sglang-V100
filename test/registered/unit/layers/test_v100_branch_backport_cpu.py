"""CPU regression cases for V100 branch backports (v100 commit 52996dfe53)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.jit.utils import KERNEL_PATH
from sglang.kernels.ops.attention import qsa_indexer as qsa_ops
from sglang.kernels.ops.moe import sm70_nvfp4_moe_decode as sm70
from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa.graph_metadata import _sm70_graph_page_tiles
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer
from sglang.srt.models.qwen4_exp import Qwen4ExpAttentionDecoderLayer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _fake_indexer(cache_dtype):
    return SimpleNamespace(
        index_head_dim=128,
        rotary_emb=SimpleNamespace(
            rotary_dim=64,
            mrope_section=None,
            mrope_interleaved_glm=False,
            cos_sin_cache=SimpleNamespace(is_cuda=True, dtype=cache_dtype),
        ),
    )


def _fake_tensor(dtype=torch.float16):
    return SimpleNamespace(is_cuda=True, dtype=dtype, device=torch.device("cuda"))


class TestV100Backport52996CPU(CustomTestCase):
    def test_qsa_fp16_rope_cache_fused_prep_gate(self):
        fp16_tensor = _fake_tensor(torch.float16)
        bf16_tensor = _fake_tensor(torch.bfloat16)
        with patch("torch.cuda.get_device_capability", return_value=(7, 0)):
            self.assertTrue(
                QSAIndexer._use_fused_prep(_fake_indexer(torch.float16), fp16_tensor)
            )
            self.assertFalse(
                QSAIndexer._use_fused_prep(_fake_indexer(torch.float16), bf16_tensor)
            )
            self.assertTrue(
                QSAIndexer._use_fused_prep(_fake_indexer(torch.float32), bf16_tensor)
            )
        with patch("torch.cuda.get_device_capability", return_value=(8, 0)):
            self.assertFalse(
                QSAIndexer._use_fused_prep(_fake_indexer(torch.float16), fp16_tensor)
            )
            self.assertTrue(
                QSAIndexer._use_fused_prep(_fake_indexer(torch.float32), fp16_tensor)
            )

    def test_qsa_indexer_jit_module_encodes_cache_dtype(self):
        with (
            patch.object(qsa_ops, "load_jit", return_value=object()) as load_jit,
            patch.object(qsa_ops, "is_arch_support_pdl", return_value=False),
        ):
            qsa_ops._jit_qsa_indexer_module(
                torch.float16, torch.float16, 64, True, torch.float16
            )
        args = load_jit.call_args.args
        self.assertEqual(args[0], "qsa_indexer")
        self.assertEqual(args[-1], "fp16_t")
        wrappers = load_jit.call_args.kwargs["cuda_wrappers"]
        self.assertIn("fp16_t", wrappers[0][1])
        with self.assertRaisesRegex(RuntimeError, "Unsupported RoPE cache dtype"):
            qsa_ops._jit_qsa_indexer_module(
                torch.float16, torch.float16, 128, True, torch.bfloat16
            )

    def test_qsa_indexer_wrappers_forward_cache_dtype(self):
        class Module:
            def __init__(self):
                self.calls = {}

            def q_prep(self, *args):
                self.calls["q_prep"] = args

            def k_compress(self, *args):
                self.calls["k_compress"] = args

        module = Module()
        with patch.object(
            qsa_ops, "_jit_qsa_indexer_module", return_value=module
        ) as jit:
            qk = torch.empty(2, 5 * 128, dtype=torch.float16)
            positions = torch.zeros(3, 2, dtype=torch.long)
            cache = torch.empty(16, 64, dtype=torch.float16)
            axis_map = torch.zeros(32, dtype=torch.int32)
            weight = torch.empty(128, dtype=torch.float16)
            cache_loc = torch.zeros(2, dtype=torch.long)
            key_state = torch.empty(16, 128, dtype=torch.float16)
            rope_positions = torch.empty(16, 3, dtype=torch.long)
            q_out = qsa_ops.qsa_index_q_norm_rope_store(
                qk,
                positions,
                cache,
                axis_map,
                weight,
                cache_loc,
                key_state,
                rope_positions,
                4,
                64,
                1e-6,
                True,
            )
            self.assertEqual(q_out.shape, (2, 4, 128))
            jit.assert_called_once_with(
                torch.float16, torch.float16, 128, True, torch.float16
            )

            jit.reset_mock()
            compressed = torch.empty(16, 128, dtype=torch.float8_e4m3fn)
            group_locs = torch.zeros(3, 4, dtype=torch.int32)
            write_locs = torch.zeros(3, dtype=torch.int32)
            qsa_ops.qsa_index_k_compress_store(
                key_state,
                group_locs,
                rope_positions,
                cache,
                axis_map,
                weight,
                write_locs,
                compressed,
                4,
                64,
                1e-6,
                True,
            )
            jit.assert_called_once_with(
                torch.float16,
                torch.float8_e4m3fn,
                128,
                True,
                torch.float16,
            )
            self.assertIn("k_compress", module.calls)

    def test_sm70_graph_page_tiles_stay_capped_at_4096_ctas(self):
        self.assertEqual(_sm70_graph_page_tiles(1, 129), 2)
        self.assertEqual(_sm70_graph_page_tiles(8, 8192), 64)
        self.assertEqual(_sm70_graph_page_tiles(16, 8192), 64)
        self.assertEqual(_sm70_graph_page_tiles(64, 8192), 64)
        self.assertEqual(_sm70_graph_page_tiles(128, 8192), 32)
        self.assertEqual(_sm70_graph_page_tiles(4096, 8192), 1)
        self.assertEqual(_sm70_graph_page_tiles(8192, 8192), 1)
        self.assertEqual(_sm70_graph_page_tiles(3, 1), 1)

    def test_qwen4_qk_norm_override_honors_current_stream_flag(self):
        layer = Qwen4ExpAttentionDecoderLayer.__new__(Qwen4ExpAttentionDecoderLayer)
        layer.__dict__.update(
            head_dim=2,
            q_norm=lambda x: x + 1,
            k_norm=lambda x: x - 1,
            _qk_norm_on_current_stream=True,
        )
        q = torch.zeros(2, 2)
        k = torch.zeros(2, 2)
        q_out, k_out = Qwen4ExpAttentionDecoderLayer._apply_qk_norm(layer, q, k)
        self.assertTrue(torch.equal(q_out, torch.ones(2, 2)))
        self.assertTrue(torch.equal(k_out, torch.full((2, 2), -1.0)))

        layer._qk_norm_on_current_stream = False
        sentinel = (object(), object())
        with patch.object(
            Qwen3_5AttentionDecoderLayer, "_apply_qk_norm", return_value=sentinel
        ) as base:
            result = Qwen4ExpAttentionDecoderLayer._apply_qk_norm(layer, q, k)
        self.assertIs(result, sentinel)
        base.assert_called_once_with(q, k)

    def _nvfp4_inputs(self, rows=2, misalign_scales=False):
        hidden = torch.empty(rows, sm70.HIDDEN_SIZE, dtype=torch.float16)
        w13 = torch.empty(4, dtype=torch.int32)
        w2 = torch.empty(4, dtype=torch.int32)

        def byte_tensor(offset=0):
            return torch.empty(8 + offset, dtype=torch.uint8)[offset : offset + 8]

        w13_scales = byte_tensor(1 if misalign_scales else 0)
        w2_scales = byte_tensor(0)
        w13_global = torch.empty(4, dtype=torch.float32)
        w2_global = torch.empty(4, dtype=torch.float32)
        topk_ids = torch.zeros(rows, sm70.TOP_K, dtype=torch.int32)
        topk_weights = torch.zeros(rows, sm70.TOP_K, dtype=torch.float32)
        return (
            hidden,
            w13,
            w2,
            w13_scales,
            w2_scales,
            w13_global,
            w2_global,
            topk_ids,
            topk_weights,
        )

    def test_nvfp4_wrapper_selects_fused_legacy_and_compact_paths(self):
        class FakeExt:
            def __init__(self):
                self.calls = []

            def decode(self, *args):
                self.calls.append(("decode", args))
                return args[-1]

            def decode_legacy(self, *args):
                self.calls.append(("decode_legacy", args))
                return args[-1]

        rows = 2
        num_routes = rows * sm70.TOP_K
        ext = FakeExt()
        with patch.object(sm70, "_load_ops", return_value=ext):
            inputs = self._nvfp4_inputs(rows)
            with envs.SGLANG_V100_NVFP4_MOE_HALF_PARTIALS.override(False):
                out = sm70.sm70_nvfp4_moe_decode(*inputs)
            method, args = ext.calls[-1]
            self.assertEqual(method, "decode")
            self.assertIs(out, args[-1])
            self.assertEqual(
                args[-4].shape, (num_routes, 2 * sm70.INTERMEDIATE_SIZE)
            )
            self.assertEqual(args[-4].dtype, torch.float32)
            self.assertEqual(args[-3].numel(), 0)
            self.assertEqual(args[-2].numel(), 0)

            misaligned = self._nvfp4_inputs(rows, misalign_scales=True)
            with envs.SGLANG_V100_NVFP4_MOE_HALF_PARTIALS.override(False):
                out = sm70.sm70_nvfp4_moe_decode(*misaligned)
            method, args = ext.calls[-1]
            self.assertEqual(method, "decode_legacy")
            self.assertIs(out, args[-1])
            self.assertEqual(
                args[-4].shape, (sm70._GATE_UP_SPLITS, num_routes, 2 * sm70.INTERMEDIATE_SIZE)
            )
            self.assertEqual(args[-4].dtype, torch.float32)

            with envs.SGLANG_V100_NVFP4_MOE_HALF_PARTIALS.override(True):
                out = sm70.sm70_nvfp4_moe_decode(*inputs)
            method, args = ext.calls[-1]
            self.assertEqual(method, "decode_legacy")
            self.assertIs(out, args[-1])
            self.assertEqual(
                args[-4].shape, (sm70._GATE_UP_SPLITS, num_routes, 2 * sm70.INTERMEDIATE_SIZE)
            )
            self.assertEqual(args[-4].dtype, torch.float16)

    def test_nvfp4_fused_route_cap_matches_python_row_cap(self):
        source = (
            KERNEL_PATH / "csrc" / "moe" / "sm70_nvfp4_moe_decode.cu"
        ).read_text()
        self.assertIn(f"constexpr int kMaxTokens = {sm70.MAX_TOKENS};", source)
        self.assertIn("constexpr int kMaxRoutes = kMaxTokens * kTopK;", source)
        self.assertIn('m.def("decode_legacy"', source)


if __name__ == "__main__":
    unittest.main()
