"""CPU regression cases for V100 branch backports (v100 commit 52996dfe53)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.jit.utils import KERNEL_PATH
from sglang.kernels.ops.attention import qsa_indexer as qsa_ops
from sglang.kernels.ops.moe import sm70_nvfp4_moe_decode as sm70
from sglang.kernels.ops.moe import sm70_nvfp4_moe_prefill as sm70_pf
from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa.graph_metadata import _sm70_graph_page_tiles
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.layers.attention.qsa import mqa as qsa_mqa
from sglang.srt.layers.attention.qsa import qsa_indexer as qsa_indexer_mod
from sglang.srt.layers.attention.qsa import sm70 as qsa_sm70
from sglang.srt.layers.attention.qsa.metadata import QSAIndexerMetadata
from sglang.srt.layers.moe.moe_runner import marlin as marlin_mod
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.quantization.modelopt_quant import _slice_ep_input_scales
from sglang.srt.managers.schedule_policy import (
    PrefillAdder,
    _cache_aligned_final_chunk,
)
from sglang.srt.model_executor.runner import sm70_tilelang_warmup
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

    def test_qwen4_ring4_hc_reuses_or_prepares_gate_before_reducing(self):
        from unittest.mock import MagicMock

        from sglang.srt.distributed.device_communicators.ring4_all_reduce import (
            Ring4AllReduce,
        )
        from sglang.srt.layers.layer_boundary.layout import SumGroup
        from sglang.srt.model_executor.forward_mode import ForwardMode

        comm = MagicMock(spec=Ring4AllReduce)
        comm.disabled = False
        comm.fuse_hc = True
        comm.should_custom_ar.return_value = True
        hc = SimpleNamespace(
            _gate_stream=None,
            block_inject_weight=SimpleNamespace(
                weight=torch.empty(4, 10240, dtype=torch.float16)
            ),
        )
        layer = SimpleNamespace(
            _hc_norms=object(), attn_hyper_connection=hc, mlp_hyper_connection=hc
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        x = torch.empty(8, 2560, dtype=torch.float16)
        residual = torch.empty(8, 10240, dtype=torch.float16)
        normed = torch.empty_like(residual)
        partials = torch.empty(8, 8, 4)
        run = Qwen4ExpAttentionDecoderLayer._ring4_hc
        with (
            patch(
                "sglang.srt.layers.layer_boundary.layout._sum_group",
                return_value=SimpleNamespace(ca_comm=comm),
            ),
            patch(
                "sglang.kernels.ops.elementwise.hc_combine._hc_gate_partials",
                return_value=partials,
            ) as gate,
        ):
            args = (layer, x, residual, normed)
            run(*args, partials, batch, SumGroup.ATTN_TP, True)
            gate.assert_not_called()
            comm.custom_all_reduce.assert_called_once_with(x, hc=(residual, partials))
            comm.custom_all_reduce.reset_mock()
            run(*args, None, batch, SumGroup.TP, False)
            gate.assert_called_once_with(normed, hc.block_inject_weight.weight)
            comm.custom_all_reduce.assert_called_once_with(x, hc=(residual, partials))
            comm.custom_all_reduce.reset_mock()
            comm.fuse_hc = False
            self.assertIsNone(run(*args, None, batch, SumGroup.TP, False))
            comm.fuse_hc = True
            batch.forward_mode = ForwardMode.DECODE
            self.assertIsNone(run(*args, None, batch, SumGroup.TP, False))
            gate.assert_called_once()
            comm.custom_all_reduce.assert_not_called()

    def test_qwen4_full_down_uses_one_fused_store_and_one_reduction(self):
        from unittest.mock import MagicMock

        from sglang.srt.layers.moe import qwen4_ring4

        hidden, *weights, ids, scores = self._nvfp4_inputs(17)
        comm = MagicMock()
        shared = torch.empty_like(hidden)
        with (
            envs.SGLANG_V100_MOE_DOWN_RING4_OVERLAP.override(False),
            envs.SGLANG_V100_MOE_DOWN_FUSE_SHARED.override(False),
            patch.object(torch.cuda, "current_stream") as current,
            patch.object(torch.cuda, "stream"),
            patch.object(torch.Tensor, "record_stream"),
            patch.object(qwen4_ring4, "shared_gate_values") as gate,
            patch.object(sm70, "_load_ops") as load,
        ):
            out = qwen4_ring4.down_ring4(
                hidden, weights, ids, scores, shared, hidden[0], comm, full_batch=True
            )
            current.return_value.wait_stream.assert_called_once_with(comm.down_stream)
            native = load.return_value
            native.gate_only.assert_called_once()
            native.down_rows.assert_not_called()
            native.down_rows_shared.assert_called_once()
            args = native.down_rows_shared.call_args.args
            self.assertEqual(args[0].shape[0], 17)
            self.assertIs(args[-2], shared)
            self.assertIs(args[-1], gate.return_value)
            comm.custom_all_reduce.assert_called_once_with(args[-3])
            self.assertIs(out, comm.custom_all_reduce.return_value)

            comm.custom_all_reduce.reset_mock()
            partial = qwen4_ring4.down_ring4(
                hidden,
                weights,
                ids,
                scores,
                shared,
                hidden[0],
                comm,
                full_batch=True,
                defer_sum=True,
            )
            self.assertIs(partial, native.down_rows_shared.call_args.args[-3])
            comm.custom_all_reduce.assert_not_called()
            self.assertIsNone(
                qwen4_ring4.down_ring4(
                    hidden, weights, ids, scores, None, None, comm, full_batch=True
                )
            )
            comm.custom_all_reduce.assert_not_called()

    def test_qwen4_down_overlap_completes_ffn_once(self):
        from unittest.mock import MagicMock

        from sglang.srt.models import qwen4_exp

        hidden = self._nvfp4_inputs(16)[0]
        reduced = torch.empty_like(hidden)
        boundary = MagicMock()
        boundary.prepare.return_value = hidden
        layer = SimpleNamespace(
            _overlap_down=True,
            _defer_full_down_sum=False,
            _decode_moe_comm=None,
            ffn_boundary=boundary,
            mlp=MagicMock(),
        )
        batch = MagicMock()
        run = Qwen4ExpAttentionDecoderLayer._run_ffn_stage
        with (
            patch.object(
                qwen4_exp,
                "get_attn_tp_context",
                return_value=SimpleNamespace(input_scattered=False),
            ),
            patch("sglang.srt.layers.moe.qwen4_ring4.try_overlap_down") as overlap,
        ):
            batch.forward_mode.is_target_verify.return_value = False
            run(layer, hidden, batch)
            overlap.assert_not_called()
            batch.forward_mode.is_target_verify.return_value = True
            overlap.return_value = None
            run(layer, hidden, batch)
            boundary.complete_now.assert_not_called()
            overlap.return_value = reduced
            run(layer, hidden, batch)
            boundary.complete_now.assert_called_once_with(
                reduced, batch, already_reduced=True
            )
            layer._defer_full_down_sum = True
            run(layer, hidden, batch)
            overlap.assert_called_with(hidden, layer.mlp, defer_sum=True)
            boundary.complete_now.assert_called_with(
                reduced, batch, already_reduced=False
            )
            self.assertEqual(boundary.exit.call_count, 2)
            self.assertEqual(layer.mlp.call_count, 2)

    def test_nvfp4_fused_route_cap_matches_python_row_cap(self):
        source = (
            KERNEL_PATH / "csrc" / "moe" / "sm70_nvfp4_moe_decode.cu"
        ).read_text()
        self.assertIn(f"constexpr int kMaxTokens = {sm70.MAX_TOKENS};", source)
        self.assertIn("constexpr int kMaxRoutes = kMaxTokens * kTopK;", source)
        self.assertIn('m.def("decode_legacy"', source)


class TestV100Backport28749CPU(CustomTestCase):
    def test_cache_aligned_final_chunk_boundaries(self):
        self.assertEqual(_cache_aligned_final_chunk(28672, 3000), 3000)
        with envs.SGLANG_CHUNKED_PREFILL_CACHE_ALIGN.override(2048):
            # 28672 + 3000 crosses 30720: run up to the boundary, tail next step.
            self.assertEqual(_cache_aligned_final_chunk(28672, 3000), 2048)
            # A 3.5K prompt from scratch matches what 2K chunks would checkpoint.
            self.assertEqual(_cache_aligned_final_chunk(0, 3500), 2048)
            # Ends exactly on a boundary; short extends are never split.
            self.assertEqual(_cache_aligned_final_chunk(0, 4096), 4096)
            self.assertEqual(_cache_aligned_final_chunk(4096, 4096), 4096)
            self.assertEqual(_cache_aligned_final_chunk(30700, 100), 100)
            self.assertEqual(_cache_aligned_final_chunk(30000, 2048), 2048)

    def _select_prefill_adder(self, rem_chunk_tokens=4096):
        adder = object.__new__(PrefillAdder)
        adder.page_size = 64
        adder.exact_chunk_fill = False
        adder.rem_chunk_tokens = rem_chunk_tokens
        adder.rem_input_tokens = 100000
        adder.can_run_list = []
        adder.dllm_config = None
        adder._replay_len = lambda req, prefix_len: 0
        adder._check_prefill_budget = lambda req, **kwargs: (
            True,
            kwargs["chunk_limit"],
        )
        adder._check_prefill_tile_budget = lambda tokens: None
        return adder

    def _prefill_req(self, prefix_len, extend_len):
        return SimpleNamespace(
            prefix_len=prefix_len,
            full_untruncated_fill_ids=list(range(prefix_len + extend_len)),
            sampling_params=SimpleNamespace(max_new_tokens=8),
        )

    def test_cache_align_admission_cuts_fitting_request_only_when_chunking(self):
        adder = self._select_prefill_adder()
        req = self._prefill_req(28672, 3000)
        with envs.SGLANG_CHUNKED_PREFILL_CACHE_ALIGN.override(2048):
            admission = adder._select_prefill_admission(
                req,
                total_tokens=4000,
                host_hit_length=0,
                swa_host_hit_length=0,
                truncation_align_size=None,
            )
        self.assertTrue(admission.is_chunked)
        self.assertEqual(admission.extend_len, 2048)
        self.assertEqual(admission.max_new_tokens, 0)

        with envs.SGLANG_CHUNKED_PREFILL_CACHE_ALIGN.override(0):
            admission = adder._select_prefill_admission(
                req,
                total_tokens=4000,
                host_hit_length=0,
                swa_host_hit_length=0,
                truncation_align_size=None,
            )
        self.assertFalse(admission.is_chunked)
        self.assertEqual(admission.extend_len, 3000)
        self.assertEqual(admission.max_new_tokens, 8)

        no_chunk_adder = self._select_prefill_adder(rem_chunk_tokens=None)
        with envs.SGLANG_CHUNKED_PREFILL_CACHE_ALIGN.override(2048):
            admission = no_chunk_adder._select_prefill_admission(
                req,
                total_tokens=4000,
                host_hit_length=0,
                swa_host_hit_length=0,
                truncation_align_size=None,
            )
        self.assertFalse(admission.is_chunked)
        self.assertEqual(admission.extend_len, 3000)

    def test_cache_align_continuation_chunk_cuts_on_boundary(self):
        adder = object.__new__(PrefillAdder)
        adder.dllm_config = None
        adder.rem_chunk_tokens = 4096
        adder.kv_shard_granule = 0
        adder.prefill_delayer_single_pass = None
        adder.chunked_req_limit = None
        adder.can_run_list = []
        adder.mamba_chunk_grid = 1
        adder.kv_shard_scratch_spec = None
        adder.memory_budget = SimpleNamespace(
            available_chunk_tokens=lambda limit: limit,
            fit_chunk=lambda **kwargs: kwargs["chunk_limit"],
            can_allocate_prefill=lambda **kwargs: True,
            state_slot_cost=0,
        )
        adder._request_slot_reserve_for_req = (
            lambda req, extend_input_len=None: 0
        )
        budget_calls = []
        adder._update_prefill_budget = lambda *args, **kwargs: budget_calls.append(
            (args, kwargs)
        )

        class ReqLike(SimpleNamespace):
            @property
            def extend_len(self):
                return self.extend_end - self.prefix_len

        def req():
            return ReqLike(
                prefix_len=28672,
                full_untruncated_fill_ids=list(range(28672 + 3000)),
                sampling_params=SimpleNamespace(max_new_tokens=10),
                output_ids=[],
                retracted_stain=False,
                extend_end=None,
            )

        with envs.SGLANG_CHUNKED_PREFILL_CACHE_ALIGN.override(2048):
            r = req()
            self.assertIs(adder.add_chunked_req(r), r)
            self.assertEqual(r.extend_end, 28672 + 2048)
            self.assertEqual(budget_calls[-1][0][1], 2048)
            self.assertEqual(budget_calls[-1][0][2], 0)

        with envs.SGLANG_CHUNKED_PREFILL_CACHE_ALIGN.override(0):
            r = req()
            self.assertIsNone(adder.add_chunked_req(r))
            self.assertEqual(r.extend_end, 28672 + 3000)
            self.assertEqual(budget_calls[-1][0][1], 3000)
            self.assertEqual(budget_calls[-1][0][2], 10)

    def test_mqa_prefill_key_split_count_and_env_gate(self):
        device = torch.device("cpu")
        with patch.object(qsa_mqa, "_num_sms", return_value=80):
            with envs.SGLANG_ENABLE_QSA_MQA_KEY_SPLIT.override(False):
                self.assertEqual(qsa_mqa._qsa_mqa_split_count(16, 6000, device), 1)
                self.assertEqual(
                    qsa_mqa._prefill_key_splits(16, 6000, 64, device), 1
                )
            with envs.SGLANG_ENABLE_QSA_MQA_KEY_SPLIT.override(True):
                self.assertEqual(qsa_mqa._qsa_mqa_split_count(16, 6000, device), 10)
                self.assertEqual(qsa_mqa._qsa_mqa_split_count(1, 512, device), 1)
                self.assertEqual(
                    qsa_mqa._qsa_mqa_split_count(4096, 6000, device), 1
                )
                self.assertEqual(
                    qsa_mqa._prefill_key_splits(16, 6000, 64, device), 16
                )
                with patch.dict(qsa_mqa._qsa_mqa_split_shapes, {}, clear=True):
                    shape = qsa_mqa._qsa_mqa_split_shape(16, 6000, device)
                    self.assertEqual(tuple(shape.shape), (10,))
                    self.assertEqual(shape.dtype, torch.int32)
                    self.assertIs(
                        qsa_mqa._qsa_mqa_split_shape(16, 6000, device), shape
                    )

    def test_qsa_prefill_split_group_thresholds_and_env(self):
        fake_group = SimpleNamespace(world_size=2, rank_in_group=0)
        single = SimpleNamespace(world_size=1, rank_in_group=0)
        with patch(
            "sglang.srt.distributed.parallel_state.get_attn_tp_group",
            return_value=fake_group,
        ):
            with envs.SGLANG_ENABLE_QSA_PREFILL_TP_SPLIT.override(True):
                self.assertIsNone(qsa_indexer_mod._qsa_prefill_split_group(1023, 8192))
                self.assertIsNone(qsa_indexer_mod._qsa_prefill_split_group(1024, 8191))
                self.assertIs(
                    qsa_indexer_mod._qsa_prefill_split_group(1024, 8192), fake_group
                )
            with envs.SGLANG_ENABLE_QSA_PREFILL_TP_SPLIT.override(False):
                self.assertIsNone(
                    qsa_indexer_mod._qsa_prefill_split_group(2048, 16384)
                )
        with patch(
            "sglang.srt.distributed.parallel_state.get_attn_tp_group",
            return_value=single,
        ):
            with envs.SGLANG_ENABLE_QSA_PREFILL_TP_SPLIT.override(True):
                self.assertIsNone(
                    qsa_indexer_mod._qsa_prefill_split_group(2048, 16384)
                )

    def test_qsa_select_prefill_tokens_tp_split_scores_local_rows(self):
        class FakeQ:
            def __init__(self, rows, heads=4, head_dim=8):
                self.shape = (rows, heads, head_dim)
                self.device = torch.device("cpu")
                self.is_cuda = True

            def __getitem__(self, index):
                start, stop, _ = index.indices(self.shape[0])
                return FakeQ(stop - start, self.shape[1], self.shape[2])

        class FakeGroup:
            world_size = 2
            rank_in_group = 0

            def __init__(self):
                self.gather_shape = None

            def all_gather(self, local, dim=0):
                self.gather_shape = tuple(local.shape)
                return torch.cat([local, local + 1000], dim=dim)

        layer = QSAIndexer.__new__(QSAIndexer)
        layer.__dict__.update(block_topk=4, token_topk=8, compress_ratio=4)
        rows, keys = 1024, 8192
        q = FakeQ(rows)
        compressed_keys = torch.empty(keys, 1, 8)
        row_starts = torch.zeros(rows, dtype=torch.int32)
        row_ends = torch.zeros(rows, dtype=torch.int32)
        positions = torch.zeros(rows, dtype=torch.long)
        seqlens = torch.zeros(rows, dtype=torch.int32)
        group = FakeGroup()
        calls = []

        def fake_prefill(q_chunk, k, starts, ends):
            calls.append(tuple(q_chunk.shape))
            return torch.zeros((q_chunk.shape[0], k.shape[0]))

        def fake_topk(logits, starts, ends, topk):
            return (
                torch.arange(topk, dtype=torch.int32)
                .unsqueeze(0)
                .expand(logits.shape[0], topk)
                .clone()
            )

        def fake_expand(block_indices, positions, seqlens, *, compress_ratio, token_topk):
            out = torch.zeros(
                (block_indices.shape[0], token_topk + compress_ratio - 1),
                dtype=torch.int32,
            )
            out[:, : block_indices.shape[1]] = block_indices
            return out

        with (
            patch.object(
                qsa_indexer_mod, "_qsa_prefill_split_group", return_value=group
            ),
            patch.object(qsa_indexer_mod, "qsa_mqa_prefill", side_effect=fake_prefill),
            patch.object(qsa_indexer_mod, "qsa_fast_topk", side_effect=fake_topk),
            patch.object(
                qsa_indexer_mod, "expand_qsa_block_indices", side_effect=fake_expand
            ),
        ):
            output = layer.select_prefill_tokens(
                q, compressed_keys, row_starts, row_ends, positions, seqlens
            )
        self.assertEqual(calls, [(512, 4, 8)])
        self.assertEqual(group.gather_shape, (512, 4))
        self.assertEqual(output.shape, (rows, 11))
        self.assertEqual(output[0, :4].tolist(), [0, 1, 2, 3])
        self.assertEqual(output[512, :4].tolist(), [1000, 1001, 1002, 1003])
        self.assertEqual(output[1023, :4].tolist(), [1000, 1001, 1002, 1003])

        # CP passes allow_tp_split=False: no cross-rank exchange happens.
        group_calls = []
        with (
            patch.object(
                qsa_indexer_mod,
                "_qsa_prefill_split_group",
                side_effect=lambda *args: group_calls.append(args) or group,
            ),
            patch.object(qsa_indexer_mod, "qsa_mqa_prefill", side_effect=fake_prefill),
            patch.object(qsa_indexer_mod, "qsa_fast_topk", side_effect=fake_topk),
            patch.object(
                qsa_indexer_mod, "expand_qsa_block_indices", side_effect=fake_expand
            ),
        ):
            layer.select_prefill_tokens(
                q,
                compressed_keys,
                row_starts,
                row_ends,
                positions,
                seqlens,
                allow_tp_split=False,
            )
        self.assertEqual(group_calls, [])

    def test_qsa_metadata_caches_prefill_sequence_lengths_once(self):
        metadata = QSAIndexerMetadata(
            sequence_lengths=torch.tensor([4, 8], dtype=torch.int32),
            token_to_batch_idx=torch.tensor([0, 1], dtype=torch.int32),
            token_slot_table=torch.zeros((2, 4), dtype=torch.int32),
            out_cache_loc=torch.zeros(2, dtype=torch.int64),
            token_to_kv_pool=SimpleNamespace(
                get_qsa_compressed_k_buffer=lambda layer_id: torch.empty(0)
            ),
            compress_ratio=4,
            block_topk=512,
        )
        with patch(
            "sglang.srt.layers.attention.qsa.metadata.gather_qsa_compressed_keys",
            return_value=torch.zeros((3, 1, 4)),
        ):
            metadata.get_prefill_mqa_inputs(
                0, torch.tensor([1, 5], dtype=torch.int32)
            )
        self.assertEqual(metadata.host_values["sequence_lengths"], [4, 8])

        calls = []
        self.assertEqual(
            metadata.host_value("other", lambda: calls.append(1) or 7), 7
        )
        self.assertEqual(
            metadata.host_value("other", lambda: calls.append(2) or 9), 7
        )
        self.assertEqual(calls, [1])


class _FakeCudaTensor:
    def __init__(self, shape, dtype, *, offset=0, contiguous=True):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.ndim = len(shape)
        self.is_cuda = True
        self._contiguous = contiguous
        self._ptr = (1 << 20) | offset

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self._ptr


class TestV100Backport97388CPU(CustomTestCase):
    def _prefill_tensors(
        self,
        *,
        m=16,
        k=2560,
        experts=512,
        inter_size=160,
        hidden_dtype=torch.float16,
        hidden_offset=0,
        hidden_contiguous=True,
        scales_dtype=torch.float8_e4m3fn,
        globals_dtype=torch.float32,
        topk_weights_dtype=torch.float32,
        globals_present=True,
    ):
        keys = k // 16
        hidden = _FakeCudaTensor(
            (m, k),
            hidden_dtype,
            offset=hidden_offset,
            contiguous=hidden_contiguous,
        )
        w13 = _FakeCudaTensor(
            (experts, keys, 2 * 2 * inter_size), torch.int32
        )
        w2 = _FakeCudaTensor(
            (experts, inter_size // 16, 2 * k), torch.int32
        )
        w13_scales = _FakeCudaTensor(
            (experts, keys, 2 * inter_size), scales_dtype
        )
        w2_scales = _FakeCudaTensor(
            (experts, inter_size // 16, k), scales_dtype
        )
        globals_ = (
            _FakeCudaTensor((experts,), globals_dtype)
            if globals_present
            else None
        )
        topk_ids = _FakeCudaTensor((m, 10), torch.int32)
        topk_weights = _FakeCudaTensor((m, 10), topk_weights_dtype)
        return (
            hidden,
            w13,
            w2,
            w13_scales,
            w2_scales,
            globals_,
            globals_,
            topk_ids,
            topk_weights,
        )

    def test_sm70_nvfp4_prefill_support_gate(self):
        with (
            patch.object(sm70_pf, "sm70_nvfp4_moe_prefill_available", return_value=True),
            envs.SGLANG_SM70_NVFP4_HMMA_PREFILL.override(True),
        ):
            self.assertTrue(
                sm70_pf.sm70_nvfp4_moe_prefill_supported(
                    *self._prefill_tensors(m=16, k=2560, experts=512, inter_size=160)
                )
            )
            self.assertTrue(
                sm70_pf.sm70_nvfp4_moe_prefill_supported(
                    *self._prefill_tensors(m=32, k=2560, experts=128, inter_size=640)
                )
            )
            rejected = {
                "too few rows": self._prefill_tensors(m=15),
                "bf16": self._prefill_tensors(hidden_dtype=torch.bfloat16),
                "strided input": self._prefill_tensors(hidden_contiguous=False),
                "unaligned input": self._prefill_tensors(hidden_offset=2),
                "unaligned scales": self._prefill_tensors(
                    scales_dtype=torch.float8_e4m3fn
                ),
                "wrong scales dtype": self._prefill_tensors(
                    scales_dtype=torch.float16
                ),
                "wrong global dtype": self._prefill_tensors(
                    globals_dtype=torch.float16
                ),
                "missing global": self._prefill_tensors(globals_present=False),
                "wrong weights dtype": self._prefill_tensors(
                    topk_weights_dtype=torch.float16
                ),
                "k not multiple of 64": self._prefill_tensors(
                    k=2080, inter_size=160
                ),
            }
            scales = list(rejected["unaligned scales"])
            scales[3] = _FakeCudaTensor(
                scales[3].shape, torch.float8_e4m3fn, offset=4
            )
            rejected["unaligned scales"] = tuple(scales)
            for label, tensors in rejected.items():
                with self.subTest(label):
                    self.assertFalse(
                        sm70_pf.sm70_nvfp4_moe_prefill_supported(*tensors), label
                    )
            with envs.SGLANG_SM70_NVFP4_HMMA_PREFILL.override(False):
                self.assertFalse(
                    sm70_pf.sm70_nvfp4_moe_prefill_supported(
                        *self._prefill_tensors()
                    )
                )
        with patch.object(
            sm70_pf, "sm70_nvfp4_moe_prefill_available", return_value=False
        ):
            self.assertFalse(
                sm70_pf.sm70_nvfp4_moe_prefill_supported(*self._prefill_tensors())
            )

    def test_sm70_nvfp4_prefill_dispatch_atomic_and_block_m(self):
        ext = SimpleNamespace()
        calls = {}

        def gate_up_fwd(A, Bq, Bs, gs, sids, eids, npad, out, topk, block_m):
            calls["gate_up"] = (tuple(A.shape), topk, block_m, tuple(out.shape))

        def down_fwd(A, Bq, Bs, gs, sids, eids, npad, tw, out, topk, block_m, atomic):
            calls["down"] = (
                tuple(A.shape),
                topk,
                block_m,
                atomic,
                tuple(out.shape),
                out.dtype,
            )

        def cast_f32_to_f16(src, dst):
            calls["cast"] = (tuple(src.shape), tuple(dst.shape))

        ext.gate_up_fwd = gate_up_fwd
        ext.down_fwd = down_fwd
        ext.cast_f32_to_f16 = cast_f32_to_f16

        def fake_align(topk_ids, block_m, num_experts):
            calls["align"] = (tuple(topk_ids.shape), block_m, num_experts)
            return (
                torch.zeros(4, dtype=torch.int32),
                torch.zeros(1, dtype=torch.int32),
                torch.ones(1, dtype=torch.int32),
            )

        hidden = torch.empty(16, 64, dtype=torch.float16)
        topk_ids = torch.zeros(16, 10, dtype=torch.int32)
        topk_weights = torch.zeros(16, 10, dtype=torch.float32)
        globals_ = torch.ones(512, dtype=torch.float32)
        with (
            patch.object(sm70_pf, "_load_extension", return_value=ext),
            patch(
                "sglang.kernels.ops.activation.silu_and_mul",
                side_effect=lambda inp, out: out,
            ),
            patch(
                "sglang.srt.layers.moe.fused_moe_triton.moe_align_block_size",
                side_effect=fake_align,
            ),
            patch(
                "sglang.kernels.ops.moe.fused_moe_triton_kernels.moe_sum_reduce_triton"
            ) as sum_reduce,
        ):
            out = sm70_pf.sm70_nvfp4_moe_prefill(
                hidden,
                SimpleNamespace(shape=(512, 4, 128)),
                SimpleNamespace(shape=(512, 2, 128)),
                SimpleNamespace(shape=(512, 4, 128)),
                SimpleNamespace(shape=(512, 2, 128)),
                globals_,
                globals_,
                topk_ids,
                topk_weights,
                is_ep=False,
            )
            self.assertEqual(out.shape, (16, 64))
            self.assertEqual(calls["align"], ((16, 10), 32, 512))
            self.assertEqual(calls["gate_up"], ((16, 64), 10, 32, (160, 64)))
            self.assertFalse(calls["down"][3])
            self.assertEqual(calls["down"][4], (160, 64))
            self.assertEqual(calls["down"][5], torch.float16)
            sum_reduce.assert_called_once()

            calls.clear()
            out = sm70_pf.sm70_nvfp4_moe_prefill(
                hidden,
                SimpleNamespace(shape=(128, 4, 128)),
                SimpleNamespace(shape=(128, 2, 128)),
                SimpleNamespace(shape=(128, 4, 128)),
                SimpleNamespace(shape=(128, 2, 128)),
                globals_,
                globals_,
                topk_ids,
                topk_weights,
                is_ep=True,
            )
            self.assertTrue(calls["down"][3])
            self.assertEqual(calls["down"][4], (16, 64))
            self.assertEqual(calls["down"][5], torch.float32)
            self.assertIn("cast", calls)
            self.assertEqual(calls["align"], ((16, 10), 32, 128))
            self.assertEqual(out.shape, (16, 64))

            calls.clear()
            out = sm70_pf.sm70_nvfp4_moe_prefill(
                hidden,
                SimpleNamespace(shape=(4, 4, 128)),
                SimpleNamespace(shape=(4, 2, 128)),
                SimpleNamespace(shape=(4, 4, 128)),
                SimpleNamespace(shape=(4, 2, 128)),
                globals_[:4],
                globals_[:4],
                topk_ids,
                topk_weights,
                is_ep=False,
            )
            self.assertEqual(calls["align"], ((16, 10), 64, 4))
            self.assertEqual(out.shape, (16, 64))

    def test_sm70_nvfp4_decode_ep4_dispatch(self):
        class FakeExt:
            def __init__(self):
                self.calls = []

            def decode_ep4(self, *args):
                self.calls.append(args)
                return args[-1]

        ext = FakeExt()
        rows = 4
        hidden = torch.empty(rows, 2560, dtype=torch.float16)
        w13 = SimpleNamespace(shape=sm70.EP4_W13_SHAPE)
        w2 = SimpleNamespace(shape=sm70.EP4_W2_SHAPE)
        topk_ids = torch.zeros(rows, 10, dtype=torch.int32)
        topk_weights = torch.zeros(rows, 10, dtype=torch.float32)
        with patch.object(sm70, "_load_ops", return_value=ext):
            out = sm70.sm70_nvfp4_moe_decode(
                hidden,
                w13,
                w2,
                torch.empty(1),
                torch.empty(1),
                torch.empty(128),
                torch.empty(128),
                topk_ids,
                topk_weights,
            )
        self.assertEqual(len(ext.calls), 1)
        args = ext.calls[0]
        routes = rows * sm70.TOP_K
        self.assertEqual(args[9].shape, (routes, 2 * sm70.EP4_INTERMEDIATE_SIZE))
        self.assertEqual(args[9].dtype, torch.float32)
        max_pairs = (routes + min(routes, sm70.EP4_NUM_LOCAL_EXPERTS)) // 2
        self.assertEqual(args[10].shape, (max_pairs * 4 + routes + 4,))
        self.assertEqual(args[10].dtype, torch.int32)
        self.assertIs(args[-1], out)
        self.assertEqual(out.shape, hidden.shape)

    def _marlin_quant(self, w13_shape, w2_shape, experts, local_experts):
        return SimpleNamespace(
            w13_qweight=SimpleNamespace(dtype=torch.int32, shape=w13_shape),
            w2_qweight=SimpleNamespace(dtype=torch.int32, shape=w2_shape),
            w13_scales=SimpleNamespace(dtype=torch.float8_e4m3fn),
            w2_scales=SimpleNamespace(dtype=torch.float8_e4m3fn),
            weight_bits=4,
            w13_qzeros=None,
            w2_qzeros=None,
            w13_g_idx=None,
            w2_g_idx=None,
            w13_bias=None,
            w2_bias=None,
            expert_map=None,
            w13_global_scale=torch.ones(local_experts, dtype=torch.float32),
            w2_global_scale=torch.ones(local_experts, dtype=torch.float32),
        )

    def _runner_cfg(self, experts, local_experts):
        return MoeRunnerConfig(
            num_experts=experts,
            num_local_experts=local_experts,
            is_gated=True,
            activation="silu",
            gemm1_alpha=None,
            gemm1_clamp_limit=None,
            swiglu_limit=None,
            no_combine=False,
            routed_scaling_factor=1.0,
        )

    def test_marlin_sm70_nvfp4_decode_and_prefill_gates(self):
        hidden = torch.empty(2, 2560, dtype=torch.float16)
        ids = torch.zeros(2, 10, dtype=torch.int32)
        weights = torch.zeros(2, 10, dtype=torch.float32)
        with (
            patch.object(
                sm70, "sm70_nvfp4_moe_decode_available", return_value=True
            ),
            patch.object(sm70, "sm70_nvfp4_moe_ops_loaded", return_value=True),
        ):
            tp4_quant = self._marlin_quant(
                sm70.W13_SHAPE, sm70.W2_SHAPE, 512, 512
            )
            ep4_quant = self._marlin_quant(
                sm70.EP4_W13_SHAPE,
                sm70.EP4_W2_SHAPE,
                sm70.NUM_EXPERTS,
                sm70.EP4_NUM_LOCAL_EXPERTS,
            )
            self.assertTrue(
                marlin_mod._use_sm70_nvfp4_decode(
                    hidden, ids, weights, tp4_quant, self._runner_cfg(512, 512)
                )
            )
            self.assertTrue(
                marlin_mod._use_sm70_nvfp4_decode(
                    hidden, ids, weights, ep4_quant, self._runner_cfg(512, 128)
                )
            )
            exported = torch.arange(512, dtype=torch.int32)
            ep4_quant.expert_map = exported
            self.assertTrue(
                marlin_mod._use_sm70_nvfp4_decode(
                    hidden, ids, weights, ep4_quant, self._runner_cfg(512, 128)
                )
            )
            self.assertFalse(
                marlin_mod._use_sm70_nvfp4_decode(
                    hidden, ids, weights, ep4_quant, self._runner_cfg(512, 512)
                )
            )
            wrong_globals = self._marlin_quant(
                sm70.EP4_W13_SHAPE,
                sm70.EP4_W2_SHAPE,
                512,
                512,
            )
            self.assertFalse(
                marlin_mod._use_sm70_nvfp4_decode(
                    hidden,
                    ids,
                    weights,
                    wrong_globals,
                    self._runner_cfg(512, 128),
                )
            )

        prefill_hidden = torch.empty(65, 2560, dtype=torch.float16)
        tp4_quant = self._marlin_quant(sm70.W13_SHAPE, sm70.W2_SHAPE, 512, 512)
        cfg = self._runner_cfg(512, 512)
        self.assertTrue(
            marlin_mod._use_sm70_nvfp4_prefill(prefill_hidden, tp4_quant, cfg)
        )
        self.assertFalse(
            marlin_mod._use_sm70_nvfp4_prefill(
                torch.empty(64, 2560, dtype=torch.float16), tp4_quant, cfg
            )
        )
        bad_cfg = MoeRunnerConfig(
            num_experts=512,
            num_local_experts=512,
            is_gated=True,
            activation="silu",
            swiglu_limit=1.0,
        )
        self.assertFalse(
            marlin_mod._use_sm70_nvfp4_prefill(prefill_hidden, tp4_quant, bad_cfg)
        )

    def test_marlin_dispatches_prefill_with_mapped_ep4_ids(self):
        prefill_hidden = torch.empty(65, 2560, dtype=torch.float16)
        quant = self._marlin_quant(
            sm70.EP4_W13_SHAPE,
            sm70.EP4_W2_SHAPE,
            sm70.NUM_EXPERTS,
            sm70.EP4_NUM_LOCAL_EXPERTS,
        )
        quant.expert_map = torch.arange(512, dtype=torch.int32) % 128
        cfg = self._runner_cfg(512, 128)
        topk_ids = torch.arange(10, dtype=torch.int32).repeat(65, 1)
        topk_weights = torch.ones(65, 10, dtype=torch.float32)
        dispatch = SimpleNamespace(
            hidden_states=prefill_hidden,
            topk_output=SimpleNamespace(
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                router_logits=None,
            ),
        )
        prefill_calls = {}

        def fake_prefill(hidden, *args, is_ep=False):
            prefill_calls["args"] = args
            prefill_calls["is_ep"] = is_ep
            return torch.zeros(65, 2560, dtype=torch.float16)

        with (
            patch.object(
                sm70_pf,
                "sm70_nvfp4_moe_prefill_supported",
                return_value=True,
            ),
            patch.object(
                sm70_pf,
                "sm70_nvfp4_moe_prefill",
                side_effect=fake_prefill,
            ),
        ):
            result = marlin_mod.fused_experts_none_to_marlin(
                dispatch, quant, cfg
            )
        self.assertEqual(result.hidden_states.shape, (65, 2560))
        self.assertTrue(prefill_calls["is_ep"])
        mapped_ids = prefill_calls["args"][6]
        self.assertTrue(
            torch.equal(mapped_ids, quant.expert_map[topk_ids])
        )

    def test_qsa_sm70_splits_twelve_query_heads_into_kernel_slices(self):
        q_rows = 2
        q = torch.arange(q_rows * 12 * 256, dtype=torch.float32).reshape(
            q_rows, 12, 256
        )
        out = qsa_sm70._run_qsa_q_heads(q, lambda x: x.clone())
        self.assertEqual(out.shape, q.shape)
        self.assertTrue(torch.equal(out, q))

        calls = []

        def fake_decode(q_in, *args):
            calls.append(tuple(q_in.shape))
            return q_in.clone()

        from sglang.kernels.ops.attention.tilelang_fa_v100 import _decode_cuda

        k = torch.empty(16, 1, 256)
        v = torch.empty(16, 1, 256)
        req_to_token = torch.zeros(1, 16, dtype=torch.int32)
        req_idx = torch.zeros(1, dtype=torch.int32)
        topk = torch.zeros(q_rows, 4, dtype=torch.int32)
        seq_lens = torch.tensor([8], dtype=torch.int32)
        with patch.object(
            _decode_cuda, "sm70_cuda_qsa_decode", side_effect=fake_decode
        ):
            decoded = qsa_sm70.cache_decode(
                q, k, v, req_to_token, req_idx, topk, seq_lens, 0.1
            )
        self.assertEqual(calls, [(q_rows, 6, 256), (q_rows, 6, 256)])
        self.assertTrue(torch.equal(decoded, q))

        calls.clear()
        with patch.object(
            _decode_cuda, "sm70_cuda_qsa_prefill", side_effect=fake_decode
        ):
            forward_batch = SimpleNamespace(
                req_pool_indices=req_idx,
                seq_lens=torch.tensor([8], dtype=torch.int32),
            )
            prefilled = qsa_sm70.cache_prefill(
                q, k, v, req_to_token, forward_batch, topk, 0.1
            )
        self.assertEqual(calls, [(q_rows, 6, 256), (q_rows, 6, 256)])
        self.assertTrue(torch.equal(prefilled, q))

        fake_q = SimpleNamespace(
            is_cuda=True,
            device=torch.device("cpu"),
            dtype=torch.float16,
            ndim=3,
            shape=(4, 12, 256),
            shape_ok=True,
        )
        # SimpleNamespace supports .shape indexing via tuple.
        fake_q.shape = (4, 12, 256)
        fake_k = SimpleNamespace(
            dtype=torch.float8_e5m2, ndim=3, shape=(16, 1, 256)
        )
        fake_v = SimpleNamespace(
            dtype=torch.float8_e5m2, ndim=3, shape=(16, 1, 256)
        )
        with patch.object(qsa_sm70, "is_sm70", lambda device: True):
            self.assertTrue(
                qsa_sm70._exact_cache_shape(
                    fake_q, fake_k, fake_v, torch.zeros(4, 4, dtype=torch.int32)
                )
            )
            fake_q.shape = (4, 8, 256)
            self.assertFalse(
                qsa_sm70._exact_cache_shape(
                    fake_q, fake_k, fake_v, torch.zeros(4, 4, dtype=torch.int32)
                )
            )

    def test_modelopt_ep_input_scales_slice_to_local_experts(self):
        layer = SimpleNamespace(
            moe_ep_size=4,
            moe_ep_rank=1,
            num_local_experts=4,
            num_experts=16,
        )
        w13 = torch.arange(16, dtype=torch.float32) + 0.5
        w2 = torch.arange(16, dtype=torch.float32) + 100.0
        w13_local, w2_local = _slice_ep_input_scales(layer, w13, w2)
        self.assertTrue(torch.equal(w13_local, w13[4:8]))
        self.assertTrue(torch.equal(w2_local, w2[4:8]))
        local13 = torch.arange(4, dtype=torch.float32)
        local2 = torch.ones(4, dtype=torch.float32)
        same = _slice_ep_input_scales(layer, local13, local2)
        self.assertIs(same[0], local13)
        self.assertIs(same[1], local2)
        layer.moe_ep_size = 1
        same = _slice_ep_input_scales(layer, w13, w2)
        self.assertIs(same[0], w13)
        self.assertIs(same[1], w2)

    def test_sm70_tilelang_warmup_skips_dp_attention(self):
        mr = SimpleNamespace(
            is_draft_worker=False,
            is_generation=True,
            server_args=SimpleNamespace(enable_dp_attention=True),
            spec_algorithm=SimpleNamespace(is_speculative=lambda: False),
            attn_backend=object(),
        )
        runner = SimpleNamespace(model_runner=mr)
        with (
            patch.object(sm70_tilelang_warmup, "_uses_tilelang_v100", return_value=True),
            patch.object(sm70_tilelang_warmup, "log_info_on_rank0") as log_info,
        ):
            sm70_tilelang_warmup.maybe_warmup_sm70_tilelang_prefill(runner)
        log_info.assert_not_called()


if __name__ == "__main__":
    unittest.main()
