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
from sglang.srt.layers.attention.qsa import mqa as qsa_mqa
from sglang.srt.layers.attention.qsa import qsa_indexer as qsa_indexer_mod
from sglang.srt.layers.attention.qsa.metadata import QSAIndexerMetadata
from sglang.srt.managers.schedule_policy import (
    PrefillAdder,
    _cache_aligned_final_chunk,
)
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


if __name__ == "__main__":
    unittest.main()
