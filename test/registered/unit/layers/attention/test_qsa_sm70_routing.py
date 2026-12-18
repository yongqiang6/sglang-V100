"""Routing of QSA (Qwen3.8 Flash Next) on V100 (SM70). The SM70 routes read
different inputs than the upstream ones, so each guards the case it must not take."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa import qsa_indexer, sm70
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.mem_cache import qsa_kv_pool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_CPU = torch.device("cpu")


def _batch(seq_lens, extend_lens, mode=ForwardMode.EXTEND, original_mode=None):
    return SimpleNamespace(
        forward_mode=mode,
        _original_forward_mode=original_mode,
        seq_lens_cpu=torch.tensor(seq_lens),
        extend_seq_lens_cpu=torch.tensor(extend_lens),
    )


class TestQSASM70Routing(CustomTestCase):
    def test_sm70_direct_cache_accepts_fp16_and_dense_decode_stays_e5m2(self):
        """QSA reads E5M2 and FP16 caches directly; dense full-context decode
        stays on the native E5M2 path and FP16 falls to the direct-cache route."""
        from sglang.kernels.ops.attention.tilelang_fa_v100 import _decode_cuda

        class FakeTensor:
            def __init__(self, *shape, dtype=torch.float16):
                self.shape = torch.Size(shape)
                self.ndim = len(shape)
                self.dtype = dtype
                self.is_cuda = True
                self.device = torch.device("cuda", 0)

        q = FakeTensor(1, 6, 256)
        topk = FakeTensor(1, 2048, dtype=torch.int32)
        e5m2 = (FakeTensor(4, 1, 256, dtype=torch.float8_e5m2),) * 2
        fp16 = (FakeTensor(4, 1, 256),) * 2
        decode_like = dict(num_rows=1, decode_like=True)
        with patch.object(sm70, "is_sm70", lambda device: True):
            for kv in (e5m2, fp16):
                with self.subTest(dtype=kv[0].dtype):
                    self.assertTrue(
                        sm70.can_use_cache_decode(q, kv[0], kv[1], topk, **decode_like)
                    )
            self.assertTrue(
                sm70.can_use_dense_decode(
                    q,
                    *e5m2,
                    is_decode=True,
                    max_context_len=4096,
                    page_size=16,
                )
            )
            self.assertFalse(
                sm70.can_use_dense_decode(
                    q,
                    *fp16,
                    is_decode=True,
                    max_context_len=4096,
                    page_size=16,
                )
            )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, req_pool_indices=torch.tensor([0])
        )
        with patch.object(sm70, "is_sm70", lambda device: True):
            self.assertTrue(
                sm70.can_use_cache_prefill(q, fp16[0], fp16[1], batch, topk)
            )

        e5 = torch.empty(4, 1, 256, dtype=torch.float8_e5m2)
        fp = torch.empty(4, 1, 256, dtype=torch.float16)
        self.assertEqual(_decode_cuda._qsa_cache_view(e5).dtype, torch.uint8)
        self.assertEqual(_decode_cuda._qsa_cache_view(fp).dtype, torch.float16)
        self.assertEqual(_decode_cuda._e5m2_cache_view(e5).dtype, torch.uint8)
        with self.assertRaisesRegex(ValueError, "E5M2 or FP16"):
            _decode_cuda._qsa_cache_view(torch.empty(4, 1, 256))
        with self.assertRaisesRegex(ValueError, "requires E5M2"):
            _decode_cuda._e5m2_cache_view(fp)

    def test_dense_prefill_only_without_a_cached_prefix(self):
        """Dense prefill attends over the current chunk's K/V only; with a cached
        prefix, past the length limit or outside plain prefill it must not run,
        or the indexer would skip the selection the sparse path needs."""
        with patch.object(sm70, "is_sm70", lambda device: True):
            self.assertTrue(sm70.use_dense_prefill(_batch([5, 8], [5, 8]), _CPU, 256))
            excluded = {
                "cached prefix": (_batch([9, 8], [5, 8]), 256),
                "over the limit": (_batch([8193], [8193]), 256),
                "mixed batch": (_batch([5], [5], ForwardMode.MIXED), 256),
                "draft extend": (
                    _batch([5], [5], original_mode=ForwardMode.DRAFT_EXTEND_V2),
                    256,
                ),
                "head dim 128": (_batch([5], [5]), 128),
            }
            for name, (batch, head_dim) in excluded.items():
                with self.subTest(name):
                    self.assertFalse(sm70.use_dense_prefill(batch, _CPU, head_dim))
            with envs.SGLANG_SM70_QSA_DENSE_PREFILL_MAX_TOKENS.override(0):
                self.assertFalse(sm70.use_dense_prefill(_batch([5], [5]), _CPU, 256))
        self.assertFalse(sm70.use_dense_prefill(_batch([5], [5]), _CPU, 256))

    def test_sm70_indexer_cache_is_fp16(self):
        """Volta's MMA reads FP16 only: the indexer cache must not be BF16 or FP8."""
        with patch.object(qsa_kv_pool, "_sm70", lambda: True):
            self.assertEqual(
                qsa_kv_pool.resolve_qsa_indexer_dtype("auto"), torch.float16
            )
            for name in ("bfloat16", "fp8_e4m3"):
                with self.subTest(name), self.assertRaises(ValueError):
                    qsa_kv_pool.resolve_qsa_indexer_dtype(name)
        self.assertEqual(qsa_kv_pool.resolve_qsa_indexer_dtype("auto"), torch.bfloat16)

    def test_decode_query_padding_matches_the_scorer(self):
        """The SM70 CUDA scorer reads exactly 4 query heads, the Volta TileLang
        MMA needs multiples of 16 and other GPUs multiples of 8."""
        exact = SimpleNamespace(index_n_heads=4, index_head_dim=128)
        other = SimpleNamespace(index_n_heads=4, index_head_dim=64)
        with patch.object(qsa_indexer, "is_sm70", lambda device: True):
            self.assertEqual(QSAIndexer._decode_query_heads(exact, _CPU), 4)
            self.assertEqual(QSAIndexer._decode_query_heads(other, _CPU), 16)
        self.assertEqual(QSAIndexer._decode_query_heads(exact, _CPU), 8)

    def test_grouped_indexer_verify_dispatches_only_supported_groups(self):
        """The grouped HMMA indexer kernel reads G consecutive verify rows as one
        tile, so it runs only for G in {4, 8} with whole rows and not when the
        legacy row-wise path is selected."""
        from sglang.kernels.ops.attention.tilelang_fa_v100 import _decode_cuda

        calls = []

        class FakeExt:
            def sm70_qsa_indexer_decode(self, *args):
                calls.append(("row", args))

            def sm70_qsa_indexer_decode_grouped(self, *args):
                calls.append(("group", args))

        def run(rows, group, *, legacy=False):
            calls.clear()
            q = torch.zeros(rows, 4, 128, dtype=torch.float16)
            k = torch.zeros(4, 4, 1, 128, dtype=torch.float16)
            page_table = torch.zeros(rows, 4, dtype=torch.int32)
            lengths = torch.ones(rows, dtype=torch.int32)
            with (
                patch.object(
                    _decode_cuda, "_load_sm70_cuda_decode_ops", lambda: FakeExt()
                ),
                envs.SGLANG_SM70_IDX_WMMA_LEGACY.override(legacy),
            ):
                out = _decode_cuda.sm70_cuda_qsa_indexer_decode(
                    q,
                    k,
                    page_table,
                    lengths,
                    64,
                    128**0.5,
                    fill_unscored=True,
                    verify_group_size=group,
                )
            return out, calls[-1]

        out, (kind, args) = run(8, 4)
        self.assertEqual(kind, "group")
        self.assertEqual(args[6], 4)
        self.assertEqual(tuple(out.shape), (8, 64))
        self.assertTrue(torch.isneginf(out).all())

        out, (kind, args) = run(8, 8)
        self.assertEqual(kind, "group")
        self.assertEqual(args[6], 8)

        for rows, group, legacy in (
            (8, 4, True),
            (6, 4, False),
            (8, 2, False),
            (8, 1, False),
        ):
            with self.subTest(rows=rows, group=group, legacy=legacy):
                _, (kind, _) = run(rows, group, legacy=legacy)
                self.assertEqual(kind, "row")

    def test_indexer_verify_grouping_requires_whole_target_verify_rows(self):
        """Target verify packs one request's draft tokens as consecutive rows;
        only those whole groups of 4 or 8 may use the grouped HMMA kernel."""
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

        def run(mode, rows, draft_token_num):
            captured = []
            q = torch.zeros(rows, 4, 128, dtype=torch.float16)
            token_k = torch.zeros(rows, 1, 128, dtype=torch.float16)
            cache = torch.zeros(4, 4, 1, 128, dtype=torch.float16)
            page_table = torch.zeros(rows, 4, dtype=torch.int32)
            lengths = torch.ones(rows, dtype=torch.int32)
            metadata = SimpleNamespace(
                decode_logical_positions=torch.arange(rows, dtype=torch.int32),
                pending_ring_slots=torch.zeros(rows, dtype=torch.int32),
                compress_member_rows=None,
                token_to_kv_pool=None,
                defer_block_expansion=False,
                get_token_to_batch_idx=lambda: torch.arange(rows, dtype=torch.int32),
                get_decode_mqa_inputs=lambda layer_id: (
                    cache,
                    page_table,
                    lengths,
                    64,
                ),
                get_seqlens_int32=lambda: lengths,
            )
            forward_batch = SimpleNamespace(
                forward_mode=mode,
                spec_info=(
                    None
                    if draft_token_num is None
                    else SimpleNamespace(draft_token_num=draft_token_num)
                ),
            )
            indexer = SimpleNamespace(
                layer_id=0,
                _decode_query_heads=lambda device: 4,
                project_qk=lambda *args, **kwargs: (q, token_k, False),
                update_key_state_and_compress=lambda *args, **kwargs: None,
                select_decode_tokens=lambda *args, **kwargs: captured.append(
                    kwargs["verify_group_size"]
                )
                or torch.empty(0),
            )
            QSAIndexer._forward_impl(
                indexer,
                torch.zeros(rows, 4),
                torch.arange(rows),
                forward_batch,
                metadata,
            )
            return captured[-1]

        self.assertEqual(run(ForwardMode.TARGET_VERIFY, 8, 4), 4)
        self.assertEqual(run(ForwardMode.TARGET_VERIFY, 8, 8), 8)
        self.assertEqual(run(ForwardMode.TARGET_VERIFY, 6, 4), 1)
        self.assertEqual(run(ForwardMode.TARGET_VERIFY, 8, 3), 1)
        self.assertEqual(run(ForwardMode.DRAFT_EXTEND_V2, 8, 4), 1)
        self.assertEqual(run(ForwardMode.DECODE, 8, None), 1)
        self.assertEqual(run(ForwardMode.DECODE, 8, 4), 1)


if __name__ == "__main__":
    unittest.main()
