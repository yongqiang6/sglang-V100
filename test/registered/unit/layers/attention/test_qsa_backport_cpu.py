"""CPU regression cases for QSA fixes backported from upstream master."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QSAMTPSharedSparseIndices,
    QwenSparseAttnBackend,
    _extend_token_to_batch_idx,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQSABackportCPU(CustomTestCase):
    def test_mtp_draft_decode_rows_keep_valid_entries_first(self):
        state = QSAMTPSharedSparseIndices(
            layer_ids=[3], num_requests=3, token_topk=8, tail_width=4, device="cpu"
        )
        selection = torch.tensor(
            [[0, 1, 2, -1, -1, -1, -1, -1], [9, 2, 5, 7, 0, 4, 1, 3]],
            dtype=torch.int32,
        )
        state.capture(selection, torch.tensor([0, 2]), torch.tensor([3, 10]), layer_id=3)

        rows = state.lookup(torch.tensor([0, 2]), torch.tensor([4, 11]), layer_id=3)

        self.assertEqual(
            rows.tolist(),
            [
                [0, 1, 2, 3, 4, -1, -1, -1, -1, -1, -1, -1],
                [9, 2, 5, 7, 0, 4, 1, 3, 10, 11, -1, -1],
            ],
        )

    def test_fa2_graph_scratch_survives_larger_eager_batch(self):
        backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
        backend._fa2_scratch = {}
        backend._fa2_graph_scratch = {}
        device = torch.device("cpu")
        k_captured, _ = backend._get_fa2_scratch(
            4096, 8, 256, torch.bfloat16, device, in_graph=True
        )
        old_ptr = k_captured.data_ptr()
        old_storage = backend._fa2_graph_scratch[old_ptr]

        k_eager, _ = backend._get_fa2_scratch(
            8192, 8, 256, torch.bfloat16, device, in_graph=False
        )
        self.assertNotEqual(k_eager.data_ptr(), old_ptr)
        self.assertIs(backend._fa2_graph_scratch[old_ptr], old_storage)
        old_storage[0].fill_(1)
        self.assertEqual(k_captured.abs().sum().item(), k_captured.numel())
        self.assertEqual(k_eager.abs().sum().item(), 0)

    def test_backend_uses_req_pool_row_width(self):
        row_width = 262144 + 4 + 4
        req_pool = SimpleNamespace(
            max_context_len=row_width,
            req_to_token=torch.zeros((2, row_width), dtype=torch.int32),
        )
        cfg = SimpleNamespace(
            indexer_compress_ratio=4,
            indexer_budget=2048,
            indexer_kv_heads=1,
        )
        runner = SimpleNamespace(
            token_to_kv_pool=None,
            device=torch.device("cpu"),
            model_config=SimpleNamespace(
                context_len=262144, hf_text_config=cfg, hf_config=cfg
            ),
            req_to_token_pool=req_pool,
        )

        backend = QwenSparseAttnBackend(runner)

        self.assertEqual(backend.max_context_len, row_width)

    def test_apply_rope_does_not_size_rope_cache(self):
        class Sized(Exception):
            pass

        rotary_emb = SimpleNamespace(
            _ensure_cos_sin_cache_length=Mock(),
            get_cos_sin_with_position=Mock(side_effect=Sized),
        )
        with self.assertRaises(Sized):
            QSAIndexer.apply_rope(
                SimpleNamespace(rotary_emb=rotary_emb),
                torch.arange(4),
                torch.zeros(4, 1, 4),
            )
        rotary_emb._ensure_cos_sin_cache_length.assert_not_called()

    def test_extend_row_map_uses_host_lens_without_size_readback(self):
        lens = [4, 0, 7, 1]
        device_lens = torch.tensor(lens, dtype=torch.int32)
        want = _extend_token_to_batch_idx(device_lens, None, len(lens), "cpu")
        self.assertEqual(want.tolist(), [0] * 4 + [2] * 7 + [3])

        with patch(
            "torch.repeat_interleave", wraps=torch.repeat_interleave
        ) as repeat_interleave:
            got = _extend_token_to_batch_idx(device_lens, lens, len(lens), "cpu")
            self.assertTrue(torch.equal(got, want))
            self.assertEqual(repeat_interleave.call_args.kwargs["output_size"], sum(lens))

        short = _extend_token_to_batch_idx(device_lens, lens[:2], len(lens), "cpu")
        self.assertTrue(torch.equal(short, want))

    def test_mtp_capture_seeds_last_rows_without_nonzero(self):
        lens, pool_ids, layer_id = [4, 0, 7, 1], [5, 2, 9, 3], 3
        rows = sum(lens)
        topk = torch.arange(rows * 6, dtype=torch.int32).view(rows, 6)
        seqlens = torch.arange(100, 100 + rows, dtype=torch.int32)
        row_map = _extend_token_to_batch_idx(
            torch.tensor(lens), lens, len(lens), "cpu"
        )
        metadata = SimpleNamespace(
            is_cuda_graph=False,
            req_pool_indices=torch.tensor(pool_ids),
            get_token_to_batch_idx=lambda: row_map,
            get_seqlens_expanded=lambda: seqlens,
        )
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_draft_extend_v2=lambda: False)
        )
        state = QSAMTPSharedSparseIndices(
            layer_ids=[layer_id],
            num_requests=16,
            token_topk=6,
            tail_width=2,
            device="cpu",
        )
        backend = SimpleNamespace(_mtp_shared_sparse_indices=state)

        with patch.object(
            torch.Tensor,
            "nonzero",
            side_effect=AssertionError("nonzero() would synchronize"),
        ):
            QwenSparseAttnBackend.capture_mtp_sparse_indices(
                backend, topk, forward_batch, layer_id, metadata=metadata
            )

        for pool_id, last in ((5, 3), (9, 10), (3, 11)):
            self.assertTrue(torch.equal(state.indices[0, pool_id, :6], topk[last]))
            self.assertEqual(state.captured_len[0, pool_id].item(), 100 + last)
        self.assertTrue(state.indices[0, 2].eq(0).all())
        self.assertEqual(state.captured_len[0, 2].item(), 1)


if __name__ == "__main__":
    unittest.main()
