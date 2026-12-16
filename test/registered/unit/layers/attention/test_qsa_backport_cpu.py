"""CPU regression cases for QSA fixes backported from upstream master."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QSAMTPSharedSparseIndices,
    QwenSparseAttnBackend,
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


if __name__ == "__main__":
    unittest.main()
