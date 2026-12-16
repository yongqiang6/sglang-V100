"""CPU regression cases for QSA fixes backported from upstream master."""

import unittest

import torch

from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QSAMTPSharedSparseIndices,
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


if __name__ == "__main__":
    unittest.main()
