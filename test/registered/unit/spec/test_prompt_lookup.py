"""CPU/GPU guards for the opt-in greedy SM70 prompt-lookup draft path."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.speculative import eagle_worker_v2
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.srt.speculative.prompt_lookup import (
    GreedyPromptLookup,
    PromptSuffixIndex,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestPromptLookup(CustomTestCase):
    def test_lookup_requires_exact_suffix_and_complete_proposal(self):
        """Only an exact 8-token suffix match yields all three proposed tokens."""
        index = PromptSuffixIndex(list(range(30)))
        self.assertIsNone(index.propose())
        index.suffix = list(range(8))
        self.assertEqual(index.propose(), (8, 9, 10))
        index.accept([99])
        self.assertIsNone(index.propose())

    def test_verified_history_overrides_rejected_proposals(self):
        """History advances only with target-verified tokens, never rejections."""
        index = PromptSuffixIndex(list(range(50)))
        index.suffix = list(range(8))
        self.assertEqual(index.propose(), (8, 9, 10))
        index.accept([8, 42])
        self.assertEqual(index.suffix, [2, 3, 4, 5, 6, 7, 8, 42])
        self.assertIsNone(index.propose())

    def test_unsupported_requests_fall_back_without_reading_gpu(self):
        """Idle, batched, non-greedy, grammar and multimodal batches skip lookup."""
        for reason in ("sampling", "grammar", "multimodal", "batch", "idle"):
            with self.subTest(reason=reason):
                lookup = GreedyPromptLookup.__new__(GreedyPromptLookup)
                lookup.pending = lookup.request = lookup.index = None
                lookup.hits = lookup.attempts = 0
                req = SimpleNamespace(
                    multimodal_inputs=object() if reason == "multimodal" else None
                )
                batch = SimpleNamespace(
                    forward_mode=SimpleNamespace(is_idle=lambda: reason == "idle"),
                    reqs=[req] * (2 if reason == "batch" else 1),
                    sampling_info=SimpleNamespace(is_all_greedy=reason != "sampling"),
                    has_grammar=reason == "grammar",
                )
                self.assertIsNone(lookup.draft(batch, None))

    def test_last_matching_occurrence_is_used(self):
        """A later duplicate suffix replaces the earlier continuation."""
        prompt = list(range(8)) + [11, 12, 13] + list(range(8)) + [21, 22, 23]
        index = PromptSuffixIndex(prompt)
        index.suffix = list(range(8))
        self.assertEqual(index.propose(), (21, 22, 23))

    def test_request_opt_out_does_not_read_bonus_or_track_history(self):
        """A per-request prompt_lookup=False opts out on a shared model."""
        lookup = GreedyPromptLookup.__new__(GreedyPromptLookup)
        lookup.pending = lookup.request = lookup.index = None
        lookup.hits = lookup.attempts = 0
        batch = SimpleNamespace(
            reqs=[
                SimpleNamespace(
                    multimodal_inputs=None,
                    sampling_params=SimpleNamespace(
                        custom_params={"prompt_lookup": False}
                    ),
                )
            ],
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            sampling_info=SimpleNamespace(is_all_greedy=True),
            has_grammar=False,
        )
        self.assertIsNone(lookup.draft(batch, None))
        self.assertIsNone(lookup.request)

    def test_draft_uses_lookup_tokens_and_skips_cuda_graph(self):
        """A lookup hit replaces the draft chain without replaying the draft graph."""
        lookup_tokens = torch.tensor([[11, 12, 13]], dtype=torch.int64)
        lookup = SimpleNamespace(
            draft=lambda batch, bonus_tokens: lookup_tokens,
            observe=None,
        )

        def fail_execute(*args, **kwargs):
            raise AssertionError("draft graph must not replay")

        worker = SimpleNamespace(
            topk=1,
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            seed_dsa_topk_from_draft_extend=False,
            megakernel=None,
            prompt_lookup=lookup,
            req_to_token_pool=None,
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(runner_ids=None)
            ),
            draft_runner=SimpleNamespace(canary_manager=None),
            _topk1_parents_prealloc=torch.tensor([[-1, 0, 1]], dtype=torch.int64),
            _topk1_score_indices_prealloc=torch.tensor(
                [[0, 1, 2]], dtype=torch.int64
            ),
            tree_mask_mode=None,
            device="cpu",
            cuda_graph_runner=SimpleNamespace(execute=fail_execute),
        )
        batch = SimpleNamespace(
            spec_info=SimpleNamespace(
                bonus_tokens=torch.tensor([10], dtype=torch.int32)
            ),
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False)
        )
        verify_input = SimpleNamespace(iteration_ids=None)
        seen = {}

        def fake_build(*args, **kwargs):
            seen["parent_list"] = args[2]
            seen["top_scores_index"] = args[3]
            seen["draft_tokens"] = args[4]
            seen["draft_probs"] = args[5]
            return verify_input

        with (
            patch.object(
                eagle_worker_v2,
                "prepare_for_draft",
                lambda *args, **kwargs: (forward_batch, True, None),
            ),
            patch.object(eagle_worker_v2, "build_eagle_verify_input", fake_build),
        ):
            result = EagleDraftWorker.draft(worker, batch)
        self.assertIs(result, verify_input)
        self.assertIs(seen["draft_tokens"], lookup_tokens)
        self.assertEqual(seen["parent_list"].tolist(), [[-1, 0, 1]])
        self.assertEqual(seen["top_scores_index"].tolist(), [[0, 1, 2]])
        self.assertIsNone(seen["draft_probs"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_async_history_uses_verified_tokens_and_resets_requests(self):
        """Pinned history drains verified tokens only and rebuilds for a new request."""
        lookup = GreedyPromptLookup(3, "cuda")
        req = SimpleNamespace(
            rid="one",
            origin_input_ids=list(range(40)),
            multimodal_inputs=None,
            sampling_params=SimpleNamespace(custom_params=None),
        )
        batch = SimpleNamespace(
            reqs=[req],
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            sampling_info=SimpleNamespace(is_all_greedy=True),
            has_grammar=False,
        )
        lookup.draft(batch, torch.tensor([0], dtype=torch.int32, device="cuda"))
        lookup.observe(
            batch,
            torch.tensor([[1, 2, 999, 999]], dtype=torch.int32, device="cuda"),
            torch.tensor([2], dtype=torch.int32, device="cuda"),
        )
        lookup._drain()
        self.assertEqual(lookup.index.suffix[-3:], [0, 1, 2])
        self.assertNotIn(999, lookup.index.suffix)
        req2 = SimpleNamespace(
            rid="two",
            origin_input_ids=list(range(100, 140)),
            multimodal_inputs=None,
            sampling_params=SimpleNamespace(custom_params=None),
        )
        batch.reqs = [req2]
        lookup.draft(batch, torch.tensor([140], dtype=torch.int32, device="cuda"))
        self.assertEqual(lookup.index.suffix, list(range(133, 141)))


if __name__ == "__main__":
    unittest.main()
