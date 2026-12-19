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


def _req(rid, prompt, finished=False):
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=list(prompt),
        multimodal_inputs=None,
        sampling_params=SimpleNamespace(custom_params=None),
        finished=lambda: finished,
    )


def _proposal_prompt(prefix_start, continuation):
    prefix = list(range(prefix_start, prefix_start + 8))
    return prefix + list(continuation) + prefix[:7]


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
        """Idle, non-greedy, grammar and multimodal batches skip lookup."""
        for reason in ("sampling", "grammar", "multimodal", "idle"):
            with self.subTest(reason=reason):
                lookup = GreedyPromptLookup(3, "cpu")
                req = SimpleNamespace(
                    multimodal_inputs=object() if reason == "multimodal" else None,
                    finished=lambda: False,
                )
                batch = SimpleNamespace(
                    forward_mode=SimpleNamespace(is_idle=lambda: reason == "idle"),
                    reqs=[] if reason == "idle" else [req],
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
        lookup = GreedyPromptLookup(3, "cpu")
        req = SimpleNamespace(
            multimodal_inputs=None,
            sampling_params=SimpleNamespace(custom_params={"prompt_lookup": False}),
            finished=lambda: False,
        )
        batch = SimpleNamespace(
            reqs=[req],
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            sampling_info=SimpleNamespace(is_all_greedy=True),
            has_grammar=False,
        )
        self.assertIsNone(lookup.draft(batch, None))
        self.assertEqual(lookup.states, {})

    def test_multi_request_batch_proposes_per_row_and_keeps_partial_hits(self):
        """Each request row keeps its own suffix index and proposal."""
        req_a = _req("a", _proposal_prompt(10, [21, 22, 23]))
        req_b = _req("b", _proposal_prompt(30, [41, 42, 43]))
        req_miss = _req("miss", [100, 101, 102, 103, 104, 105, 106, 107])
        lookup = GreedyPromptLookup(3, "cpu")
        batch = SimpleNamespace(
            reqs=[req_a, req_b, req_miss],
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            sampling_info=SimpleNamespace(is_all_greedy=True),
            has_grammar=False,
        )
        proposals = lookup.draft(batch, torch.tensor([17, 37, 107], dtype=torch.int32))
        self.assertEqual(
            proposals, [(21, 22, 23), (41, 42, 43), None]
        )
        self.assertEqual(lookup.states[id(req_a)].hit_ct, 1)
        self.assertEqual(lookup.states[id(req_miss)].hit_ct, 0)
        self.assertEqual(lookup.states[id(req_miss)].attempt_ct, 1)

        lookup.discard([req_a])
        self.assertNotIn(id(req_a), lookup.states)
        self.assertIn(id(req_b), lookup.states)

        lookup.discard([req_b])
        self.assertNotIn(id(req_b), lookup.states)

    def test_finished_request_state_is_pruned_on_next_draft(self):
        req = _req("done", _proposal_prompt(10, [21, 22, 23]))
        lookup = GreedyPromptLookup(3, "cpu")
        batch = SimpleNamespace(
            reqs=[req],
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            sampling_info=SimpleNamespace(is_all_greedy=True),
            has_grammar=False,
        )
        lookup.draft(batch, torch.tensor([17], dtype=torch.int32))
        self.assertIn(id(req), lookup.states)
        req.finished = lambda: True
        lookup.draft(batch, torch.tensor([17], dtype=torch.int32))
        self.assertNotIn(id(req), lookup.states)

    def test_draft_all_hits_skips_cuda_graph_for_batched_requests(self):
        """When every batch row hits, lookup replaces the whole draft chain."""
        lookup = SimpleNamespace(
            draft=lambda batch, bonus_tokens: [(11, 12, 13), (21, 22, 23)],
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
            _topk1_parents_prealloc=torch.tensor(
                [[-1, 0, 1], [-1, 0, 1]], dtype=torch.int64
            ),
            _topk1_score_indices_prealloc=torch.tensor(
                [[0, 1, 2], [0, 1, 2]], dtype=torch.int64
            ),
            tree_mask_mode=None,
            device="cpu",
            cuda_graph_runner=SimpleNamespace(execute=fail_execute),
        )
        worker._topk1_chain_tensors = EagleDraftWorker._topk1_chain_tensors.__get__(
            worker
        )
        worker._override_lookup_rows = EagleDraftWorker._override_lookup_rows.__get__(
            worker
        )
        batch = SimpleNamespace(
            spec_info=SimpleNamespace(
                bonus_tokens=torch.tensor([10, 20], dtype=torch.int32)
            ),
            reqs=[object(), object()],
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
        self.assertEqual(seen["draft_tokens"].tolist(), [[11, 12, 13], [21, 22, 23]])
        self.assertEqual(seen["parent_list"].tolist(), [[-1, 0, 1], [-1, 0, 1]])
        self.assertEqual(seen["top_scores_index"].tolist(), [[0, 1, 2], [0, 1, 2]])
        self.assertIsNone(seen["draft_probs"])

    def test_draft_partial_hits_runs_mtp_and_overrides_hit_rows(self):
        """Mixed hits run the MTP draft graph and replace only hitting rows."""
        lookup = SimpleNamespace(
            draft=lambda batch, bonus_tokens: [(11, 12, 13), None],
        )
        mtp_tokens = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64)
        graph_calls = []

        def execute(forward_batch):
            graph_calls.append(forward_batch)
            return (
                torch.tensor([[-1, 0, 1], [-1, 0, 1]], dtype=torch.int64),
                torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.int64),
                mtp_tokens,
                None,
            )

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
            _topk1_parents_prealloc=torch.tensor(
                [[-1, 0, 1], [-1, 0, 1]], dtype=torch.int64
            ),
            _topk1_score_indices_prealloc=torch.tensor(
                [[0, 1, 2], [0, 1, 2]], dtype=torch.int64
            ),
            tree_mask_mode=None,
            device="cpu",
            cuda_graph_runner=SimpleNamespace(execute=execute),
        )
        worker._topk1_chain_tensors = EagleDraftWorker._topk1_chain_tensors.__get__(
            worker
        )
        worker._override_lookup_rows = EagleDraftWorker._override_lookup_rows.__get__(
            worker
        )
        batch = SimpleNamespace(
            spec_info=SimpleNamespace(
                bonus_tokens=torch.tensor([10, 20], dtype=torch.int32)
            ),
            reqs=[object(), object()],
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False)
        )
        seen = {}

        def fake_build(*args, **kwargs):
            seen["draft_tokens"] = args[4]
            return SimpleNamespace(iteration_ids=None)

        with (
            patch.object(
                eagle_worker_v2,
                "prepare_for_draft",
                lambda *args, **kwargs: (forward_batch, True, None),
            ),
            patch.object(eagle_worker_v2, "build_eagle_verify_input", fake_build),
        ):
            EagleDraftWorker.draft(worker, batch)
        self.assertEqual(len(graph_calls), 1)
        self.assertEqual(seen["draft_tokens"].tolist(), [[11, 12, 13], [4, 5, 6]])
        self.assertEqual(mtp_tokens.tolist(), [[1, 2, 3], [4, 5, 6]])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_async_history_uses_verified_tokens_and_resets_requests(self):
        """Pinned history drains verified rows only and tracks requests separately."""
        lookup = GreedyPromptLookup(3, "cuda")
        req_a = _req("a", list(range(40)))
        req_b = _req("b", list(range(100, 140)))
        batch = SimpleNamespace(
            reqs=[req_a, req_b],
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            sampling_info=SimpleNamespace(is_all_greedy=True),
            has_grammar=False,
        )
        bonus = torch.tensor([0, 140], dtype=torch.int32, device="cuda")
        lookup.draft(batch, bonus)
        lookup.observe(
            batch,
            torch.tensor(
                [[1, 2, 999, 999], [141, 142, 143, 999]],
                dtype=torch.int32,
                device="cuda",
            ),
            torch.tensor([2, 3], dtype=torch.int32, device="cuda"),
        )
        lookup._drain()
        self.assertEqual(lookup.states[id(req_a)].index.suffix[-3:], [0, 1, 2])
        self.assertNotIn(999, lookup.states[id(req_a)].index.suffix)
        self.assertEqual(
            lookup.states[id(req_b)].index.suffix[-4:], [140, 141, 142, 143]
        )
        req_c = _req("c", list(range(200, 240)))
        batch.reqs = [req_c]
        lookup.draft(
            batch, torch.tensor([240], dtype=torch.int32, device="cuda")
        )
        self.assertEqual(
            lookup.states[id(req_c)].index.suffix, list(range(233, 241))
        )


if __name__ == "__main__":
    unittest.main()
