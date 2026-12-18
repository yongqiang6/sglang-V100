"""CPU guards for the V100 MTP/decode rank-4 fusions: pinned host copies,
greedy verify exchange, and local draft top-1."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm import sm70_dense_gemv
from sglang.srt.environ import envs
from sglang.srt.layers import greedy_tp_top1
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.eagle_info import EagleVerifyInput
from sglang.srt.speculative.sm70_draft_top1 import (
    configure_draft_top1,
    draft_top1,
    exchange_top1,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _on_sm70(sm70: bool = True):
    return patch.object(sm70_dense_gemv, "_is_sm70_index", lambda index: sm70)


def _sampling_info():
    return SimpleNamespace(
        is_all_greedy=True,
        penalizer_orchestrator=None,
        grammars=None,
        has_custom_logit_processor=False,
        logit_bias=None,
        vocab_mask=None,
        acc_additive_penalties=None,
        acc_scaling_penalties=None,
        has_watermark_candidates=False,
    )


def _verify_input(topk=1, draft_token_num=4, spec_steps=3):
    return EagleVerifyInput(
        draft_token=torch.arange(4, dtype=torch.int64),
        custom_mask=torch.ones(4, dtype=torch.bool),
        positions=torch.arange(4, dtype=torch.int64),
        retrieve_index=torch.zeros((1, 4), dtype=torch.int64),
        retrieve_next_token=torch.full((1, 4), -1, dtype=torch.int64),
        retrieve_next_sibling=torch.full((1, 4), -1, dtype=torch.int64),
        retrieve_cum_len=None,
        spec_steps=spec_steps,
        topk=topk,
        draft_token_num=draft_token_num,
        capture_hidden_mode=SimpleNamespace(),
        seq_lens_sum=0,
        seq_lens_cpu=torch.tensor([0]),
    )


class TestSm70MtpRank4Cpu(CustomTestCase):
    def test_pinned_kv_lens_ring_reuses_slots_and_reallocates(self):
        """Decode length staging must copy both lists through one pinned slot,
        advance the ring, and grow its capacity for larger batches."""
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

        pool = ReqToTokenPool(
            size=4, max_context_len=16, device="cpu", enable_memory_saver=False
        )
        reqs = [SimpleNamespace(decode_batch_idx=0) for _ in range(2)]
        batch = SimpleNamespace(
            maybe_evict_swa=lambda: None,
            reqs=reqs,
            token_to_kv_pool_allocator=SimpleNamespace(page_size=1),
            req_to_token_pool=pool,
            device="cpu",
            seq_lens_cpu=None,
            req_pool_indices=torch.arange(2, dtype=torch.int64),
            tree_cache=object(),
        )
        seen = []

        def fake_lens(reqs_arg, reserve, page_size):
            return [3, 5], [4, 6], 7

        def fake_alloc(*args, **kwargs):
            seen.append(kwargs)

        with (
            patch.object(eagle_utils, "get_alloc_reserve_per_decode", lambda: 0),
            patch.object(eagle_utils, "page_aligned_decode_alloc_lens", fake_lens),
            patch.object(eagle_utils, "alloc_for_spec_decode", fake_alloc),
        ):
            eagle_utils.eagle_prepare_for_decode(batch)
            pin = pool._eagle_kv_lens_pin
            self.assertEqual(tuple(pin.shape), (4, 512))
            self.assertEqual(pin[0, :4].tolist(), [3, 5, 4, 6])
            self.assertEqual(seen[-1]["cur_kv_lens"].tolist(), [3, 5])
            self.assertEqual(seen[-1]["nxt_kv_lens"].tolist(), [4, 6])
            self.assertEqual(batch.max_seq_len_host, 5)
            eagle_utils.eagle_prepare_for_decode(batch)
            self.assertIs(pool._eagle_kv_lens_pin, pin)
            self.assertEqual(pool._eagle_kv_lens_pin_slot, 2)
            self.assertEqual(pin[1, :4].tolist(), [3, 5, 4, 6])
            self.assertEqual([r.decode_batch_idx for r in reqs], [2, 2])

            # A larger batch replaces the buffer and starts at slot 0.
            reqs.extend(
                [
                    SimpleNamespace(decode_batch_idx=0)
                    for _ in range(300)
                ]
            )
            pin[0].fill_(99)
            fake_lens2 = lambda reqs_arg, reserve, page_size: (
                [1] * len(reqs_arg),
                [2] * len(reqs_arg),
                0,
            )
            with patch.object(
                eagle_utils, "page_aligned_decode_alloc_lens", fake_lens2
            ):
                eagle_utils.eagle_prepare_for_decode(batch)
            pin2 = pool._eagle_kv_lens_pin
            self.assertIsNot(pin2, pin)
            self.assertEqual(tuple(pin2.shape), (4, 2 * len(reqs)))
            self.assertEqual(pool._eagle_kv_lens_pin_slot, 1)
            self.assertEqual(pin2[0, : len(reqs)].tolist(), [1] * len(reqs))

    def test_strict_greedy_batch_admits_only_eagle_topk1_verify(self):
        """The greedy TP top-1 shortcut may bypass logits for EAGLE chain
        verification, not trees, other algorithms, or sampling batches."""
        batch = SimpleNamespace(
            is_prefill_only=False,
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
            spec_info=_verify_input(topk=1),
            global_num_tokens_cpu=None,
            return_logprob=False,
            top_logprobs_nums=None,
            token_ids_logprobs=None,
            sampling_info=_sampling_info(),
        )
        with envs.SGLANG_V100_GREEDY_TP_TOP1.override(True):
            self.assertTrue(greedy_tp_top1.is_strict_greedy_batch(batch))
            batch.spec_info = _verify_input(topk=2)
            self.assertFalse(greedy_tp_top1.is_strict_greedy_batch(batch))
            batch.spec_info = _verify_input(topk=1)
            batch.spec_algorithm = SpeculativeAlgorithm.DFLASH
            self.assertFalse(greedy_tp_top1.is_strict_greedy_batch(batch))
            batch.spec_algorithm = SpeculativeAlgorithm.EAGLE
            batch.sampling_info.is_all_greedy = False
            self.assertFalse(greedy_tp_top1.is_strict_greedy_batch(batch))
            batch.sampling_info.is_all_greedy = True
            batch.sampling_info.logit_bias = torch.zeros(8)
            self.assertFalse(greedy_tp_top1.is_strict_greedy_batch(batch))
        with envs.SGLANG_V100_GREEDY_TP_TOP1.override(False):
            batch.sampling_info.logit_bias = None
            self.assertFalse(greedy_tp_top1.is_strict_greedy_batch(batch))

    def test_eagle_sample_uses_greedy_ids_without_logits(self):
        """Greedy verification must commit the greedy_token_ids successor when
        no full-vocabulary logits were materialized."""
        verify_input = _verify_input(topk=1, draft_token_num=4, spec_steps=3)
        batch = SimpleNamespace(
            device=torch.device("cpu"),
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.tensor([8]),
            sampling_info=_sampling_info(),
            return_logprob=False,
            req_pool_indices=torch.tensor([0]),
        )
        greedy_ids = torch.tensor([11, 12, 13, 14], dtype=torch.int64)
        logits_output = SimpleNamespace(
            next_token_logits=None, greedy_token_ids=greedy_ids
        )
        seen = {}

        def fake_verify_tree_greedy(**kwargs):
            seen["target_predict"] = kwargs["target_predict"]
            return (
                kwargs["predicts"],
                kwargs["accept_index"],
                kwargs["accept_token_num"],
            )

        spec = SimpleNamespace(
            speculative_use_rejection_sampling=False,
            speculative_use_block_verification=False,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        with (
            patch.object(
                eagle_utils, "verify_tree_greedy_func", fake_verify_tree_greedy
            ),
            patch.object(eagle_utils, "get_spec", lambda: spec),
        ):
            predict, accept_lens, accept_index = eagle_utils.eagle_sample(
                verify_input, batch, logits_output
            )
        self.assertEqual(seen["target_predict"].tolist(), [[11, 12, 13, 14]])
        self.assertEqual(tuple(predict.shape), (4,))
        self.assertEqual(tuple(accept_lens.shape), (1,))
        self.assertEqual(tuple(accept_index.shape), (1, 4))

        logits_output.greedy_token_ids = None
        with patch.object(eagle_utils, "get_spec", lambda: spec):
            with self.assertRaises(ValueError):
                eagle_utils.eagle_sample(verify_input, batch, logits_output)

    def test_local_top1_exchange_tie_rule_and_fallback(self):
        """Local shard winners combine into the same global argmax as a full
        logit row, breaking ties toward the lowest vocabulary id."""

        class FakeGroup:
            world_size = 2

            def all_gather(self, candidates, dim=-1):
                values, ids = candidates[:, 0], candidates[:, 1]
                # Rank 0 wins both rows: ties keep the lowest id, and its row 1
                # value beats rank 1.
                other = torch.stack(
                    (values - 0.5, ids + 8), dim=-1
                )
                return torch.cat((candidates, other), dim=-1)

        logits = torch.tensor([[5.0, 5.0], [1.0, 2.0]], dtype=torch.float16)
        got = exchange_top1(logits, (0, 2), FakeGroup())
        self.assertEqual(got.tolist(), [[0], [1]])
        fallback = draft_top1(torch.tensor([[1.0, 3.0], [4.0, 2.0]]), None)
        self.assertEqual(fallback.tolist(), [[1], [0]])

    def test_configure_draft_top1_requires_supported_head(self):
        """The opt-in checks the native Qwen4 MTP head, TP layout and topk before
        switching the draft-only processor to rank-local FP16 logits."""
        from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

        class FakeWeight:
            dtype = torch.float16
            shape = (16, 8)
            device = SimpleNamespace(type="cuda", index=0)

        processor = SimpleNamespace(
            do_tensor_parallel_all_gather=True,
            do_tensor_parallel_all_gather_dp_attn=False,
            use_attn_tp_group=False,
            return_full_logits=False,
            use_fp32_lm_head=False,
            logit_scale=None,
            final_logit_softcapping=None,
            vocab_size=16,
        )
        head = SimpleNamespace(
            weight=FakeWeight(),
            shard_indices=SimpleNamespace(
                org_vocab_start_index=0, num_org_elements=16
            ),
            num_added_embeddings=0,
        )
        model = object.__new__(Qwen4ExpForCausalLMMTP)
        model.lm_head = head
        model.logits_processor = processor
        runner = SimpleNamespace(
            server_args=SimpleNamespace(
                enable_dp_attention=False, enable_lora=False, pp_size=1
            ),
            model=model,
        )
        with envs.SGLANG_SM70_MTP_LOCAL_TOP1.override(False):
            self.assertIsNone(
                configure_draft_top1(
                    runner,
                    topk=1,
                    hot_token_id=None,
                    rejection_sampling=False,
                )
            )
        with envs.SGLANG_SM70_MTP_LOCAL_TOP1.override(True):
            with self.assertRaises(ValueError):
                configure_draft_top1(
                    runner,
                    topk=2,
                    hot_token_id=None,
                    rejection_sampling=False,
                )
            with self.assertRaises(ValueError):
                configure_draft_top1(
                    runner,
                    topk=1,
                    hot_token_id=None,
                    rejection_sampling=True,
                )
            with _on_sm70():
                spec = configure_draft_top1(
                    runner,
                    topk=1,
                    hot_token_id=None,
                    rejection_sampling=False,
                )
            self.assertEqual(spec, (0, 16))
            self.assertFalse(processor.do_tensor_parallel_all_gather)
            self.assertTrue(processor._sm70_keep_fp16_local_logits)

    def test_logits_processor_keeps_draft_fp16_shard_without_cast(self):
        """The draft-only processor returns the FP16 local shard unchanged
        instead of casting it to FP32 or using the shared logits buffer."""
        from sglang.srt.layers.logits_processor import LogitsProcessor

        processor = object.__new__(LogitsProcessor)
        processor.vocab_size = 16
        processor._sm70_keep_fp16_local_logits = True
        logits = torch.randn(3, 8, dtype=torch.float16)
        metadata = SimpleNamespace(next_token_logits_buffer=torch.empty(3, 16))
        out = processor._copy_logits_to_buffer(logits, metadata)
        self.assertIs(out.dtype, torch.float16)
        self.assertEqual(tuple(out.shape), (3, 8))
        self.assertEqual(out.data_ptr(), logits.data_ptr())


if __name__ == "__main__":
    unittest.main()
