"""Exact global top-1 for a sharded native MTP head on Volta."""

from __future__ import annotations

import torch

from sglang.srt.environ import envs


def configure_draft_top1(
    runner,
    *,
    topk: int,
    hot_token_id,
    rejection_sampling: bool,
):
    """Keep the full draft vocabulary, but exchange only each shard's winner."""
    if not envs.SGLANG_SM70_MTP_LOCAL_TOP1.get():
        return None

    from sglang.kernels.ops.gemm.sm70_dense_gemv import is_sm70
    from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

    args = runner.server_args
    model = runner.model
    if (
        not isinstance(model, Qwen4ExpForCausalLMMTP)
        or topk != 1
        or hot_token_id is not None
        or rejection_sampling
        or args.enable_dp_attention
        or args.enable_lora
        or args.pp_size != 1
    ):
        raise ValueError(
            "SM70 draft top-1 requires native Qwen4 MTP, ordinary TP, "
            "topk=1, the full vocabulary and no rejection sampling"
        )
    head, processor = model.lm_head, model.logits_processor
    shard = head.shard_indices
    if (
        head.weight.dtype != torch.float16
        or head.weight.device.type != "cuda"
        or not is_sm70(head.weight.device)
        or not processor.do_tensor_parallel_all_gather
        or processor.do_tensor_parallel_all_gather_dp_attn
        or processor.use_attn_tp_group
        or processor.return_full_logits
        or processor.use_fp32_lm_head
        or processor.logit_scale is not None
        or processor.final_logit_softcapping is not None
        or head.num_added_embeddings != 0
        or not (0 < shard.num_org_elements <= head.weight.shape[0])
        or not (0 < processor.vocab_size < 2**24)
    ):
        raise ValueError("Unsupported head layout for SM70 draft top-1")

    # Draft runner only; target verification keeps full-vocabulary logits.
    processor.do_tensor_parallel_all_gather = False
    processor._sm70_keep_fp16_local_logits = True
    return (shard.org_vocab_start_index, shard.num_org_elements)


def exchange_top1(logits: torch.Tensor, spec, group) -> torch.Tensor:
    """Match argmax of concatenated TP shards, including the lowest-ID tie rule."""
    shard_start, valid_columns = spec
    values, indices = logits[:, :valid_columns].max(dim=-1)
    candidates = torch.stack((values.float(), (indices + shard_start).float()), dim=-1)
    gathered = group.all_gather(candidates, dim=-1).reshape(
        logits.shape[0], group.world_size, 2
    )
    rank = gathered[..., 0].argmax(dim=-1, keepdim=True)
    return gathered[..., 1].gather(1, rank).long()


def draft_top1(logits: torch.Tensor, spec) -> torch.Tensor:
    if spec is None:
        return torch.argmax(logits, dim=-1, keepdim=True)
    from sglang.srt.distributed import get_tp_group

    return exchange_top1(logits, spec, get_tp_group())
