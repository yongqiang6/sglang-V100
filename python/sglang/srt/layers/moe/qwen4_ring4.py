"""Experimental TP4 NVFP4 Down / Ring4 pipeline for Qwen4 target verify."""

import torch

from sglang.kernels.ops.elementwise.elementwise import (
    fused_gate_sigmoid_mul_add,
    shared_gate_values,
)
from sglang.kernels.ops.moe import sm70_nvfp4_moe_decode as sm70
from sglang.srt.environ import envs


def down_ring4(
    hidden, weights, ids, scores, shared, gate_weight, comm, *, full_batch, defer_sum=False
):
    """Run one fused Down or overlap two Down slices with ordered reductions."""
    main = torch.cuda.current_stream(hidden.device)
    side = comm.down_stream
    gate = None
    if (
        shared is not None
        and shared.dtype == torch.float16
        and shared.is_contiguous()
        and (full_batch or envs.SGLANG_V100_MOE_DOWN_FUSE_SHARED.get())
    ):
        # The projection was enqueued on side before this call. Keep its
        # scalar gate on that stream while the main stream computes Gate/up.
        with torch.cuda.stream(side):
            gate = shared_gate_values(hidden, gate_weight)

    if full_batch and gate is None:
        # Join any projection already queued before returning to the normal FFN.
        main.wait_stream(side)
        return None

    native = sm70._load_ops()
    rows = hidden.shape[0]
    partial = torch.empty_like(hidden)
    buffers = sm70.fused_buffers(ids.numel(), hidden.device)
    native.gate_only(hidden, *weights, ids, scores, *buffers, partial)
    pre = buffers[0].view(rows, sm70.TOP_K, -1)
    _, w2, _, scales, _, global_scale = weights

    if full_batch:
        # Only the projection and its gate ran on the side stream. Join once
        # after routed Gate/up, then keep Down and the TP sum on main.
        main.wait_stream(side)
        shared.record_stream(main)
        gate.record_stream(main)
        native.down_rows_shared(
            pre, w2, scales, global_scale, ids, scores, partial, shared, gate
        )
        # The FFN boundary can fold its one outstanding sum into HC.
        return partial if defer_sum else comm.custom_all_reduce(partial)

    def down(chunk):
        args = (
            pre[chunk],
            w2,
            scales,
            global_scale,
            ids[chunk],
            scores[chunk],
            partial[chunk],
        )

        if gate is None:
            native.down_rows(*args)
        else:
            native.down_rows_shared(*args, shared[chunk], gate[chunk])

    def add_shared(chunk):
        if shared is not None and gate is None:
            fused_gate_sigmoid_mul_add(
                hidden[chunk], gate_weight, shared[chunk], partial[chunk]
            )

    split = rows // 2
    result = torch.empty_like(hidden)
    # Both buffers belong to the main stream. Fork after the first Down, then
    # join before reusing the communicator or releasing any shared storage.
    first, second = slice(None, split), slice(split, None)
    # Only the fused store reads shared data in Down A. In both cases
    # snapshot side before Ring4 A so Down B stays independent of it.
    if gate is None:
        down(first)
    if shared is not None:
        main.wait_stream(side)
        shared.record_stream(main)
    if gate is not None:
        gate.record_stream(main)
        down(first)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        add_shared(first)
        comm.custom_all_reduce(partial[first], output=result[first])
    down(second)
    add_shared(second)
    main.wait_stream(side)
    comm.custom_all_reduce(partial[second], output=result[second])
    return result


def try_overlap_down(hidden, mlp, *, defer_sum=False):
    """Return a TP sum, or a full Down partial when the boundary owes the sum."""
    from sglang.srt.distributed.device_communicators.ring4_all_reduce import (
        Ring4AllReduce,
    )
    from sglang.srt.layers.dp_attention import is_enable_moe_cp_allgather
    from sglang.srt.layers.moe.moe_runner.marlin import (
        _fused_unpack_packed_topk,
        _use_sm70_nvfp4_decode,
    )
    from sglang.srt.layers.moe.utils import post_experts_sum_is_one_all_reduce
    from sglang.srt.runtime_context import get_exec, get_parallel

    parallel = get_parallel()
    if (
        not isinstance(hidden, torch.Tensor)
        or hidden.ndim != 2
        or hidden.dtype != torch.float16
        or not hidden.is_contiguous()
        or hidden.shape[1] != sm70.HIDDEN_SIZE
        or not 16 <= hidden.shape[0] <= sm70.max_tokens()
        or parallel.tp_size != 4
        or parallel.moe_tp_size != 4
        or parallel.attn_dp_size != 1
        or mlp.reduce_results
        or mlp.enable_shared_expert_fusion
        or mlp.num_experts != sm70.NUM_EXPERTS
        or get_exec().overlap.enable_two_batch_overlap
        or get_exec().moe.enable_paged_experts
        or is_enable_moe_cp_allgather()
        or not post_experts_sum_is_one_all_reduce()
        or envs.SGLANG_V100_NVFP4_MOE_HALF_PARTIALS.get()
        or not sm70.sm70_nvfp4_moe_decode_available()
    ):
        return None
    comm = parallel.tp_group.ca_comm
    if (
        not isinstance(comm, Ring4AllReduce)
        or comm.disabled
        or comm.down_stream is None
        or (defer_sum and not comm.full_down)
        or (comm.full_down and mlp.shared_expert is None)
        or (mlp.shared_expert is not None and mlp.shared_expert_gate is None)
        or not comm.should_custom_ar(hidden)
    ):
        return None

    experts = mlp.experts
    if (
        not hasattr(experts, "w13_weight")
        or not hasattr(experts, "w2_weight")
        or tuple(experts.w13_weight.shape) != sm70.W13_SHAPE
        or tuple(experts.w2_weight.shape) != sm70.W2_SHAPE
        or experts.runner_backend is None
        or not experts.runner_backend.is_marlin()
        or experts.moe_runner_config.apply_router_weight_on_input
        or not hasattr(experts.quant_method, "get_marlin_quant_info")
    ):
        return None
    info = experts.quant_method.get_marlin_quant_info(experts)
    weights = (
        info.w13_qweight,
        info.w2_qweight,
        info.w13_scales,
        info.w2_scales,
        info.w13_global_scale,
        info.w2_global_scale,
    )
    if (
        info.expert_map is not None
        or not all(t is not None and t.is_contiguous() for t in weights)
        or not sm70._fused_operands_aligned(hidden, *weights[:4])
    ):
        return None

    logits, _ = mlp.gate(hidden)
    topk = mlp.topk(hidden, logits)
    if hasattr(topk, "topk_weights"):
        ids, scores = topk.topk_ids, topk.topk_weights
    elif hasattr(topk, "packed_topk_ids"):
        ids, scores = _fused_unpack_packed_topk(topk.packed_topk_ids)
    else:
        return None
    if not _use_sm70_nvfp4_decode(hidden, ids, scores, info, experts.moe_runner_config):
        return None
    # The shared projection is independent of routed Gate/up and Down A.
    shared = None
    if mlp.shared_expert is not None:
        comm.down_stream.wait_stream(torch.cuda.current_stream(hidden.device))
        with torch.cuda.stream(comm.down_stream):
            shared = mlp._forward_shared_experts(hidden, apply_gate=False)
    gate = mlp.shared_expert_gate.weight.squeeze() if shared is not None else None
    return down_ring4(
        hidden,
        weights,
        ids,
        scores,
        shared,
        gate,
        comm,
        full_batch=comm.full_down,
        defer_sum=defer_sum,
    )
