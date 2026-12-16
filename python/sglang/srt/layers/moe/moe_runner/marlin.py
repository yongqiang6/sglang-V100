from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    RunnerInput,
    RunnerOutput,
    register_fused_func,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        StandardCombineInput,
        StandardDispatchOutput,
    )


@triton.jit
def _unpack_packed_topk_kernel(packed_ptr, ids_ptr, w_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    packed = tl.load(
        packed_ptr + offs, mask=mask
    )  # int32 (id << 16) | bf16-weight-bits
    tl.store(ids_ptr + offs, packed >> 16, mask=mask)  # expert id (high 16 bits)
    wbits = (packed & 0xFFFF).to(tl.int16)  # bf16 weight bits (low 16 bits)
    tl.store(
        w_ptr + offs, wbits.to(tl.bfloat16, bitcast=True).to(tl.float32), mask=mask
    )


def _fused_unpack_packed_topk(packed: torch.Tensor):
    """Single-launch inverse of the fused topk pack ((id << 16) | bf16-weight-bits).

    Returns (topk_ids int32, topk_weights float32). Collapses the ~5 elementwise
    ops (shift / mask / int16 / bitcast / cast) the torch reference emits per call
    into one Triton launch. Mirrors _pack_topk_kernel (ops/lora/moe/trtllm_lora_temp/topk_pack).
    """
    packed = packed.contiguous()
    ids = torch.empty_like(packed, dtype=torch.int32)
    w = torch.empty(packed.shape, dtype=torch.float32, device=packed.device)
    numel = packed.numel()
    if numel:
        BLOCK = 1024
        _unpack_packed_topk_kernel[(triton.cdiv(numel, BLOCK),)](
            packed, ids, w, numel, BLOCK=BLOCK
        )
    return ids, w


@dataclass
class MarlinRunnerInput(RunnerInput):
    """Input bundle passed to the Marlin runner core."""

    hidden_states: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    router_logits: torch.Tensor

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.MARLIN


@dataclass
class MarlinRunnerOutput(RunnerOutput):
    """Output bundle returned from the Marlin runner core."""

    hidden_states: torch.Tensor

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.MARLIN


@dataclass
class MarlinMoeQuantInfo(MoeQuantInfo):
    """Quantization payload consumed by the Marlin backend."""

    w13_qweight: torch.Tensor
    w2_qweight: torch.Tensor
    w13_scales: torch.Tensor
    w2_scales: torch.Tensor
    w13_g_idx_sort_indices: Optional[torch.Tensor]
    w2_g_idx_sort_indices: Optional[torch.Tensor]
    weight_bits: int

    # GPTQ specific (Optional)
    w13_g_idx: Optional[torch.Tensor] = None
    w2_g_idx: Optional[torch.Tensor] = None
    is_k_full: bool = True

    # AWQ specific (Optional)
    w13_qzeros: Optional[torch.Tensor] = None
    w2_qzeros: Optional[torch.Tensor] = None

    # Optional
    expert_map: Optional[torch.Tensor] = None
    global_num_experts: int = -1
    w13_global_scale: Optional[torch.Tensor] = None
    w2_global_scale: Optional[torch.Tensor] = None
    w13_bias: Optional[torch.Tensor] = None
    w2_bias: Optional[torch.Tensor] = None


def _sm70_nvfp4_shapes(
    quant_info: "MarlinMoeQuantInfo", runner_config: MoeRunnerConfig
) -> tuple[bool, bool]:
    from sglang.kernels.ops.moe import sm70_nvfp4_moe_decode as sm70

    w13_shape = tuple(quant_info.w13_qweight.shape)
    w2_shape = tuple(quant_info.w2_qweight.shape)
    is_tp4 = (
        w13_shape == sm70.W13_SHAPE
        and w2_shape == sm70.W2_SHAPE
        and runner_config.num_experts == runner_config.num_local_experts
        == sm70.NUM_EXPERTS
    )
    is_ep4 = (
        w13_shape == sm70.EP4_W13_SHAPE
        and w2_shape == sm70.EP4_W2_SHAPE
        and runner_config.num_experts == sm70.NUM_EXPERTS
        and runner_config.num_local_experts == sm70.EP4_NUM_LOCAL_EXPERTS
    )
    return is_tp4, is_ep4


def _use_sm70_nvfp4_decode(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    quant_info: MarlinMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> bool:
    """Whether this call is the exact NVFP4 decode shape the SM70 kernel runs.

    The kernel computes plain gated SiLU, applies the router weights and sums
    the routes, so anything that changes those semantics stays on Marlin.
    """
    from sglang.kernels.ops.moe import sm70_nvfp4_moe_decode as sm70

    is_tp4, is_ep4 = _sm70_nvfp4_shapes(quant_info, runner_config)
    if not (is_tp4 or is_ep4):
        return False
    expected_globals = (
        sm70.EP4_NUM_LOCAL_EXPERTS if is_ep4 else sm70.NUM_EXPERTS
    )
    num_tokens = hidden_states.shape[0]
    return (
        hidden_states.dtype == torch.float16
        and hidden_states.ndim == 2
        and 1 <= num_tokens <= sm70.max_tokens()
        and hidden_states.shape[1] == sm70.HIDDEN_SIZE
        and tuple(topk_ids.shape) == (num_tokens, sm70.TOP_K)
        and topk_ids.dtype == torch.int32
        and topk_weights.dtype == torch.float32
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
        and quant_info.weight_bits == 4
        and quant_info.w13_qweight.dtype == torch.int32
        and quant_info.w2_qweight.dtype == torch.int32
        and quant_info.w13_scales.dtype == torch.float8_e4m3fn
        and quant_info.w2_scales.dtype == torch.float8_e4m3fn
        and quant_info.w13_qzeros is None
        and quant_info.w2_qzeros is None
        and quant_info.w13_g_idx is None
        and quant_info.w2_g_idx is None
        and quant_info.w13_bias is None
        and quant_info.w2_bias is None
        and quant_info.w13_global_scale is not None
        and quant_info.w2_global_scale is not None
        and quant_info.w13_global_scale.dtype == torch.float32
        and quant_info.w2_global_scale.dtype == torch.float32
        and quant_info.w13_global_scale.numel() == expected_globals
        and quant_info.w2_global_scale.numel() == expected_globals
        and runner_config.is_gated
        and runner_config.activation == "silu"
        and runner_config.gemm1_alpha is None
        and runner_config.gemm1_clamp_limit is None
        and runner_config.swiglu_limit is None
        and not runner_config.no_combine
        and runner_config.routed_scaling_factor in (None, 1.0)
        and sm70.sm70_nvfp4_moe_decode_available()
        and sm70.sm70_nvfp4_moe_ops_loaded()
    )


def _use_sm70_nvfp4_prefill(
    hidden_states: torch.Tensor,
    quant_info: MarlinMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> bool:
    """Whether this call should try the native SM70 NVFP4 MoE prefill kernel."""
    from sglang.kernels.ops.moe import sm70_nvfp4_moe_decode as sm70

    return (
        hidden_states.dtype == torch.float16
        and hidden_states.ndim == 2
        and hidden_states.shape[0] > sm70.max_tokens()
        and quant_info.weight_bits == 4
        and quant_info.w13_qzeros is None
        and quant_info.w2_qzeros is None
        and quant_info.w13_scales.dtype == torch.float8_e4m3fn
        and quant_info.w2_scales.dtype == torch.float8_e4m3fn
        and quant_info.w13_global_scale is not None
        and quant_info.w2_global_scale is not None
        and quant_info.w13_g_idx is None
        and quant_info.w2_g_idx is None
        and quant_info.w13_bias is None
        and quant_info.w2_bias is None
        and runner_config.is_gated
        and runner_config.activation == "silu"
        and runner_config.gemm1_alpha is None
        and runner_config.gemm1_clamp_limit is None
        and runner_config.swiglu_limit is None
        and not runner_config.no_combine
        and runner_config.routed_scaling_factor in (None, 1.0)
    )


@register_fused_func("none", "marlin")
def fused_experts_none_to_marlin(
    dispatch_output: StandardDispatchOutput,
    quant_info: MarlinMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

    hidden_states = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output

    # The fused gate+topk kernel (SGLANG_OPT_USE_FUSED_GATE_TOPK) emits a
    # PackedTopKOutput -- int32 (expert_id << 16) | bf16-weight-bits -- for the
    # FlashInfer trtllm routed kernel, which unpacks device-side. The Marlin
    # runner reads topk_ids / topk_weights separately, so unpack it here.
    if not hasattr(topk_output, "topk_weights"):
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        topk_ids, topk_weights = _fused_unpack_packed_topk(topk_output.packed_topk_ids)
        topk_output = StandardTopKOutput(
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            router_logits=topk_output.router_logits,
        )

    if runner_config.is_gated:
        assert runner_config.activation in {
            "silu",
            "situ",
        }, f"Only gated SiLU/SiTU is supported, got {runner_config.activation}."
    elif runner_config.activation not in {"silu", "relu2"}:
        raise ValueError(
            f"Unsupported Marlin MoE activation: {runner_config.activation}"
        )

    # Marlin always applies the router weight inside its down GEMM.
    assert (
        not runner_config.no_combine or runner_config.no_combine_keep_router_weight
    ), "Marlin MoE supports no_combine only with no_combine_keep_router_weight"

    if _use_sm70_nvfp4_decode(
        hidden_states,
        topk_output.topk_ids,
        topk_output.topk_weights,
        quant_info,
        runner_config,
    ):
        from sglang.kernels.ops.moe.sm70_nvfp4_moe_decode import (
            sm70_nvfp4_moe_decode,
        )

        dec_topk_ids = (
            quant_info.expert_map[topk_output.topk_ids]
            if quant_info.expert_map is not None
            else topk_output.topk_ids
        )
        return StandardCombineInput(
            hidden_states=sm70_nvfp4_moe_decode(
                hidden_states,
                quant_info.w13_qweight,
                quant_info.w2_qweight,
                quant_info.w13_scales,
                quant_info.w2_scales,
                quant_info.w13_global_scale,
                quant_info.w2_global_scale,
                dec_topk_ids,
                topk_output.topk_weights,
            )
        )

    if _use_sm70_nvfp4_prefill(hidden_states, quant_info, runner_config):
        from sglang.kernels.ops.moe.sm70_nvfp4_moe_prefill import (
            sm70_nvfp4_moe_prefill,
            sm70_nvfp4_moe_prefill_supported,
        )

        if sm70_nvfp4_moe_prefill_supported(
            hidden_states,
            quant_info.w13_qweight,
            quant_info.w2_qweight,
            quant_info.w13_scales,
            quant_info.w2_scales,
            quant_info.w13_global_scale,
            quant_info.w2_global_scale,
            topk_output.topk_ids,
            topk_output.topk_weights,
        ):
            is_ep = (
                runner_config.num_experts != runner_config.num_local_experts
                or quant_info.expert_map is not None
            )
            pf_topk_ids = (
                quant_info.expert_map[topk_output.topk_ids]
                if quant_info.expert_map is not None
                else topk_output.topk_ids
            )
            return StandardCombineInput(
                hidden_states=sm70_nvfp4_moe_prefill(
                    hidden_states,
                    quant_info.w13_qweight,
                    quant_info.w2_qweight,
                    quant_info.w13_scales,
                    quant_info.w2_scales,
                    quant_info.w13_global_scale,
                    quant_info.w2_global_scale,
                    pf_topk_ids,
                    topk_output.topk_weights,
                    is_ep=is_ep,
                )
            )

    # Use a per-call workspace so captured graphs cannot alias Marlin's
    # inter-block reduction locks and deadlock during capture.
    workspace = marlin_make_workspace(hidden_states.device, max_blocks_per_sm=4)

    marlin_hidden_states = hidden_states
    # Avoid aliasing the MoE input buffer until Marlin output semantics are
    # fully validated across shared-expert and overlap paths.
    marlin_inplace = False
    if (
        quant_info.weight_bits == 4
        and quant_info.w13_qzeros is None
        and quant_info.w2_qzeros is None
        and quant_info.w13_scales.dtype == torch.float8_e8m0fnu
        and quant_info.w2_scales.dtype == torch.float8_e8m0fnu
        and hidden_states.dtype == torch.float16
    ):
        # MXFP4(E8M0) Marlin kernels are only numerically valid on the bf16
        # activation path. The fp16 + E8M0 path is intentionally not generated
        # in sgl-kernel, so upcast activations here and cast the result back.
        marlin_hidden_states = hidden_states.to(torch.bfloat16)
        marlin_inplace = False

    output = fused_marlin_moe(
        hidden_states=marlin_hidden_states,
        w1=quant_info.w13_qweight,
        w2=quant_info.w2_qweight,
        w1_scale=quant_info.w13_scales,
        w2_scale=quant_info.w2_scales,
        gating_output=topk_output.router_logits,
        topk_weights=topk_output.topk_weights,
        topk_ids=topk_output.topk_ids,
        global_num_experts=quant_info.global_num_experts,
        expert_map=quant_info.expert_map,
        g_idx1=quant_info.w13_g_idx,
        g_idx2=quant_info.w2_g_idx,
        sort_indices1=quant_info.w13_g_idx_sort_indices,
        sort_indices2=quant_info.w2_g_idx_sort_indices,
        w1_zeros=quant_info.w13_qzeros,
        w2_zeros=quant_info.w2_qzeros,
        w1_global_scale=quant_info.w13_global_scale,
        w2_global_scale=quant_info.w2_global_scale,
        w1_bias=quant_info.w13_bias,
        w2_bias=quant_info.w2_bias,
        workspace=workspace,
        num_bits=quant_info.weight_bits,
        is_k_full=quant_info.is_k_full,
        inplace=marlin_inplace,
        routed_scaling_factor=runner_config.routed_scaling_factor,
        clamp_limit=(
            runner_config.gemm1_clamp_limit
            if runner_config.gemm1_alpha is not None
            else runner_config.swiglu_limit
        ),
        gemm1_alpha=runner_config.gemm1_alpha,
        activation=runner_config.activation,
        is_gated=runner_config.is_gated,
        no_combine=runner_config.no_combine,
    ).to(hidden_states.dtype)

    return StandardCombineInput(
        hidden_states=output,
    )


# ===== TO BE REFACTORED ====
from sglang.srt.lora.marlin_lora_temp import sgl_backend  # noqa: E402,F401

# ===== END TO BE REFACTORED ====
