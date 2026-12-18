"""Native SM70 (V100) CUDA GDN packed decode and MTP target-verify kernels.

From the sglang-V100 fork: one warp per CTA owns a value-row tile and all 128
key columns of one value head. Packed decode fuses QKV extraction, L2 norm,
gating and the recurrent update; target verify walks a request's draft chain
and caches each step's FP16 state for speculative rollback. Inputs outside the
covered layouts fall back to the Triton kernels.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.gemm.sm70_dense_gemv import is_sm70
from sglang.srt.environ import envs

_HEAD_DIM = 128


def _enabled_on(tensor: torch.Tensor) -> bool:
    return (
        envs.SGLANG_SM70_CUDA_GDN_DECODE.get()
        and tensor.is_cuda
        and is_sm70(tensor.device)
    )


def _aligned_fp16_8(t: torch.Tensor) -> bool:
    """Match TensorMatcher.ensure_alignment(8) for an FP16 tensor."""
    if t.data_ptr() % 8 != 0:
        return False
    return all(
        t.shape[i] == 1 or (t.stride(i) * 2) % 8 == 0 for i in range(t.ndim - 1)
    )


def _same_device(tensors) -> bool:
    device = tensors[0].device
    return all(t.device == device for t in tensors)


@cache_once
def _module():
    return load_jit(
        "sm70_gdn_decode",
        cuda_files=["attention/sm70_gdn_decode.cuh"],
        cuda_wrappers=[
            ("packed_decode", "sglang::sm70_gdn_decode::packed_decode"),
            ("verify", "sglang::sm70_gdn_decode::verify"),
        ],
    )


def can_packed_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
) -> bool:
    if not _enabled_on(mixed_qkv):
        return False
    if (
        mixed_qkv.ndim != 2
        or not (1 <= mixed_qkv.shape[0] <= 8)
        or mixed_qkv.dtype != torch.float16
        or a.dtype != torch.float16
        or b.dtype != torch.float16
        or initial_state.dtype != torch.float16
        or out.dtype != torch.float16
        or A_log.dtype not in (torch.float32, torch.float16)
        or dt_bias.dtype not in (torch.float32, torch.float16)
        or ssm_state_indices.dtype not in (torch.int32, torch.int64)
        or initial_state.ndim != 4
        or initial_state.shape[2] != _HEAD_DIM
        or initial_state.shape[3] != _HEAD_DIM
        or initial_state.stride(-1) != 1
        or initial_state.stride(-2) != _HEAD_DIM
        or initial_state.stride(-3) != _HEAD_DIM * _HEAD_DIM
        or not out.is_contiguous()
        or mixed_qkv.stride(-1) != 1
        or a.ndim != 2
        or b.ndim != 2
        or a.stride(-1) != 1
        or b.stride(-1) != 1
    ):
        return False
    if not _same_device(
        (mixed_qkv, a, b, A_log, dt_bias, initial_state, out, ssm_state_indices)
    ):
        return False

    batch = mixed_qkv.shape[0]
    hv = initial_state.shape[1]
    qkv_dim = mixed_qkv.shape[1]
    if (
        a.shape != (batch, hv)
        or b.shape != (batch, hv)
        or A_log.shape != (hv,)
        or dt_bias.shape != (hv,)
        or A_log.stride(0) != 1
        or dt_bias.stride(0) != 1
        or ssm_state_indices.shape != (batch,)
        or ssm_state_indices.stride(0) != 1
        or out.shape != (batch, 1, hv, _HEAD_DIM)
        or qkv_dim <= hv * _HEAD_DIM
        or (qkv_dim - hv * _HEAD_DIM) % 256 != 0
    ):
        return False
    h = (qkv_dim - hv * _HEAD_DIM) // 256
    if h <= 0 or hv % h != 0:
        return False
    return _aligned_fp16_8(mixed_qkv) and _aligned_fp16_8(initial_state)


def packed_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    hv = initial_state.shape[1]
    h = (mixed_qkv.shape[1] - hv * _HEAD_DIM) // 256
    _module().packed_decode(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        initial_state,
        out,
        ssm_state_indices,
        float(scale),
        int(h),
        int(hv),
        bool(use_qk_l2norm_in_kernel),
    )
    return out, initial_state


def _ab_supported(t: torch.Tensor, tokens: int, hv: int) -> bool:
    if t.ndim == 2:
        return t.shape == (tokens, hv) and t.stride(-1) == 1
    if t.ndim == 3:
        return t.shape == (1, tokens, hv) and t.stride(-1) == 1
    return False


def can_verify(
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    intermediate_states_buffer: Optional[torch.Tensor],
    intermediate_state_indices: Optional[torch.Tensor],
    is_kda: bool,
    retrieve_parent_token: Optional[torch.Tensor],
    *,
    cu_seqlens: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = None,
    cache_ring: bool = False,
    match_cutedsl_decode: bool = False,
) -> bool:
    if not _enabled_on(q):
        return False
    if (
        is_kda
        or retrieve_parent_token is not None
        or lower_bound is not None
        or cache_ring
        or match_cutedsl_decode
        or initial_state_source is None
        or initial_state_indices is None
    ):
        return False
    if (
        q.ndim != 4
        or k.ndim != 4
        or v.ndim != 4
        or q.shape[0] != 1
        or k.shape[0] != 1
        or v.shape[0] != 1
        or q.shape[-1] != _HEAD_DIM
        or k.shape[-1] != _HEAD_DIM
        or v.shape[-1] != _HEAD_DIM
        or q.dtype != torch.float16
        or k.dtype != torch.float16
        or v.dtype != torch.float16
        or a.dtype != torch.float16
        or b.dtype != torch.float16
        or initial_state_source.dtype != torch.float16
        or A_log.dtype not in (torch.float32, torch.float16)
        or dt_bias.dtype not in (torch.float32, torch.float16)
        or initial_state_indices.dtype not in (torch.int32, torch.int64)
        or q.stride(-1) != 1
        or k.stride(-1) != 1
        or v.stride(-1) != 1
        or initial_state_source.ndim != 4
        or initial_state_source.stride(-1) != 1
        or initial_state_source.stride(-2) != _HEAD_DIM
        or initial_state_source.stride(-3) != _HEAD_DIM * _HEAD_DIM
    ):
        return False
    if q.shape[1] != k.shape[1] or q.shape[1] != v.shape[1]:
        return False
    if q.shape[2] != k.shape[2]:
        return False
    tokens = q.shape[1]
    h = q.shape[2]
    hv = v.shape[2]
    if h <= 0 or hv % h != 0:
        return False
    if (
        (h != 1 and q.stride(-2) != _HEAD_DIM)
        or (h != 1 and k.stride(-2) != _HEAD_DIM)
        or (hv != 1 and v.stride(-2) != _HEAD_DIM)
    ):
        return False
    if not (_ab_supported(a, tokens, hv) and _ab_supported(b, tokens, hv)):
        return False
    if (
        A_log.shape != (hv,)
        or dt_bias.shape != (hv,)
        or A_log.stride(0) != 1
        or dt_bias.stride(0) != 1
        or initial_state_source.shape[-3:] != (hv, _HEAD_DIM, _HEAD_DIM)
    ):
        return False

    if cu_seqlens is None:
        n = 1
    else:
        if (
            cu_seqlens.ndim != 1
            or cu_seqlens.shape[0] < 2
            or cu_seqlens.stride(0) != 1
            or cu_seqlens.dtype not in (torch.int32, torch.int64)
        ):
            return False
        n = cu_seqlens.shape[0] - 1
    if (
        n <= 0
        or initial_state_indices.shape != (n,)
        or initial_state_indices.stride(0) != 1
    ):
        return False
    if not _same_device(
        (
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            initial_state_source,
            initial_state_indices,
        )
    ):
        return False
    if cu_seqlens is not None and cu_seqlens.device != q.device:
        return False
    if not (
        _aligned_fp16_8(q)
        and _aligned_fp16_8(k)
        and _aligned_fp16_8(initial_state_source)
    ):
        return False

    if intermediate_states_buffer is not None:
        inter = intermediate_states_buffer
        if (
            inter.dtype != torch.float16
            or inter.ndim != 5
            or inter.shape[-3:] != (hv, _HEAD_DIM, _HEAD_DIM)
            or inter.stride(-1) != 1
            or inter.stride(-2) != _HEAD_DIM
            or inter.stride(-3) != _HEAD_DIM * _HEAD_DIM
            or intermediate_state_indices is None
            or intermediate_state_indices.shape != (n,)
            or intermediate_state_indices.dtype != initial_state_indices.dtype
            or intermediate_state_indices.stride(0) != 1
            or inter.device != q.device
            or intermediate_state_indices.device != q.device
            or not _aligned_fp16_8(inter)
        ):
            return False
    elif intermediate_state_indices is not None:
        return False
    return True


def verify(
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    softplus_beta: float,
    softplus_threshold: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    disable_state_update: bool = False,
    intermediate_states_buffer: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    batch, tokens, h, k_dim = k.shape
    hv = v.shape[2]
    n = batch if cu_seqlens is None else len(cu_seqlens) - 1
    if scale is None:
        scale = k_dim**-0.5
    out = q.new_empty(v.shape)
    quantize_each_step = intermediate_states_buffer is not None and (
        initial_state_source.dtype in (torch.float16, torch.bfloat16)
    )
    _module().verify(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        initial_state_source,
        initial_state_indices,
        cu_seqlens,
        intermediate_states_buffer,
        intermediate_state_indices,
        out,
        float(scale),
        float(softplus_beta),
        float(softplus_threshold),
        int(n),
        int(tokens),
        int(h),
        int(hv),
        bool(use_qk_l2norm_in_kernel),
        bool(disable_state_update),
        bool(quantize_each_step),
    )
    return out
