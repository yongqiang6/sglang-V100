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


def use_replay_ssm_for_verify(
    ssm_states: Optional[torch.Tensor],
    inter_ssm: Optional[torch.Tensor],
    *,
    disable_state_update: bool = True,
    T_step: Optional[int] = None,
) -> bool:
    if (
        not disable_state_update
        or not envs.SGLANG_SM70_GDN_REPLAY_SSM.get()
        or ssm_states is None
        or inter_ssm is None
    ):
        return False
    if (
        not _enabled_on(ssm_states)
        or inter_ssm.device != ssm_states.device
        or ssm_states.dtype != torch.float16
        or ssm_states.ndim != 4
        or ssm_states.shape[-2:] != (128, 128)
        or ssm_states.stride(-1) != 1
        or ssm_states.stride(-2) != 128
        or ssm_states.stride(-3) != 128 * 128
        or inter_ssm.dtype != torch.float16
        or inter_ssm.ndim != 5
        or not (1 <= inter_ssm.shape[1] <= 4)
        or inter_ssm.shape[-2:] != (128, 128)
        or inter_ssm.shape[2] != ssm_states.shape[1]
        or inter_ssm.stride(-1) != 1
        or inter_ssm.stride(-2) != 128
        or inter_ssm.stride(-3) != 128 * 128
        or inter_ssm.data_ptr() % 16 != 0
        or (inter_ssm.stride(0) * 2) % 16 != 0
        or (inter_ssm.stride(1) * 2) % 16 != 0
    ):
        return False
    if T_step is not None and not (1 <= T_step <= 4):
        return False
    return True


@cache_once
def _module():
    return load_jit(
        "sm70_gdn_decode",
        cuda_files=["attention/sm70_gdn_decode.cuh"],
        cuda_wrappers=[
            ("packed_decode", "sglang::sm70_gdn_decode::packed_decode"),
            ("verify", "sglang::sm70_gdn_decode::verify"),
            ("verify_conv_mw", "sglang::sm70_gdn_decode::verify_conv_mw"),
            (
                "mamba_state_replay_commit_all",
                "sglang::sm70_gdn_decode::mamba_state_replay_commit_all",
            ),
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
        or initial_state_indices.ndim != 1
        or initial_state_indices.shape[0] < n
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
            or intermediate_state_indices.ndim != 1
            or intermediate_state_indices.shape[0] < n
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
    h0_indices = (
        initial_state_indices
        if initial_state_indices.shape[0] == n
        else initial_state_indices[:n]
    )
    inter_indices = (
        None
        if intermediate_state_indices is None
        else (
            intermediate_state_indices
            if intermediate_state_indices.shape[0] == n
            else intermediate_state_indices[:n]
        )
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
        h0_indices,
        cu_seqlens,
        intermediate_states_buffer,
        inter_indices,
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
        use_replay_ssm_for_verify(
            initial_state_source,
            intermediate_states_buffer,
            disable_state_update=disable_state_update,
        ),
    )
    return out


def can_verify_conv_mw(
    raw_qkv: torch.Tensor,
    conv_states: Optional[torch.Tensor],
    conv_w: Optional[torch.Tensor],
    conv_bias: Optional[torch.Tensor],
    inter_conv_window: Optional[torch.Tensor],
    activation: object,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    inter_ssm: Optional[torch.Tensor],
    inter_indices: Optional[torch.Tensor],
    H: int,
    HV: int,
    N: int,
    T_step: int,
) -> bool:
    if not (
        _enabled_on(raw_qkv)
        and envs.SGLANG_SM70_GDN_VERIFY_CONV_MW.get()
        and 1 <= N <= 4
        and 1 <= T_step <= 4
        and H > 0
        and HV > 0
        and HV % H == 0
        and activation in (None, False, True, "silu", "swish")
    ):
        return False
    dim = (2 * H + HV) * 128
    if (
        raw_qkv.ndim != 2
        or raw_qkv.shape[0] != N * T_step
        or raw_qkv.shape[1] != dim
        or raw_qkv.dtype != torch.float16
        or raw_qkv.stride(-1) != 1
        or conv_states is None
        or conv_states.dtype != torch.float16
        or conv_states.ndim != 3
        or conv_states.shape[1] != dim
        or conv_states.shape[2] != 3
        or conv_w is None
        or conv_w.dtype != torch.float16
        or not conv_w.is_contiguous()
        or conv_w.shape != (dim, 4)
        or (conv_w.data_ptr() & 7) != 0
        or (
            conv_bias is not None
            and (
                conv_bias.dtype != torch.float16
                or not conv_bias.is_contiguous()
                or conv_bias.shape != (dim,)
            )
        )
        or inter_conv_window is None
        or inter_conv_window.dtype != torch.float16
        or inter_conv_window.ndim != 4
        or inter_conv_window.shape[1] < T_step
        or inter_conv_window.shape[2] != dim
        or inter_conv_window.shape[3] != 3
        or a.dtype != torch.float16
        or b.dtype != torch.float16
        or not _ab_supported(a, N * T_step, HV)
        or not _ab_supported(b, N * T_step, HV)
        or A_log.dtype not in (torch.float32, torch.float16)
        or dt_bias.dtype not in (torch.float32, torch.float16)
        or A_log.shape != (HV,)
        or dt_bias.shape != (HV,)
        or A_log.stride(0) != 1
        or dt_bias.stride(0) != 1
        or ssm_states.dtype != torch.float16
        or ssm_states.ndim != 4
        or ssm_states.shape[1] != HV
        or ssm_states.shape[2] != 128
        or ssm_states.shape[3] != 128
        or ssm_states.stride(-1) != 1
        or ssm_states.stride(-2) != 128
        or ssm_states.stride(-3) != 16384
        or cache_indices.dtype not in (torch.int32, torch.int64)
        or cache_indices.ndim != 1
        or cache_indices.shape[0] < N
        or cache_indices.stride(0) != 1
        or inter_ssm is None
        or inter_ssm.dtype != torch.float16
        or inter_ssm.ndim != 5
        or inter_ssm.shape[1] < T_step
        or inter_ssm.shape[2] != HV
        or inter_ssm.shape[3] != 128
        or inter_ssm.shape[4] != 128
        or inter_ssm.stride(-1) != 1
        or inter_ssm.stride(-2) != 128
        or inter_ssm.stride(-3) != 16384
        or inter_ssm.shape[0] != inter_conv_window.shape[0]
        or inter_ssm.shape[1] != inter_conv_window.shape[1]
        or inter_indices is None
        or inter_indices.dtype != cache_indices.dtype
        or inter_indices.ndim != 1
        or inter_indices.shape[0] < N
        or inter_indices.stride(0) != 1
    ):
        return False
    tensors = [raw_qkv, conv_states, conv_w, inter_conv_window, a, b,
               A_log, dt_bias, ssm_states, cache_indices, inter_ssm, inter_indices]
    if conv_bias is not None:
        tensors.append(conv_bias)
    return _same_device(tensors)


def verify_conv_mw(
    raw_qkv: torch.Tensor,
    conv_states: torch.Tensor,
    conv_w: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    inter_conv_window: torch.Tensor,
    activation: object,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    inter_ssm: torch.Tensor,
    inter_indices: torch.Tensor,
    *,
    scale: float,
    softplus_beta: float,
    softplus_threshold: float,
    H: int,
    HV: int,
    N: int,
    T_step: int,
) -> torch.Tensor:
    out = torch.empty(
        (1, N * T_step, HV, 128), dtype=torch.float16, device=raw_qkv.device
    )
    use_silu = bool(activation is True or activation in ("silu", "swish"))
    h0_indices = cache_indices if cache_indices.shape[0] == N else cache_indices[:N]
    inter_idx = (
        inter_indices
        if inter_indices.shape[0] == N
        else inter_indices[:N]
    )
    _module().verify_conv_mw(
        raw_qkv,
        conv_states,
        conv_w,
        conv_bias,
        inter_conv_window,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        h0_indices,
        inter_ssm,
        inter_idx,
        out,
        float(scale),
        float(softplus_beta),
        float(softplus_threshold),
        int(N),
        int(T_step),
        int(H),
        int(HV),
        use_silu,
        use_replay_ssm_for_verify(
            ssm_states, inter_ssm, disable_state_update=True, T_step=T_step
        ),
    )
    return out


def mamba_state_replay_commit_all(
    ssm_dst: torch.Tensor,
    ssm_src: torch.Tensor,
    conv_dst: torch.Tensor,
    conv_src: torch.Tensor,
    state_indices: torch.Tensor,
    step_or_commit: torch.Tensor,
    track_indices: Optional[torch.Tensor] = None,
    track_step_or_pre: Optional[torch.Tensor] = None,
    *,
    mamba_track_interval: int = 0,
    from_commit_lens: bool = False,
    src_indices_raw: Optional[torch.Tensor] = None,
) -> bool:
    if not (
        envs.SGLANG_SM70_GDN_REPLAY_SSM.get()
        and envs.SGLANG_SM70_CUDA_GDN_DECODE.get()
        and ssm_dst.is_cuda
        and is_sm70(ssm_dst.device)
        and ssm_dst.dtype == torch.float16
        and ssm_src.dtype == torch.float16
        and conv_dst.dtype == torch.float16
        and conv_src.dtype == torch.float16
        and ssm_dst.ndim == 5
        and ssm_src.ndim == 6
        and conv_dst.ndim == 4
        and conv_src.ndim == 5
        and ssm_dst.shape[-2:] == (128, 128)
        and ssm_src.shape[-2:] == (128, 128)
        and ssm_dst.shape[0] == ssm_src.shape[0]
        and conv_dst.shape[0] == ssm_dst.shape[0]
        and conv_src.shape[0] == ssm_dst.shape[0]
        and ssm_dst.shape[1] == conv_dst.shape[1]
        and ssm_src.shape[1] == conv_src.shape[1]
        and ssm_src.shape[2] == conv_src.shape[2]
        and ssm_dst.shape[2] == ssm_src.shape[3]
        and conv_dst.shape[2:] == conv_src.shape[3:]
        and 1 <= ssm_src.shape[2] <= 4
        and conv_dst.shape[2] > 0
        and conv_dst.shape[3] > 0
        and ssm_dst.stride(-1) == 1
        and ssm_dst.stride(-2) == 128
        and ssm_dst.stride(-3) == 16384
        and ssm_src.stride(-1) == 1
        and ssm_src.stride(-2) == 128
        and ssm_src.stride(-3) == 16384
        and conv_dst.stride(2) == conv_dst.shape[3]
        and conv_dst.stride(3) == 1
        and ssm_dst.data_ptr() % 16 == 0
        and ssm_src.data_ptr() % 16 == 0
        and all((ssm_dst.stride(i) * 2) % 16 == 0 for i in range(ssm_dst.ndim - 1))
        and all((ssm_src.stride(i) * 2) % 16 == 0 for i in range(ssm_src.ndim - 1))
        and state_indices.ndim == 1
        and step_or_commit.ndim == 1
        and state_indices.dtype in (torch.int32, torch.int64)
        and step_or_commit.dtype in (torch.int32, torch.int64)
        and state_indices.stride(0) == 1
        and step_or_commit.stride(0) == 1
    ):
        return False
    total_requests = step_or_commit.shape[0]
    if total_requests == 0:
        return True
    if state_indices.shape[0] < total_requests:
        return False
    tensors = [ssm_dst, ssm_src, conv_dst, conv_src, state_indices, step_or_commit]
    if (track_indices is None) != (track_step_or_pre is None):
        return False
    if track_indices is not None:
        if (
            track_indices.ndim != 1
            or track_step_or_pre.ndim != 1
            or track_indices.shape[0] < total_requests
            or track_step_or_pre.shape[0] < total_requests
            or track_indices.stride(0) != 1
            or track_step_or_pre.stride(0) != 1
            or track_indices.dtype not in (torch.int32, torch.int64)
            or track_step_or_pre.dtype not in (torch.int32, torch.int64)
        ):
            return False
        tensors.extend((track_indices, track_step_or_pre))
    if src_indices_raw is not None:
        if (
            src_indices_raw.ndim != 1
            or src_indices_raw.shape[0] < total_requests
            or src_indices_raw.stride(0) != 1
            or src_indices_raw.dtype not in (torch.int32, torch.int64)
        ):
            return False
        tensors.append(src_indices_raw)
    if not _same_device(tensors):
        return False

    def _trim(t):
        return t if t.shape[0] == total_requests else t[:total_requests]

    _module().mamba_state_replay_commit_all(
        ssm_dst,
        ssm_src,
        conv_dst,
        conv_src,
        _trim(state_indices),
        _trim(step_or_commit),
        _trim(track_indices) if track_indices is not None else None,
        _trim(track_step_or_pre) if track_step_or_pre is not None else None,
        _trim(src_indices_raw) if src_indices_raw is not None else None,
        int(mamba_track_interval),
        bool(from_commit_lens),
    )
    return True
