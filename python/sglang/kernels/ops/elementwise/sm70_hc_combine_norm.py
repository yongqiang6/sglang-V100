"""Fuse SM70 HC gate/combine with the following grouped Gemma RMSNorm."""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.gemm.sm70_dense_gemv import is_aligned_fp16, is_sm70
from sglang.srt.environ import envs


def supported(layer, y, residuals, norm) -> bool:
    if not envs.SGLANG_SM70_HC_COMBINE_NORM.get():
        return False
    h = layer.hidden_size
    if (
        layer.hc_count != 4
        or h not in (2560, 2048)
        or norm.group_size != h
        or y.ndim != 2
        or not (1 <= y.shape[0] <= 128)
        or y.shape[1] != h
        or len(residuals) not in (2, 3)
        or not y.is_cuda
        or y.dtype != torch.float16
        or not is_sm70(y.device)
    ):
        return False
    r, n = residuals[:2]
    w = layer.block_inject_weight.weight
    gamma = norm.weight
    if (
        r.shape != (y.shape[0], 4 * h)
        or n.shape != r.shape
        or w.shape != (4, 4 * h)
        or gamma.shape != (4 * h,)
        or r.device != y.device
        or n.device != y.device
        or w.device != y.device
        or gamma.device != y.device
        or not is_aligned_fp16(y, r, n, w, gamma)
    ):
        return False
    if len(residuals) == 3:
        partials = residuals[2]
        if (
            partials.shape != (y.shape[0], 8, 4)
            or partials.dtype != torch.float32
            or partials.device != y.device
            or not partials.is_contiguous()
        ):
            return False
    return True


@cache_once
def _module():
    return load_jit(
        "sm70_hc_combine_norm",
        cuda_files=["elementwise/sm70_hc_combine_norm.cuh"],
        cuda_wrappers=[("run", "sglang::sm70_hc_combine_norm::run")],
    )


def combine_norm(layer, y, residuals, norm):
    r, n = residuals[:2]
    precomputed = len(residuals) == 3
    partials = (
        residuals[2]
        if precomputed
        else torch.empty((y.shape[0], 8, 4), dtype=torch.float32, device=y.device)
    )
    output = torch.empty_like(r)
    normalized = torch.empty_like(r)
    _module().run(
        y,
        r,
        n,
        layer.block_inject_weight.weight,
        norm.weight,
        partials,
        output,
        normalized,
        float(norm.variance_epsilon),
        precomputed,
    )
    return output, normalized
