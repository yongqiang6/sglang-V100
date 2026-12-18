"""Stream-sharded SM70 HC mix over the four-rank TP all-reduce.

Each rank computes one stream's down/up partial and the ring all-reduce sums
the four streams. The residual stays replicated across TP ranks; only the mix
projections are sharded, so the model's residual and combine paths are
unchanged.
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.gemm.sm70_dense_gemv import is_aligned_fp16, is_sm70
from sglang.srt.environ import envs

HC_COUNT = 4
HIDDEN_SIZE = 2560
LOWRANK = 320
ROW_SIZE = HC_COUNT * HIDDEN_SIZE
MAX_ROWS = 8


def mix_supported(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    inject: torch.Tensor,
) -> bool:
    return (
        envs.SGLANG_SM70_SHARDED_HC.get()
        and envs.SGLANG_SM70_QWEN_FUSIONS.get()
        and x.is_cuda
        and x.ndim == 2
        and 1 <= x.shape[0] <= MAX_ROWS
        and x.shape[1] == ROW_SIZE
        and tuple(w_down.shape) == (LOWRANK, ROW_SIZE)
        and tuple(w_up.shape) == (ROW_SIZE, LOWRANK)
        and tuple(inject.shape) == (HC_COUNT, ROW_SIZE)
        and x.dtype == torch.float16
        and w_down.dtype == torch.float16
        and w_up.dtype == torch.float16
        and inject.dtype == torch.float16
        and w_down.device == x.device
        and w_up.device == x.device
        and inject.device == x.device
        and is_aligned_fp16(x, w_down, w_up, inject)
        and is_sm70(x.device)
    )


@cache_once
def _module():
    return load_jit(
        "sm70_hc_sharded",
        cuda_files=["elementwise/sm70_hc_sharded.cuh"],
        cuda_wrappers=[
            ("down_partial", "sglang::sm70_hc_sharded::down_partial"),
            ("post", "sglang::sm70_hc_sharded::post"),
            ("up_partial", "sglang::sm70_hc_sharded::up_partial"),
        ],
        extra_cuda_cflags=["--fmad=false"],
    )


def sharded_mix(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    inject: torch.Tensor,
    rank: int,
    all_reduce,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(mixed, gate_partials)`` for one sharded HC mix.

    ``x`` is the full normalized residual [rows, 4 * HIDDEN_SIZE]; weights are
    the full replicated FP16 matrices; ``rank`` selects the stream slice.
    """
    rows = x.shape[0]
    module = _module()
    device = x.device
    down_partial = torch.empty(
        (rows, LOWRANK), dtype=torch.float16, device=device
    )
    module.down_partial(x, w_down, down_partial, rank)
    down_sum = all_reduce(down_partial)
    down_silu = torch.empty((rows, LOWRANK), dtype=torch.float16, device=device)
    partials = torch.empty((rows, 8, 4), dtype=torch.float32, device=device)
    module.post(down_sum, x, inject, down_silu, partials)
    up_partial = torch.empty(
        (rows, HIDDEN_SIZE), dtype=torch.float16, device=device
    )
    module.up_partial(down_silu, w_up, x, up_partial, rank)
    mixed = all_reduce(up_partial)
    return mixed, partials
