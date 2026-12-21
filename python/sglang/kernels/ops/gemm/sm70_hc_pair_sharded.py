"""Two-way pair-sharded FP16 HC mix for SM70 four-rank rings.

Each pair of adjacent TP ranks owns half of the four hyper-connection streams:
the rank with pair-position 0 keeps streams 0-1 and the rank with position 1
keeps streams 2-3. The HC mix down/up weights are stored as half slices
[lowrank, 2H] / [2H, lowrank], halving their VRAM and HBM reads per rank.

Decode/verify rows use local partial kernels plus one packed TP all-reduce per
projection (two slot halves keep the two rank pairs separate). Large prefill
batches gather the partner half over neighbor CUDA IPC into a shared
full-weight scratch and reuse the existing full-weight mix kernels.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.gemm.sm70_dense_gemv import is_aligned_fp16, is_sm70
from sglang.srt.environ import envs

HC_COUNT = 4
HIDDEN_SIZE = 2560
LOWRANK = 320
ROW_SIZE = HC_COUNT * HIDDEN_SIZE
HALF_ROW = (HC_COUNT // 2) * HIDDEN_SIZE
MAX_ROWS = 8
MAX_SHARDED_ROWS = 256

_IPC_MANAGER = None
_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


@cache_once
def _module():
    return load_jit(
        "sm70_hc_pair_sharded",
        cuda_files=["elementwise/sm70_hc_pair_sharded.cuh"],
        cuda_wrappers=[
            ("down_partial", "sglang::sm70_hc_pair_sharded::down_partial"),
            ("post", "sglang::sm70_hc_pair_sharded::post"),
            ("up_partial", "sglang::sm70_hc_pair_sharded::up_partial"),
            ("gather_weights", "sglang::sm70_hc_pair_sharded::gather_weights"),
        ],
        extra_cuda_cflags=["--fmad=false"],
    )


def _ipc_manager():
    global _IPC_MANAGER
    if _IPC_MANAGER is None:
        from sglang.kernels.ops.communication.all_reduce import IPCManager

        _IPC_MANAGER = IPCManager()
    return _IPC_MANAGER


def mix_supported(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    inject: torch.Tensor,
) -> bool:
    return (
        envs.SGLANG_SM70_PAIR_SHARDED_HC.get()
        and envs.SGLANG_SM70_QWEN_FUSIONS.get()
        and x.is_cuda
        and x.ndim == 2
        and x.shape[0] >= 1
        and x.shape[1] == ROW_SIZE
        and tuple(w_down.shape) == (LOWRANK, HALF_ROW)
        and tuple(w_up.shape) == (HALF_ROW, LOWRANK)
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


def preinit_scratch(device: torch.device) -> None:
    """Allocate the shared full-weight scratch outside CUDA graph capture."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SCRATCH:
        _SCRATCH[idx] = (
            torch.empty((LOWRANK, ROW_SIZE), dtype=torch.float16, device=device),
            torch.empty((ROW_SIZE, LOWRANK), dtype=torch.float16, device=device),
        )


def shard_weights(
    w_down_full: torch.Tensor,
    w_up_full: torch.Tensor,
    group,
    rank_in_group: int,
    order: tuple[int, ...],
):
    """Slice local half weights and open the partner's IPC pointers."""
    from sglang.srt.distributed.device_communicators.ring4_utils import ring4_partners

    if tuple(w_down_full.shape) != (LOWRANK, ROW_SIZE):
        raise ValueError(f"Unexpected HC down weight shape: {tuple(w_down_full.shape)}")
    if tuple(w_up_full.shape) != (ROW_SIZE, LOWRANK):
        raise ValueError(f"Unexpected HC up weight shape: {tuple(w_up_full.shape)}")
    position = order.index(rank_in_group)
    side = position % 2
    partner = ring4_partners(rank_in_group, order)[0]
    c0 = side * HALF_ROW
    c1 = c0 + HALF_ROW
    half_down = w_down_full[:, c0:c1].contiguous()
    half_up = w_up_full[c0:c1, :].contiguous()

    ipc = _ipc_manager()
    with torch.cuda.device(w_down_full.device):
        handles = ipc.batch_get_handles(
            [half_down.data_ptr(), half_up.data_ptr()]
        )
    local = [[list(handle), int(offset)] for handle, offset in handles]
    gathered = group.all_gather_object(local)
    partner_handles = gathered[partner]
    with torch.cuda.device(w_down_full.device):
        opened = ipc.batch_open_handles(partner_handles)
    return (
        half_down,
        half_up,
        int(opened[0]),
        int(opened[1]),
        side,
        position // 2,
    )


def _pair_all_reduce(t: torch.Tensor, group, pair_idx: int) -> torch.Tensor:
    packed = torch.zeros((2, *t.shape), dtype=t.dtype, device=t.device)
    packed[pair_idx].copy_(t)
    reduced = group.all_reduce(packed)
    return reduced[pair_idx].contiguous()


def pair_mix(
    x_norm: torch.Tensor,
    w_down_half: torch.Tensor,
    w_up_half: torch.Tensor,
    inject: torch.Tensor,
    peer_down_ptr: int,
    peer_up_ptr: int,
    side: int,
    pair_idx: int,
    group,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    rows = x_norm.shape[0]
    device = x_norm.device
    if rows <= MAX_ROWS:
        module = _module()
        down_partial = torch.empty((rows, LOWRANK), dtype=torch.float16, device=device)
        module.down_partial(x_norm, w_down_half, down_partial, side)
        down_sum = _pair_all_reduce(down_partial, group, pair_idx)
        down_silu = torch.empty_like(down_partial)
        partials = torch.empty((rows, 8, 4), dtype=torch.float32, device=device)
        module.post(down_sum, x_norm, inject, down_silu, partials)
        up_partial = torch.empty(
            (rows, HIDDEN_SIZE), dtype=torch.float16, device=device
        )
        module.up_partial(down_silu, w_up_half, x_norm, up_partial, side)
        mixed = _pair_all_reduce(up_partial, group, pair_idx)
        return mixed, partials

    if rows <= MAX_SHARDED_ROWS:
        x_streams = x_norm.view(rows, HC_COUNT, HIDDEN_SIZE)
        x_local = x_streams[:, side * 2 : side * 2 + 2, :].reshape(
            rows, HALF_ROW
        ).contiguous()
        down_partial = F.linear(x_local, w_down_half)
        down_sum = _pair_all_reduce(down_partial, group, pair_idx)
        down_silu = F.silu(down_sum * 0.25)
        up_logits = F.linear(down_silu, w_up_half)
        gate = torch.sigmoid(up_logits.float())
        x_owned = x_streams[:, side * 2 : side * 2 + 2, :].float()
        contrib = (gate.view(rows, 2, HIDDEN_SIZE) * x_owned).sum(dim=1) * 0.25
        mixed = _pair_all_reduce(contrib.to(x_norm.dtype), group, pair_idx)
        return mixed, None

    scratch_down, scratch_up = _SCRATCH.get(
        device.index if device.index is not None else torch.cuda.current_device()
    ) or (None, None)
    if scratch_down is None:
        preinit_scratch(device)
        scratch_down, scratch_up = _SCRATCH[
            device.index if device.index is not None else torch.cuda.current_device()
        ]
    _module().gather_weights(
        w_down_half,
        w_up_half,
        scratch_down,
        scratch_up,
        peer_down_ptr,
        peer_up_ptr,
        side,
    )
    from sglang.kernels.ops.gemm.sm70_hc_mix import hc_mix_gemm

    return hc_mix_gemm(x_norm, scratch_down, scratch_up), None
