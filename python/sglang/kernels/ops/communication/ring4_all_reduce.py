"""Two-round FP16 all-reduce on a four-GPU cycle (CUDA SM70+).

Workspace ownership, IPC mapping and rank-to-neighbor selection belong to
``srt.distributed.device_communicators.ring4_all_reduce``. All calls sharing a
workspace must be ordered, including when switching captured graphs/streams.
"""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api


@cache_once
def get_ring4_all_reduce_module(
    num_blocks: int = 4,
    register_tiles: int = 0,
    optimize_sync: bool = True,
    tagged_packets: bool = False,
    bidirectional: bool = False,
    fuse_hc: bool = False,
):
    if not 1 <= num_blocks <= 16:
        raise ValueError("Ring4 needs between one and sixteen blocks")
    if register_tiles not in (0, 1, 2, 3, 4):
        raise ValueError("Ring4 register tiles must be between zero and four")
    kernel = (
        f"Ring4AllReduceKernel<{num_blocks}, {register_tiles}, "
        f"{str(optimize_sync).lower()}, {str(tagged_packets).lower()}, "
        f"{str(bidirectional).lower()}>"
    )
    if fuse_hc and tagged_packets:
        raise ValueError("Ring4 HC requires untagged packets")
    method = "run_hc" if fuse_hc else "run"
    return load_jit(
        "ring4_all_reduce",
        str(num_blocks),
        str(register_tiles),
        str(int(optimize_sync)),
        str(int(tagged_packets)),
        str(int(bidirectional)),
        method,
        cuda_files=["distributed/ring4_all_reduce.cuh"],
        cuda_wrappers=[("all_reduce", f"{kernel}::{method}")],
    )


def _ring4_register_tiles(nbytes: int, num_blocks: int) -> int:
    """Bound register lifetime to at most four 16-byte vectors per thread."""
    tile_bytes = num_blocks * 128 * 16
    if nbytes <= tile_bytes:
        return 1
    if nbytes <= 4 * tile_bytes:
        return 4
    return 0


@debug_kernel_api
def ring4_all_reduce(
    input: torch.Tensor,
    local_workspace: int,
    first_peer_workspace: int,
    second_peer_workspace: int,
    max_bytes: int,
    num_blocks: int = 4,
    use_register_cache: bool = True,
    optimize_sync: bool = True,
    tagged_packets: bool = False,
    *,
    output: torch.Tensor | None = None,
    register_tiles: int | None = None,
    bidirectional: bool = False,
    hc: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Sum four FP16 inputs using only the two supplied NVLink neighbor mappings.

    Input must be contiguous, 16-byte aligned, nonempty, and no larger than
    max_bytes. Both neighbor mappings must reference workspaces of the same
    capacity and launch geometry. With hc=(residual, gate_partials), return
    four updated FP16 residual streams in place of the narrow TP sum.
    Register caching only changes per-thread storage, never CTA ownership.
    Bidirectional mode reverses the pair-sum order on odd CTAs on every rank.
    Workspace layout and counter width must match tagged_packets on all ranks.
    """
    if hc is not None:
        if output is not None:
            raise ValueError("Ring4 HC allocates a widened output")
        output = torch.empty_like(hc[0])
    elif output is None:
        output = torch.empty_like(input)
    elif output.shape != input.shape or not output.is_contiguous():
        raise ValueError("Ring4 output must be contiguous and match input shape")
    if not use_register_cache:
        register_tiles = 0
    elif register_tiles is None:
        register_tiles = _ring4_register_tiles(
            input.numel() * input.element_size(), num_blocks
        )
    get_ring4_all_reduce_module(
        num_blocks,
        register_tiles,
        optimize_sync,
        tagged_packets,
        bidirectional,
        hc is not None,
    ).all_reduce(
        input if hc is not None else input.view(-1),
        output if hc is not None else output.view(-1),
        local_workspace,
        first_peer_workspace,
        second_peer_workspace,
        max_bytes,
        *(hc or ()),
    )
    return output
