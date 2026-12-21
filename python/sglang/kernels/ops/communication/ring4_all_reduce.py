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
):
    if not 1 <= num_blocks <= 16:
        raise ValueError("Ring4 needs between one and sixteen blocks")
    if register_tiles not in (0, 1, 2, 3, 4):
        raise ValueError("Ring4 register tiles must be between zero and four")
    return load_jit(
        "ring4_all_reduce",
        str(num_blocks),
        str(register_tiles),
        str(int(optimize_sync)),
        str(int(tagged_packets)),
        str(int(bidirectional)),
        cuda_files=["distributed/ring4_all_reduce.cuh"],
        cuda_wrappers=[
            (
                "all_reduce",
                f"Ring4AllReduceKernel<{num_blocks}, {register_tiles}, "
                f"{str(optimize_sync).lower()}, {str(tagged_packets).lower()}, "
                f"{str(bidirectional).lower()}>::run",
            )
        ],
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
) -> torch.Tensor:
    """Sum four FP16 inputs using only the two supplied NVLink neighbor mappings.

    Input must be contiguous, 16-byte aligned, nonempty, and no larger than
    max_bytes. Both neighbor mappings must reference workspaces of the same
    capacity and launch geometry. The output has the input's shape and dtype.
    Register caching only changes per-thread storage, never CTA ownership.
    Bidirectional mode reverses the pair-sum order on odd CTAs on every rank.
    Workspace layout and counter width must match tagged_packets on all ranks.
    """
    if output is None:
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
        num_blocks, register_tiles, optimize_sync, tagged_packets, bidirectional
    ).all_reduce(
        input.view(-1),
        output.view(-1),
        local_workspace,
        first_peer_workspace,
        second_peer_workspace,
        max_bytes,
    )
    return output
