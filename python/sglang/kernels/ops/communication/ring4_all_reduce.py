"""Two-round FP16 all-reduce on a four-GPU cycle (CUDA SM70+).

Workspace ownership, IPC mapping and rank-to-neighbor selection belong to
``srt.distributed.device_communicators.ring4_all_reduce``. All calls sharing a
workspace must be ordered, including when switching captured graphs/streams.
"""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api


@cache_once
def get_ring4_all_reduce_module(num_blocks: int = 4):
    if not 1 <= num_blocks <= 16:
        raise ValueError("Ring4 needs between one and sixteen blocks")
    return load_jit(
        "ring4_all_reduce",
        str(num_blocks),
        cuda_files=["distributed/ring4_all_reduce.cuh"],
        cuda_wrappers=[("all_reduce", f"Ring4AllReduceKernel<{num_blocks}>::run")],
    )


@debug_kernel_api
def ring4_all_reduce(
    input: torch.Tensor,
    local_workspace: int,
    first_peer_workspace: int,
    second_peer_workspace: int,
    max_bytes: int,
    num_blocks: int = 4,
) -> torch.Tensor:
    """Sum four FP16 inputs using only the two supplied NVLink neighbor mappings.

    Input must be contiguous, 16-byte aligned, nonempty, and no larger than
    max_bytes. Both neighbor mappings must reference workspaces of the same
    capacity and launch geometry. The output has the input's shape and dtype.
    """
    output = torch.empty_like(input)
    get_ring4_all_reduce_module(num_blocks).all_reduce(
        input.view(-1),
        output.view(-1),
        local_workspace,
        first_peer_workspace,
        second_peer_workspace,
        max_bytes,
    )
    return output
