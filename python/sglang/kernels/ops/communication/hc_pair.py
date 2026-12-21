"""FP16 HC partial exchange over one adjacent TP rank's CUDA IPC mapping."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def get_hc_pair_module():
    return load_jit(
        "sm70_hc_pair_sharded",
        cuda_files=["elementwise/sm70_hc_pair_sharded.cuh"],
        cuda_wrappers=[
            ("down_partial", "sglang::sm70_hc_pair_sharded::down_partial"),
            ("workspace_size", "sglang::hc_pair::workspace_size"),
            ("reduce", "sglang::hc_pair::reduce"),
            ("post_ipc", "sglang::sm70_hc_pair_sharded::post_impl<true>"),
            ("post", "sglang::sm70_hc_pair_sharded::post"),
            ("up_partial", "sglang::sm70_hc_pair_sharded::up_partial"),
            ("gather_weights", "sglang::sm70_hc_pair_sharded::gather_weights"),
        ],
        extra_cuda_cflags=["--fmad=false"],
    )


def hc_pair_reduce(x: torch.Tensor, workspace: tuple[int, int]) -> torch.Tensor:
    """Sum two contiguous HC partials. Calls sharing a workspace must be ordered."""
    out = torch.empty_like(x)
    get_hc_pair_module().reduce(x, out, *workspace)
    return out
