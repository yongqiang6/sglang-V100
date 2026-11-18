import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _jit_module():
    return load_jit(
        "hc_mix_epilogue",
        cuda_files=["elementwise/hc_mix_epilogue.cuh"],
        cuda_wrappers=[("run", "HcMixEpilogue::run")],
    )


def hc_mix_epilogue(logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply sigmoid, multiply by x and average four HC branches.

    Both inputs are contiguous, 8-byte-aligned CUDA FP16 tensors of shape
    [rows, 4 * 2560] with 1–64 rows. Returns FP16 [rows, 2560].
    """
    output = torch.empty(
        (logits.shape[0], 2560), device=logits.device, dtype=logits.dtype
    )
    _jit_module().run(logits, x, output)
    return output
