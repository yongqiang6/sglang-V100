"""Native split-attention merge for the measured SM70 (V100) QSA decode shapes."""

from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "sm70_qsa_combine",
        cuda_files=["attention/sm70_qsa_combine.cuh"],
        cuda_wrappers=[
            ("combine", "sglang::sm70_qsa_combine::combine"),
            ("combine_gated", "sglang::sm70_qsa_combine::combine_gated"),
        ],
    )


def combine(
    partial,
    lse,
    lengths,
    selected_tokens,
    tokens_per_split=32,
    gate: Optional[torch.Tensor] = None,
):
    heads = partial.shape[2]
    output = torch.empty(
        (partial.shape[0], heads, 256),
        dtype=partial.dtype,
        device=partial.device,
    )
    if gate is not None:
        if not (
            gate.is_cuda
            and gate.dtype == torch.float16
            and gate.ndim == 3
            and gate.shape == (partial.shape[0], heads, 256)
            and gate.stride(2) == 1
        ):
            raise ValueError(
                "SM70 QSA combine gate must be FP16 [batch, heads, 256] with "
                "unit last stride"
            )
        _module().combine_gated(
            partial,
            lse,
            lengths,
            gate,
            output,
            selected_tokens,
            tokens_per_split,
        )
        return output
    _module().combine(
        partial, lse, lengths, output, selected_tokens, tokens_per_split
    )
    return output
