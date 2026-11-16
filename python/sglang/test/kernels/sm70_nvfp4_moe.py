"""Synthetic Marlin-layout data shared by SM70 NVFP4 tests and benchmarks."""

import torch

from sglang.kernels.ops.moe import sm70_nvfp4_moe_decode as sm70


def make_weights(device="cuda"):
    """Every packed nibble is a valid FP4 code; scales use SM70 byte encoding."""
    w13 = torch.randint(
        -(2**31), 2**31, sm70.W13_SHAPE, dtype=torch.int32, device=device
    )
    w2 = torch.randint(-(2**31), 2**31, sm70.W2_SHAPE, dtype=torch.int32, device=device)
    s13 = torch.randint(
        112, 128, (512, 160, 320), dtype=torch.uint8, device=device
    ).view(torch.float8_e4m3fn)
    s2 = torch.randint(
        112, 128, (512, 10, 2560), dtype=torch.uint8, device=device
    ).view(torch.float8_e4m3fn)
    g13 = torch.rand(512, dtype=torch.float32, device=device) + 0.5
    g2 = torch.rand(512, dtype=torch.float32, device=device) + 0.5
    return w13, w2, s13, s2, g13, g2


def unalign_scales(weights):
    """Retain the same scale values at byte offset one to test scalar loads."""
    w13, w2, s13, s2, g13, g2 = weights

    def unalign(tensor):
        storage = torch.empty(
            tensor.numel() + 1, dtype=torch.uint8, device=tensor.device
        )
        view = storage[1:]
        view.copy_(tensor.view(torch.uint8).reshape(-1))
        return view.view(tensor.dtype).reshape(tensor.shape)

    return w13, w2, unalign(s13), unalign(s2), g13, g2


def make_inputs(tokens, weights, *, inactive_routes=False):
    device = weights[0].device
    x = (torch.randn(tokens, sm70.HIDDEN_SIZE, device=device) * 128).half()
    x[0, :4] = torch.tensor([65504, -65504, 2**-24, 0], dtype=x.dtype, device=device)
    logits = torch.randn(tokens, sm70.NUM_EXPERTS, device=device)
    selected, ids = logits.topk(sm70.TOP_K, dim=-1)
    ids = ids.to(torch.int32)
    if inactive_routes:
        ids.view(-1)[::17] = -1
        ids.view(-1)[7::29] = sm70.NUM_EXPERTS
    routing_weights = selected.softmax(dim=-1)
    return (x, *weights, ids, routing_weights)


def allocate_buffers(inputs, partial_dtype):
    x = inputs[0]
    tokens = x.shape[0]
    routes = tokens * sm70.TOP_K
    kwargs = dict(device=x.device)
    return (
        *inputs,
        torch.empty((40, routes, 320), dtype=partial_dtype, **kwargs),
        torch.empty((routes, 160), dtype=torch.float16, **kwargs),
        torch.empty((routes, 5, 2560), dtype=torch.float32, **kwargs),
        torch.empty_like(x),
    )
