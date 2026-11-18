import sys

import pytest
import torch

from sglang.kernels.ops.elementwise.hc_mix_epilogue import hc_mix_epilogue
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (7, 0),
    reason="HC mix epilogue requires SM70+",
)


def _reference(logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (torch.sigmoid(logits) * x).unflatten(-1, (4, 2560)).mean(dim=1)


@pytest.mark.parametrize("rows", [4, 16])
@torch.inference_mode()
def test_hc_mix_epilogue_rounding_and_graph_replay(rows: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(21)
    x = torch.randn(
        (rows, 4 * 2560), device="cuda", dtype=torch.float16, generator=generator
    )
    logits = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    # Removing either FP16 rounding boundary changes the result in channel 0.
    x.view(rows, 4, 2560)[:, :, 0] = x.new_tensor([1.0, 1.0, 1.0, -1.512])
    logits.view(rows, 4, 2560)[:, :, 0] = logits.new_tensor([1.0, 0.5, -0.5, 2.0])
    logits[:, 1] = float("-inf")
    x[:, 1] = float("inf")

    eager = hc_mix_epilogue(logits, x)
    expected = _reference(logits, x)
    torch.testing.assert_close(eager, expected, atol=2e-4, rtol=1e-3, equal_nan=True)
    torch.testing.assert_close(
        eager[:, 0], torch.full_like(eager[:, 0], 0.0997314453125), atol=0, rtol=0
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = hc_mix_epilogue(logits, x)
    graph.replay()
    torch.testing.assert_close(output, eager, atol=0, rtol=0, equal_nan=True)

    # Replay sees the current contents of both captured inputs.
    logits.copy_(torch.full_like(logits, 0.5))
    x.neg_()
    graph.replay()
    torch.testing.assert_close(output, _reference(logits, x), atol=2e-4, rtol=1e-3)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
