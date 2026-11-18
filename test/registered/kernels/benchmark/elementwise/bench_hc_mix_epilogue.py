import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.elementwise.hc_mix_epilogue import hc_mix_epilogue
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=8, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def _torch_epilogue(logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (logits.sigmoid() * x).unflatten(-1, (4, 2560)).mean(dim=1)


@marker.parametrize("rows", [4, 8, 16, 24, 32, 64], [4, 16])
@marker.benchmark("impl", ["torch", "fused"])
def benchmark(rows: int, impl: str):
    logits = torch.randn(rows, 4 * 2560, dtype=torch.float16, device="cuda")
    x = torch.randn_like(logits)
    fn = hc_mix_epilogue if impl == "fused" else _torch_epilogue
    return marker.do_bench(fn, input_args=(logits, x), graph_clone_args=(0, 1))


if __name__ == "__main__":
    benchmark.run()
