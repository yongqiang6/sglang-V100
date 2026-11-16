"""Full SM70 NVFP4 MoE latency with FP32 versus exact FP16 gate partials.

Each CUDA-graph replay contains one MoE call. Flush five times L2 before its
start event, outside the timed interval: only routed experts are accessed,
so the full weight tensor's nbytes would overestimate the active working set
and under-rotate a generic graph benchmark. Scratch allocation is not timed.
"""

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.moe import sm70_nvfp4_moe_decode as sm70
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.sm70_nvfp4_moe import (
    allocate_buffers,
    make_inputs,
    make_weights,
)

register_cuda_ci(
    est_time=90, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


@marker.parametrize("tokens", [1, 4, 8, 16, 20, 32, 64], [4, 16])
@marker.benchmark("storage", ["fp32", "fp16"])
def benchmark(tokens, storage):
    if torch.cuda.get_device_capability() != (7, 0):
        marker.skip("SM70 performance benchmark requires a V100")
    torch.manual_seed(37)
    inputs = make_inputs(tokens, make_weights())
    native = sm70._load_ops()
    if native is None:
        raise RuntimeError("SM70 NVFP4 extension did not build")
    reference = allocate_buffers(inputs, torch.float32)
    native.decode(*reference)
    args = reference if storage == "fp32" else allocate_buffers(inputs, torch.float16)
    native.decode(*args)
    torch.cuda.synchronize()
    torch.testing.assert_close(args[-1], reference[-1], rtol=0, atol=0, equal_nan=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        native.decode(*args)
    graph.replay()
    torch.cuda.synchronize()
    flush_bytes = max(32 * 1024 * 1024, 5 * current_arch().l2_cache_bytes)
    flush = torch.empty(flush_bytes, dtype=torch.uint8, device="cuda")
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times_ms = []
    for _ in range(100):
        flush.zero_()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times_ms.append(start.elapsed_time(end))
    # BenchResult uses the same millisecond samples as marker.do_bench.
    return marker.BenchResult((0.5, "avg"), times_ms, None)


if __name__ == "__main__":
    benchmark.run()
