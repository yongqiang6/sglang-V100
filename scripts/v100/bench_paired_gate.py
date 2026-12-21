"""Compare TP4 fused and paired gate/up, including planning and down in graph time."""

import argparse
import statistics

import torch

from sglang.kernels.ops.moe import sm70_nvfp4_moe_decode as sm70
from sglang.srt.environ import envs
from sglang.test.kernels.sm70_nvfp4_moe import make_inputs, make_weights


def capture(inputs, paired):
    with (
        envs.SGLANG_V100_NVFP4_MOE_HALF_PARTIALS.override(False),
        envs.SGLANG_V100_NVFP4_MOE_PAIRED_GATE.override(paired),
    ):
        sm70.sm70_nvfp4_moe_decode(*inputs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = sm70.sm70_nvfp4_moe_decode(*inputs)
    return graph, out


def check(graphs):
    for graph, _ in graphs:
        graph.replay()
    assert torch.equal(graphs[0][1].view(torch.int16), graphs[1][1].view(torch.int16))


def compare(inputs, flush, iterations):
    ids = inputs[-2]
    original = ids.clone()
    graphs = [capture(inputs, paired) for paired in (False, True)]
    # Reuse the graphs with different pair counts, including empty and odd bins.
    for pattern in ("inactive", "unique", "random", "shared"):
        if pattern == "inactive":
            ids.fill_(-1)
            ids[:, 0] = 512
        elif pattern == "unique":
            ids.copy_(torch.arange(ids.numel(), device=ids.device).view_as(ids) % 512)
        elif pattern == "random":
            ids.copy_(original)
        else:
            ids.copy_(original[:1])
            ids[0, 0] = -1
            ids[-1, 1] = 512
        check(graphs)
        if not iterations or pattern == "inactive":
            continue
        counts = torch.bincount(ids[(ids >= 0) & (ids < 512)].long())
        pairs = (counts // 2).sum().item()
        times = [[], []]
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for i in range(iterations + 5):
            for j in (i % 2, 1 - i % 2):
                flush.zero_()
                start.record()
                graphs[j][0].replay()
                end.record()
                end.synchronize()
                if i >= 5:
                    times[j].append(start.elapsed_time(end) * 1000)
        base, paired = map(statistics.median, times)
        print(
            f"{len(ids)},{pattern},{counts.count_nonzero().item()},{pairs},"
            f"{base:.2f},{paired:.2f},{base / paired:.3f}"
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", nargs="+", type=int, default=[4, 5, 8, 16, 24, 32, 64]
    )
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.iterations and torch.cuda.get_device_capability() != (7, 0):
        parser.error("Timing requires SM70. Use --iterations 0 for parity only.")
    torch.manual_seed(37)
    weights = make_weights()
    flush = torch.empty(32 << 20, dtype=torch.uint8, device="cuda")
    print("rows,pattern,experts,pairs,fused_us,paired_us,speedup")
    for rows in args.rows:
        inputs = make_inputs(rows, weights)
        if not sm70._fused_operands_aligned(*inputs[:5]):
            raise RuntimeError("Expected aligned TP4 inputs")
        compare(inputs, flush, args.iterations)
        print(f"# rows={rows} bitwise parity passed")


if __name__ == "__main__":
    main()
