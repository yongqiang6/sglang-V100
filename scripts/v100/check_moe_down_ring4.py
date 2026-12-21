"""Check TP4 NVFP4 split Down and Ring4 against the full-batch graph."""

import argparse
import os
from statistics import median

import torch
import torch.distributed as dist

from sglang.kernels.ops.elementwise.elementwise import fused_gate_sigmoid_mul_add
from sglang.kernels.ops.moe import sm70_nvfp4_moe_decode as sm70
from sglang.srt.environ import envs
from sglang.srt.layers.moe.qwen4_ring4 import down_ring4
from sglang.test.kernels.sm70_nvfp4_moe import make_inputs, make_weights


class LocalCopy:
    """Check stream dependencies on one GPU without emulating link timing."""

    def __init__(self):
        self.down_stream = torch.cuda.Stream()

    def custom_all_reduce(self, x, *, output=None):
        return x.clone() if output is None else output.copy_(x)


def capture(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = fn()
    return graph, out


def check(comm, weights, rows, iters, rank):
    inputs = make_inputs(rows, weights, inactive_routes=True)
    hidden, ids, scores = inputs[0], inputs[-2], inputs[-1]
    shared = torch.randn_like(hidden)
    gate = torch.randn_like(hidden[0]) * 0.0001

    def project():
        comm.down_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(comm.down_stream):
            return shared.clone()

    def baseline():
        projected = project()
        partial = sm70.sm70_nvfp4_moe_decode(*inputs)
        main = torch.cuda.current_stream()
        main.wait_stream(comm.down_stream)
        projected.record_stream(main)
        fused_gate_sigmoid_mul_add(hidden, gate, projected, partial)
        return comm.custom_all_reduce(partial)

    def pipeline(full_batch=False):
        projected = project()
        return down_ring4(
            hidden, weights, ids, scores, projected, gate, comm, full_batch=full_batch
        )

    graphs = [capture(baseline)]
    for fuse in (False, True):
        with envs.SGLANG_V100_MOE_DOWN_FUSE_SHARED.override(fuse):
            graphs.append(capture(pipeline))
    with envs.SGLANG_V100_MOE_DOWN_FUSE_SHARED.override(False):
        graphs.append(capture(lambda: pipeline(full_batch=True)))
    for _ in range(5):
        ids.copy_(ids.roll(1, 0))
        shared.neg_()
        gate.neg_()
        for graph, _ in graphs:
            graph.replay()
        equal = all(
            torch.equal(graphs[0][1].view(torch.int16), output.view(torch.int16))
            for _, output in graphs[1:]
        )
        if dist.is_initialized():
            status = torch.tensor(int(equal))
            dist.all_reduce(status, op=dist.ReduceOp.MIN)
            equal = status.item()
        if not equal:
            raise AssertionError(f"rank={rank} rows={rows} FP16 bit mismatch")
    if not rank:
        print(f"rows={rows} bitwise parity passed", flush=True)
    if not iters:
        return
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = [[] for _ in graphs]
    for i in range(iters):
        for offset in range(len(graphs)):
            j = (i + offset) % len(graphs)
            start.record()
            graphs[j][0].replay()
            end.record()
            end.synchronize()
            samples[j].append(start.elapsed_time(end) * 1000)
    times = torch.tensor(samples)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    if not rank:
        base, split, fused, full_fused = map(median, times.tolist())
        print(
            f"worst rank median: full={base:.2f}us split={split:.2f}us "
            f"split+shared={fused:.2f}us speedup_vs_split={split / fused:.3f} "
            f"full+shared={full_fused:.2f}us speedup_vs_full={base / full_fused:.3f}"
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-copy", action="store_true")
    parser.add_argument("--rows", type=int, nargs="+", default=[16, 17, 24])
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if not all(16 <= r <= 64 for r in args.rows):
        parser.error("rows must be between 16 and 64")
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    if args.local_copy:
        comm = LocalCopy()
    else:
        from sglang.srt.distributed.device_communicators.ring4_all_reduce import (
            Ring4AllReduce,
        )

        dist.init_process_group("gloo")
        with envs.SGLANG_V100_MOE_DOWN_RING4_OVERLAP.override(True):
            comm = Ring4AllReduce(dist.group.WORLD, torch.device("cuda", rank))
        if comm.disabled or max(args.rows) * 5120 > comm.max_size:
            raise RuntimeError("Need four Ring4 peers and sufficient RING4_MAX_BYTES")
    try:
        torch.manual_seed(37 + rank)
        weights = make_weights()
        with envs.SGLANG_V100_NVFP4_MOE_HALF_PARTIALS.override(False):
            for rows in args.rows:
                check(
                    comm, weights, rows, 0 if args.local_copy else args.iterations, rank
                )
    finally:
        torch.cuda.synchronize()
        if not args.local_copy:
            comm.close()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
