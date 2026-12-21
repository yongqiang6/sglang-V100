"""Compare packed TP4 HC mix with one-hop IPC under alternating CUDA graphs."""

import argparse
import os
from statistics import median
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.hc_pair import get_hc_pair_module
from sglang.kernels.ops.gemm.sm70_hc_pair_sharded import pair_mix
from sglang.srt.environ import envs


def capture(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        results = fn()
    return graph, results


def check(comm, rank, args):
    # Each pair uses distinct weights and the same input within its pair.
    # In loopback mode a single device plays both sides with identical partials.
    pos = comm.order.index(rank)
    side, pair_idx = pos % 2, pos // 2
    torch.manual_seed(37 + rank)
    down = torch.randn(320, 5120, dtype=torch.float16, device="cuda") * 0.02
    up = torch.randn(5120, 320, dtype=torch.float16, device="cuda") * 0.02
    torch.manual_seed(137 + pair_idx)
    inject = torch.randn(4, 10240, dtype=torch.float16, device="cuda") * 0.02
    packed = SimpleNamespace(all_reduce=comm.custom_all_reduce)
    direct = SimpleNamespace(ca_comm=comm)
    graphs = {}
    for rows in args.rows:
        x = torch.randn(rows, 10240, dtype=torch.float16, device="cuda")
        calls = []
        for group in (packed, direct):
            calls.append(
                capture(
                    lambda: pair_mix(x, down, up, inject, 0, 0, side, pair_idx, group)
                )
            )
        graphs[rows] = x, calls

    for step in range(args.replays):
        for rows in args.rows:
            x, calls = graphs[rows]
            x.normal_()
            for graph, _ in calls:
                graph.replay()
            ok = all(
                torch.equal(ref.view(torch.int16), got.view(torch.int16))
                for ref, got in zip(calls[0][1], calls[1][1])
                if ref is not None
            )
            if dist.is_initialized():
                status = torch.tensor(int(ok))
                dist.all_reduce(status, op=dist.ReduceOp.MIN)
                ok = status.item()
            if not ok:
                raise AssertionError(f"HC mismatch: rank={rank} rows={rows} step={step}")
    if rank == 0:
        print(f"Bitwise HC parity passed: rows={args.rows}, replays={args.replays}")
    if args.loopback or not args.iterations:
        return
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for rows, (_, calls) in graphs.items():
        times = [[], []]
        for i in range(args.iterations):
            for j in (i % 2, 1 - i % 2):
                dist.barrier()
                start.record()
                for _ in range(32):
                    calls[j][0].replay()
                end.record()
                end.synchronize()
                times[j].append(start.elapsed_time(end) * 1000 / 32)
        worst = torch.tensor(times)
        dist.all_reduce(worst, op=dist.ReduceOp.MAX)
        if rank == 0:
            base, ipc = map(median, worst.tolist())
            print(f"rows={rows} packed={base:.2f}us ipc={ipc:.2f}us speedup={base/ipc:.3f}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loopback", action="store_true")
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 4, 5, 8, 9, 16, 24])
    parser.add_argument("--replays", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()
    if not all(1 <= r <= 256 for r in args.rows) or args.replays < 1:
        parser.error("expected rows in [1, 256] and at least one replay")
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    if args.loopback:
        size = get_hc_pair_module().workspace_size()
        buf = torch.zeros(size, device="cuda", dtype=torch.uint8)
        comm = SimpleNamespace(
            device=buf.device,
            disabled=False,
            order=(0, 1, 2, 3),
            hc_pair_workspace=(buf.data_ptr(), buf.data_ptr()),
            custom_all_reduce=lambda t: (t + t) + 0.0,
        )
        check(comm, rank, args)
        return

    from sglang.srt.distributed.device_communicators.ring4_all_reduce import (
        Ring4AllReduce,
    )

    dist.init_process_group("gloo")
    comm = None
    try:
        # Ensure that even the packed baseline fits, including at 256 rows.
        capacity = max(envs.SGLANG_RING4_MAX_BYTES.get(), max(args.rows) * 10240)
        with (
            envs.SGLANG_SM70_PAIR_SHARDED_HC.override(True),
            envs.SGLANG_SM70_HC_PAIR_IPC.override(True),
            envs.SGLANG_RING4_MAX_BYTES.override(capacity),
        ):
            comm = Ring4AllReduce(dist.group.WORLD, torch.device("cuda", rank))
        if comm.disabled or comm.hc_pair_workspace is None:
            raise RuntimeError("Need four connected Ring4 GPUs with HC IPC enabled")
        check(comm, rank, args)
    finally:
        if comm is not None:
            comm.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
