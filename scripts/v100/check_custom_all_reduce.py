"""Locate custom-AR v2 hangs without loading a model (one GPU per process).

Run in the same Python/CUDA environment and with the same environment variables
as the server. Only FP16 is used. Every stage has a deadline and per-rank logs;
on failure the worker exits without running collective CUDA cleanup.

Examples (from the repository root)::

    CUDA_VISIBLE_DEVICES=0,1,5,4 SGLANG_CUSTOM_AR_ALLOW_PCIE=1 \
        torchrun --standalone --nproc-per-node=4 \
        scripts/v100/check_custom_all_reduce.py

    # Neighbor-only two-round implementation (four ranks required):
    CUDA_VISIBLE_DEVICES=0,1,5,4 \
        torchrun --standalone --nproc-per-node=4 \
        scripts/v100/check_custom_all_reduce.py --backend ring4 --layers 7

    # Control run, with the same capture/replay sequence:
    CUDA_VISIBLE_DEVICES=0,1,5,4 NCCL_P2P_LEVEL=NVL \
        torchrun --standalone --nproc-per-node=4 \
        scripts/v100/check_custom_all_reduce.py --backend nccl

To isolate the non-neighbor pairs, repeat the custom run with two processes
and CUDA_VISIBLE_DEVICES=0,5, then 1,4. Use --bytes to select the actual message
sizes. --benchmark-replays additionally reports CUDA-event time per collective
over repeated graph replays; NCCL uses an out-of-place call without a copy.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import logging
import os
import re
import sys
import threading
import time
import traceback
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from statistics import median


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--backend", choices=("custom", "nccl", "ring4"), default="custom"
    )
    parser.add_argument(
        "--bytes", type=positive_int, nargs="+", default=[5120, 20480, 81920, 131072]
    )
    parser.add_argument("--layers", type=positive_int, default=8)
    parser.add_argument("--replays", type=positive_int, default=16)
    parser.add_argument(
        "--benchmark-replays",
        type=positive_int,
        help="also time graph replays; reports worst-rank microseconds per collective",
    )
    parser.add_argument(
        "--profile-ring4-replays",
        type=positive_int,
        help="separately trace Ring4 <4,4,true> graph replays on each rank",
    )
    parser.add_argument("--stage-timeout", type=positive_int, default=180)
    parser.add_argument("--log-dir", type=Path, default=Path("/tmp/v100-custom-ar"))
    parser.add_argument(
        "--push-only",
        action="store_true",
        help="construct custom AR with no pull plane (does not bypass P2P checks)",
    )
    args = parser.parse_args()
    if any(nbytes % 16 for nbytes in args.bytes):
        parser.error("each --bytes value must be a multiple of 16")
    if args.push_only and args.backend != "custom":
        parser.error("--push-only requires --backend custom")
    if args.profile_ring4_replays and (
        args.backend != "ring4" or any(not 8192 < n <= 32768 for n in args.bytes)
    ):
        parser.error("profiling requires --backend ring4 and 8192 < --bytes <= 32768")
    return args


class Probe:
    def __init__(self, args):
        self.rank = int(os.environ["RANK"])
        self.timeout = args.stage_timeout
        args.log_dir.mkdir(parents=True, exist_ok=True)
        self.path = args.log_dir / f"{args.backend}-rank{self.rank}-{os.getpid()}.log"
        self.file = self.path.open("a", buffering=1)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
            handlers=[logging.StreamHandler(), logging.FileHandler(self.path)],
        )
        self.log(f"LOG path={self.path}")

    def log(self, message):
        line = f"{time.time():.6f} rank={self.rank} {message}\n"
        self.file.write(line)
        print(line, end="", flush=True)

    def abort(self, message, code=1):
        # Avoid __del__ / destroy_process_group synchronizing on a stuck GPU.
        line = f"rank={self.rank} {message}; see {self.path}\n".encode()
        os.write(2, line)
        os.write(self.file.fileno(), line)
        faulthandler.dump_traceback(file=self.file, all_threads=True)
        os._exit(code)

    @contextmanager
    def stage(self, name):
        self.log(f"BEGIN {name}")
        timer = threading.Timer(self.timeout, self.abort, args=(f"TIMEOUT {name}", 124))
        timer.daemon = True
        timer.start()
        try:
            yield
        except BaseException:
            traceback.print_exc(file=self.file)
            self.abort(f"FAILED {name}")
        finally:
            timer.cancel()
        self.log(f"END {name}")


def ring4_summary(trace, expected):
    target = re.compile(r"ring4_all_reduce_kernel<4u?,\s*4u?,\s*true>")
    with trace.open() as source:
        events = json.load(source)["traceEvents"]
    durations = sorted(
        event["dur"]
        for event in events
        if event.get("cat") == "kernel"
        and event.get("ph") == "X"
        and target.search(event["name"])
    )
    if len(durations) != expected:
        raise RuntimeError(
            f"Expected {expected} Ring4 <4,4,true> kernels, got {len(durations)}. "
            f"Check Ring4 config and CUPTI graph node tracing in {trace}"
        )
    total = sum(durations)
    return (
        f"calls={expected} total_ms={total / 1000:.3f} mean_us={total / expected:.3f} "
        f"p50_us={median(durations):.3f} p95_us={durations[-1 - expected // 20]:.3f} "
        f"max_us={durations[-1]:.3f}"
    )


def run(args, probe):
    with probe.stage("import-and-distributed-init"):
        import torch
        import torch.distributed as dist

        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group(
            backend="gloo", timeout=timedelta(seconds=args.stage_timeout)
        )
        group = dist.group.WORLD
        world_size = dist.get_world_size()
        probe.log(
            f"DEVICE name={torch.cuda.get_device_name(device)!r} "
            f"capability={torch.cuda.get_device_capability(device)} "
            f"torch={torch.__version__} cuda={torch.version.cuda} "
            f"nccl={torch.cuda.nccl.version()}"
        )
        keys = (
            "CUDA_VISIBLE_DEVICES",
            "NCCL_P2P_LEVEL",
            "NCCL_ALGO",
            "NCCL_PROTO",
            "SGLANG_CUSTOM_AR_ALLOW_PCIE",
            "SGLANG_SKIP_P2P_CHECK",
            "SGLANG_CUSTOM_AR_PCIE_MAX_BYTES",
            "SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PULL_SIZE_KB",
            "SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PUSH_SIZE_KB",
        )
        probe.log(f"ENV { {key: os.environ.get(key) for key in keys} }")
        stream = torch.cuda.Stream(device=device)
        torch.cuda.set_stream(stream)

    comm = None
    if args.backend in ("custom", "ring4"):
        with probe.stage("custom-import-and-jit-compile"):
            if args.backend == "custom":
                from sglang.kernels.ops.communication.all_reduce import (
                    get_all_reduce_module,
                )
                from sglang.srt.distributed.device_communicators import (
                    custom_all_reduce_v2,
                )

                comm_class = custom_all_reduce_v2.CustomAllReduceV2
                get_all_reduce_module(torch.float16, world_size)
            else:
                from sglang.srt.distributed.device_communicators.ring4_all_reduce import (
                    Ring4AllReduce,
                )

                comm_class = Ring4AllReduce
                if world_size != 4:
                    raise RuntimeError("Ring4 requires exactly four processes")
        with probe.stage("custom-workspace-init"):
            options = {"max_pull_size": 0} if args.push_only else {}
            comm = comm_class(group, device, **options)
            if comm.disabled:
                raise RuntimeError("Communicator disabled; inspect topology/P2P logs")
            if args.backend == "ring4":
                probe.log(
                    f"CONFIG ring4={comm.order} "
                    f"partners=({comm.first_peer},{comm.second_peer}) "
                    f"max_bytes={comm.max_size} blocks={comm.num_blocks} "
                    f"register_cache={comm.use_register_cache} "
                    f"optimize_sync={comm.optimize_sync} "
                    f"tagged_packets={comm.tagged_packets} "
                    f"regions={comm.workspace_regions}"
                )
            else:
                probe.log(
                    f"CONFIG pull={comm.pull_enabled} push_bytes={comm.max_push_size} "
                    f"config={comm.config}"
                )
            if args.push_only and comm.pull_enabled:
                raise RuntimeError("A force-size environment variable re-enabled pull")

        def all_reduce(tensor):
            return comm.custom_all_reduce(tensor)

    else:
        with probe.stage("nccl-init"):
            from sglang.srt.distributed.device_communicators.pynccl import (
                PyNcclCommunicator,
            )

            nccl_comm = PyNcclCommunicator(group, device)
            if not nccl_comm.available:
                raise RuntimeError("PyNcclCommunicator unavailable")
            nccl_comm.disabled = False

        def all_reduce(tensor):
            return nccl_comm.outplace_all_reduce(tensor)

    # Revisit the smallest shape after the larger ones to exercise workspace reuse.
    for index, nbytes in enumerate([*args.bytes, args.bytes[0]]):
        label = f"shape={index} bytes={nbytes}"
        with probe.stage(f"{label} policy-and-inputs"):
            if comm is not None:
                tensor = torch.empty(nbytes // 2, dtype=torch.float16, device=device)
                if args.backend == "ring4":
                    from sglang.srt.distributed.device_communicators.ring4_utils import (
                        ring4_region_for_bytes,
                    )

                    eligible = comm.should_custom_ar(tensor)
                    policy = (
                        eligible,
                        comm.order,
                        comm.max_size,
                        comm.num_blocks,
                        comm.use_register_cache,
                        comm.optimize_sync,
                        comm.tagged_packets,
                        (
                            ring4_region_for_bytes(comm.workspace_regions, nbytes)
                            if eligible
                            else None
                        ),
                    )
                else:
                    policy = (
                        comm.should_custom_ar(tensor),
                        str(comm._pick_config(nbytes, False)),
                        str(comm._pick_config(nbytes, True)),
                        comm.config.num_push_blocks,
                        comm.max_push_size,
                    )
                policies = [None] * world_size
                dist.all_gather_object(policies, policy, group=group)
                probe.log(f"POLICY {policies}")
                if any(item != policy for item in policies):
                    raise RuntimeError("Custom-AR policy differs between ranks")
                if not policy[0]:
                    if args.profile_ring4_replays:
                        raise RuntimeError(f"Ring4 ineligible for {nbytes} bytes")
                    probe.log(
                        "SKIP size is outside custom-AR policy (server uses NCCL)"
                    )
                    continue
            inputs = [
                torch.full(
                    (nbytes // 2,),
                    float(probe.rank + 1) if layer % 2 else 0.0,
                    dtype=torch.float16,
                    device=device,
                )
                for layer in range(args.layers)
            ]

        def forward(batch_inputs=inputs):
            return [all_reduce(tensor) for tensor in batch_inputs]

        def check(outputs):
            for layer, output in enumerate(outputs):
                expected = world_size * (world_size + 1) / 2 if layer % 2 else 0.0
                torch.testing.assert_close(
                    output, torch.full_like(output, expected), rtol=0, atol=0
                )

        with probe.stage(f"{label} eager"):
            dist.barrier(group=group)
            outputs = forward()
            torch.cuda.synchronize(device)
            check(outputs)
            del outputs

        context = comm.capture() if comm is not None else nullcontext()
        with ExitStack() as stack:
            with probe.stage(f"{label} capture-context-enter"):
                stack.enter_context(context)
            for warmup in range(2):
                with probe.stage(f"{label} warmup={warmup}"):
                    torch.cuda.synchronize(device)
                    dist.barrier(group=group)
                    outputs = forward()
                    torch.cuda.synchronize(device)
                    check(outputs)
            with probe.stage(f"{label} cuda-graph-record"):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = forward()
            with probe.stage(f"{label} capture-context-exit"):
                stack.close()
        with probe.stage(f"{label} graph-replay"):
            for _ in range(args.replays):
                graph.replay()
            torch.cuda.synchronize(device)
            check(outputs)
            dist.barrier(group=group)
        if args.benchmark_replays:
            with probe.stage(f"{label} graph-timing"):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                # One timestamp pair around many collectives amortizes event
                # overhead. No host barriers/synchronization between replays.
                dist.barrier(group=group)
                start.record(stream)
                for _ in range(args.benchmark_replays):
                    graph.replay()
                end.record(stream)
                end.synchronize()
                elapsed_us = (
                    start.elapsed_time(end)
                    * 1000
                    / (args.benchmark_replays * args.layers)
                )
                timings = [None] * world_size
                dist.all_gather_object(timings, elapsed_us, group=group)
                if probe.rank == 0:
                    probe.log(
                        f"TIMING backend={args.backend} bytes={nbytes} "
                        f"rank_us={timings} max_us={max(timings):.3f}"
                    )
        if args.profile_ring4_replays:
            with probe.stage(f"{label} ring4-profile"):
                trace = probe.path.with_suffix(f".shape{index}.{nbytes}.json")
                activity = torch.profiler.ProfilerActivity
                with torch.profiler.profile(
                    activities=[activity.CPU, activity.CUDA]
                ) as profile:
                    dist.barrier(group=group)
                    for _ in range(args.profile_ring4_replays):
                        graph.replay()
                    stream.synchronize()
                profile.export_chrome_trace(str(trace))
                check(outputs)
                summary = ring4_summary(trace, args.layers * args.profile_ring4_replays)
                probe.log(f"KERNEL {label} {summary} trace={trace}")
                dist.barrier(group=group)
        del graph, outputs, inputs

    with probe.stage("cleanup"):
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        if comm is not None:
            comm.close()
            comm.disabled = True  # close() already ran its collective teardown.
        dist.destroy_process_group()
    probe.log("PASS all shapes, warmups, captures and replays")


if __name__ == "__main__":
    arguments = parse_args()
    if "RANK" not in os.environ:
        sys.exit("Launch with torchrun --standalone --nproc-per-node=4")
    run(arguments, Probe(arguments))
