"""Correctness test for the JIT custom all-reduce (v2) kernel.

Compares the JIT custom all-reduce output against NCCL all-reduce for a sweep
of tensor sizes, dtypes, and algorithms, in both eager and CUDA-graph modes.

Usage::

    # Run the test on the default world sizes (2, 4, 8 GPUs):
    python tests/test_custom_all_reduce.py
    # Pick a specific world size (or comma-separated list), e.g. the rarer
    # odd / non-power-of-two counts that the default sweep skips:
    python tests/test_custom_all_reduce.py --num-gpu 3
    python tests/test_custom_all_reduce.py --num-gpu 2,4,6,8
"""

from __future__ import annotations

import atexit
import ctypes
import itertools
import logging
import multiprocessing
import os
from multiprocessing.context import SpawnProcess
from typing import List

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once, get_ci_test_range
from sglang.kernels.ops.communication.all_reduce import (
    AllReduceAlgo,
    get_all_reduce_module,
)
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(
    est_time=300,
    stage="extra-b",
    runner_config="8-gpu-h200",
)
# Nightly is not redundant here: it sets SGLANG_JIT_KERNEL_RUN_FULL_TESTS=1 to expand get_ci_test_range sweeps.
register_cuda_ci(est_time=110, stage="nightly", runner_config="8-gpu-h200")

# ---------------------------------------------------------------------------
# Test parameters
# ---------------------------------------------------------------------------

TEST_SIZES = [
    16,
    32,
    512,
    1024,
    1024 + 16,  # weird case
    4 * 1024,
    32 * 1024,
    256 * 1024,
    2 * 1024 * 1024,
    3 * 1024 * 1024 + 24,  # chunks not a multiple of world_size
    4 * 1024 * 1024,
]
TEST_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
TEST_ALGOS = [
    AllReduceAlgo.ONE_SHOT_PULL,
    AllReduceAlgo.ONE_SHOT_PUSH,
    AllReduceAlgo.TWO_SHOT_PUSH,
    AllReduceAlgo.TWO_SHOT_PULL,
]
USE_GRAPH_OPTIONS = [False, True]
TEST_LAYERS = 4
TEST_LOOP = 16

TEST_SIZES = get_ci_test_range(TEST_SIZES, [16, 1024, 32 * 1024, 2 * 1024 * 1024])
TEST_DTYPES = get_ci_test_range(TEST_DTYPES, [torch.bfloat16])

# ---------------------------------------------------------------------------
# Parallel JIT precompile (outer process, before any torchrun child starts)
# ---------------------------------------------------------------------------


def _compile_one(dtype: torch.dtype, world_size: int) -> None:
    """Compile the all-reduce module for a single (dtype, world_size).

    Top-level so it survives ``spawn`` pickling. Compiled artifacts are
    cached on disk by ``tvm_ffi``; torchrun children will reuse them.
    """
    get_all_reduce_module(dtype, world_size)


def _precompile_kernels(num_gpus: List[int]) -> None:
    """Fan out one process per (dtype, world_size) to warm the JIT cache.

    Without this, every torchrun child serial-compiles its kernels on first
    use, multiplying the wall-clock cost of the run by ~(#dtypes * #ranks).
    """
    ctx = multiprocessing.get_context("spawn")
    procs: list[tuple[torch.dtype, int, SpawnProcess]] = []
    for dtype, world_size in itertools.product(TEST_DTYPES, num_gpus):
        p = ctx.Process(target=_compile_one, args=(dtype, world_size))
        p.start()
        procs.append((dtype, world_size, p))
    for dtype, world_size, p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(
                f"Custom-all-reduce precompile failed for "
                f"{dtype=} {world_size=} (exit {p.exitcode})"
            )


# ---------------------------------------------------------------------------
# Per-rank distributed setup (run once per torchrun worker)
# ---------------------------------------------------------------------------


@cache_once
def _init_cpu_group_once() -> dist.ProcessGroup:
    """Initialize gloo world group + cuda device for this rank."""
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)),
        local_rank=local_rank,
        backend="nccl",
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    cpu_group = coord.cpu_group
    assert isinstance(cpu_group, dist.ProcessGroup)
    # Suppress chatty internal logging for cleaner test output.
    logging.disable(logging.INFO)
    # Use a non-default stream (mirrors prior behavior).
    torch.cuda.set_stream(torch.cuda.Stream())
    return cpu_group


@cache_once
def _init_nccl_group_once() -> dist.ProcessGroup:
    # Reference NCCL group allocated independently of the parallel_state
    # world group, so the test does not couple to framework internals.
    _init_cpu_group_once()
    local_rank = int(os.environ["LOCAL_RANK"])
    device_group = dist.new_group(
        backend="nccl",
        device_id=torch.device(f"cuda:{local_rank}"),
    )
    assert isinstance(device_group, dist.ProcessGroup)
    return device_group


@cache_once
def _init_comm_once(max_push_blocks: int | None = None) -> CustomAllReduceV2:
    cpu_group = _init_cpu_group_once()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    max_size = max(TEST_SIZES) * max(
        torch.tensor([], dtype=d).element_size() for d in TEST_DTYPES
    )
    comm = CustomAllReduceV2(
        cpu_group,
        device,
        max_pull_size=max_size,
        max_push_size=max_size,
        max_push_blocks=max_push_blocks,
    )
    if comm.disabled:
        raise RuntimeError("JIT CustomAllReduceV2 is disabled on this system")
    register_comm_cleanup(comm)
    return comm


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_graph", USE_GRAPH_OPTIONS)
@pytest.mark.parametrize("algo", TEST_ALGOS)
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("size", TEST_SIZES)
@torch.inference_mode()
def test_custom_all_reduce(
    size: int,
    dtype: torch.dtype,
    algo: AllReduceAlgo,
    use_graph: bool,
) -> None:
    _check_custom_all_reduce(size, dtype, algo, use_graph, _init_comm_once())


@pytest.mark.parametrize("use_graph", USE_GRAPH_OPTIONS)
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("nbytes", [32, 288 * 1024])
@torch.inference_mode()
def test_two_shot_push_single_block(
    nbytes: int, dtype: torch.dtype, use_graph: bool
) -> None:
    # At TP8 a 128-thread block has only four warps for seven peers. Both
    # sizes used to hang; the larger one also falls in SM100's tuned range.
    size = nbytes // torch.tensor([], dtype=dtype).element_size()
    _check_custom_all_reduce(
        size, dtype, AllReduceAlgo.TWO_SHOT_PUSH, use_graph, _init_comm_once(1)
    )


def _check_custom_all_reduce(
    size: int,
    dtype: torch.dtype,
    algo: AllReduceAlgo,
    use_graph: bool,
    comm: CustomAllReduceV2,
) -> None:
    nccl_group = _init_nccl_group_once()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    comm.override_algo = algo

    if use_graph:
        graph = torch.cuda.CUDAGraph()
        graph_inp = torch.zeros((TEST_LAYERS, size), dtype=dtype, device=device)
        outs: list[torch.Tensor] = []
        with comm.capture():
            with torch.cuda.graph(graph):
                for i in range(TEST_LAYERS):
                    outs.append(comm.custom_all_reduce(graph_inp[i]))
                out_jit_stack = torch.stack(outs)
        torch.cuda.synchronize()

        def run(x: torch.Tensor) -> torch.Tensor:
            graph_inp.copy_(x)
            graph.replay()
            return out_jit_stack.clone()

    else:

        def run(x: torch.Tensor) -> torch.Tensor:
            eager_inp = x.clone()
            outs = []
            for i in range(TEST_LAYERS):
                outs.append(comm.custom_all_reduce(eager_inp[i]))
                torch.cuda.synchronize()
            return torch.stack(outs)

    for _ in range(TEST_LOOP):
        # NOTE: 15 * 8 < 128, which is the precision limit for bf16
        inp = torch.randint(0, 16, (TEST_LAYERS, size), dtype=dtype, device=device)
        assert comm.should_custom_ar(inp[0])
        out_ref = inp.clone()
        dist.all_reduce(out_ref, group=nccl_group)
        out_jit = run(inp)
        # Exact equality, since values are small integers within bf16 precision.
        # NOTE: use torch's assert_close: it compares on device (~2 ms here),
        # while triton's converts to numpy on the host (~0.6 s per 32 MB
        # tensor) and would dominate the test wall time.
        torch.testing.assert_close(out_ref, out_jit, atol=0, rtol=0)


def _eager_all_reduce(comm: CustomAllReduceV2, x: torch.Tensor) -> torch.Tensor:
    outs = []
    for row in x.clone():
        outs.append(comm.custom_all_reduce(row))
        torch.cuda.synchronize()
    return torch.stack(outs)


@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("size", TEST_SIZES)
@torch.inference_mode()
def test_custom_all_reduce_tuned_eager(size: int, dtype: torch.dtype) -> None:
    """Without an override, eager calls launch the tuned algorithm (cached per size)."""
    nccl_group = _init_nccl_group_once()
    comm = _init_comm_once()
    comm.override_algo = None
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    inp = torch.randint(0, 16, (TEST_LAYERS, size), dtype=dtype, device=device)
    nbytes = inp[0].numel() * inp.element_size()
    tuned = comm._pick_config(nbytes, False) is not None
    assert comm.should_custom_ar(inp[0]) == tuned
    if not tuned:
        return
    out_ref = inp.clone()
    dist.all_reduce(out_ref, group=nccl_group)
    for _ in range(2):  # the second pass runs from the cached launch
        torch.testing.assert_close(
            out_ref, _eager_all_reduce(comm, inp), atol=0, rtol=0
        )


@torch.inference_mode()
def test_custom_all_reduce_eager_plan_follows_config() -> None:
    """The cached eager launch is rebuilt when the config object is replaced."""
    nccl_group = _init_nccl_group_once()
    comm = _init_comm_once()
    comm.override_algo = None
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    inp = torch.randint(0, 16, (TEST_LAYERS, 1024), dtype=torch.bfloat16, device=device)
    assert comm.should_custom_ar(inp[0])  # cached under the tuned config
    tuned = comm.config
    try:
        eager = tuned.eager._replace(
            one_shot_push_threshold=0,
            one_shot_pull_threshold=0,
            two_shot_pull_threshold=0,
            mc=tuned.eager.mc._replace(min_bytes=0, max_bytes=0),
            two_shot_push_threshold=0,
        )
        comm.config = tuned._replace(eager=eager)
        assert not comm.should_custom_ar(inp[0])
    finally:
        comm.config = tuned
    assert comm.should_custom_ar(inp[0])
    out_ref = inp.clone()
    dist.all_reduce(out_ref, group=nccl_group)
    torch.testing.assert_close(out_ref, _eager_all_reduce(comm, inp), atol=0, rtol=0)


@pytest.mark.parametrize(
    "num_blocks,use_register_cache,optimize_sync,tagged_packets,autotune,bidirectional",
    [
        (4, False, False, False, False, False),
        (4, False, True, False, False, False),
        (4, True, True, False, False, False),
        (1, True, True, False, False, False),
        (4, True, True, True, False, False),
        (1, True, True, True, False, False),
        (0, True, True, False, False, False),
        (0, False, False, False, False, False),
        (0, True, True, True, False, False),
        (0, True, True, False, True, False),
        (4, False, True, False, False, True),
        (4, True, True, False, False, True),
        (4, True, True, True, False, True),
        (0, True, True, False, True, True),
    ],
)
@torch.inference_mode()
def test_ring4_neighbor_only_graph_switching(
    num_blocks: int,
    use_register_cache: bool,
    optimize_sync: bool,
    tagged_packets: bool,
    autotune: bool,
    bidirectional: bool,
) -> None:
    """Graph changes, odd collective counts and zero/non-finite data reuse inboxes."""
    if int(os.environ.get("WORLD_SIZE", "0")) != 4:
        pytest.skip("Ring4 is defined only for four ranks")
    from sglang.srt.distributed.device_communicators.ring4_all_reduce import (
        Ring4AllReduce,
    )
    from sglang.srt.environ import envs

    group = _init_cpu_group_once()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    with (
        envs.SGLANG_RING4_ORDER.override("0,1,2,3"),
        envs.SGLANG_RING4_MAX_BYTES.override(128 * 1024),
        envs.SGLANG_RING4_NUM_BLOCKS.override(num_blocks),
        envs.SGLANG_RING4_AUTOTUNE.override(autotune),
        envs.SGLANG_RING4_BIDIRECTIONAL.override(bidirectional),
        envs.SGLANG_RING4_USE_REGISTER_CACHE.override(use_register_cache),
        envs.SGLANG_RING4_OPT_SYNC.override(optimize_sync),
        envs.SGLANG_RING4_USE_TAGGED_PACKETS.override(tagged_packets),
    ):
        comm = Ring4AllReduce(group, device)
    if comm.disabled:
        pytest.skip("Ring4 requires a local NVLink cycle")
    captures = []
    try:
        tile_bytes = (num_blocks or 4) * 128 * 16
        shapes = [
            (16, 1),
            (tile_bytes - 16, 1),
            (tile_bytes, 3),
            (tile_bytes + 16, 2),
            (4 * tile_bytes, 3),
            (4 * tile_bytes + 16, 1),
            (5120, 3),
            (20480, 2),
            (81920, 5),
            (131072, 1),
        ]
        if autotune:
            assert set(comm.tuned) == {5120, 20480, 40960, 61440, 81920, 122880}
            shapes.extend([(40960, 3), (61440, 2), (122880, 1)])
        for nbytes, calls in shapes:
            inp = torch.full(
                (nbytes // 2,), comm.rank + 1, dtype=torch.float16, device=device
            )
            assert comm.should_custom_ar(inp)
            dist.barrier(group=group)
            eager_out = comm.custom_all_reduce(inp)
            torch.cuda.synchronize()
            torch.testing.assert_close(
                eager_out, torch.full_like(inp, 10), rtol=0, atol=0
            )
            graph = torch.cuda.CUDAGraph()
            with comm.capture(), torch.cuda.graph(graph):
                # Rotate the slow rank between graph shapes; peers can enter
                # the same collective at different times during replay.
                torch.cuda._sleep(20000 * ((comm.rank + len(captures)) % 4))
                outputs = [comm.custom_all_reduce(inp) for _ in range(calls)]
            captures.append((graph, inp, outputs))

        if num_blocks == 0:
            # A single graph also switches between independent CTA geometries.
            # Both lanes keep their own epoch parity across this and the graphs
            # above; input views alias, while all peer inboxes must be disjoint.
            inp = torch.full(
                (131072 // 2,), comm.rank + 1, dtype=torch.float16, device=device
            )
            graph = torch.cuda.CUDAGraph()
            with comm.capture(), torch.cuda.graph(graph):
                torch.cuda._sleep(20000 * comm.rank)
                outputs = [
                    comm.custom_all_reduce(inp[: nbytes // 2])
                    for nbytes in (16, 32768, 32784, 131072, 81920, 20480, 32768)
                ]
            captures.append((graph, inp, outputs))

        # The small term survives only when ranks 0 and 1 cancel first.
        # Each CTA owns 1024 consecutive half elements per tile. All 20 KiB
        # candidates have even CTA counts, so parity repeats across tiles.
        tiny = 2**-14
        inp = torch.full(
            (10240,),
            (65504, -65504, tiny, 0)[comm.rank],
            dtype=torch.float16,
            device=device,
        )
        expected = torch.full_like(inp, tiny)
        if bidirectional:
            expected.view(-1, 1024)[1::2].zero_()
        torch.testing.assert_close(
            comm.custom_all_reduce(inp), expected, rtol=0, atol=0
        )

        patterns = [
            (0.0, 0.0),
            (float(comm.rank + 1), 10.0),
            # First-round FP16 accumulation would overflow before cancellation.
            (60000.0 if comm.rank < 2 else -60000.0, 0.0),
            (float("nan") if comm.rank == 0 else 0.0, float("nan")),
            (float("inf") if comm.rank == 0 else 0.0, float("inf")),
            (-float(comm.rank + 1), -10.0),
        ]
        for value, expected in patterns:
            # Switch backward and forward between different allocation/shape
            # graphs without resetting counters. Odd calls change epoch parity.
            for index in [*reversed(range(len(captures))), 0, len(captures) - 1, 1]:
                graph, inp, outputs = captures[index]
                inp.fill_(value)
                graph.replay()
                torch.cuda.synchronize()
                for output in outputs:
                    torch.testing.assert_close(
                        output,
                        torch.full_like(output, expected),
                        rtol=0,
                        atol=0,
                        equal_nan=True,
                    )

        nccl_group = _init_nccl_group_once()
        generator = torch.Generator(device=device).manual_seed(47 + comm.rank)
        for graph, inp, outputs in captures:
            inp.copy_(
                torch.randn(
                    inp.shape, dtype=inp.dtype, device=device, generator=generator
                )
            )
            reference = inp.float()
            dist.all_reduce(reference, group=nccl_group)
            graph.replay()
            torch.cuda.synchronize()
            for output in outputs:
                torch.testing.assert_close(
                    output, reference[: output.numel()].half(), rtol=1e-3, atol=1e-5
                )
        assert not comm.should_custom_ar(
            torch.empty(128 * 1024 // 2 + 8, dtype=torch.float16, device=device)
        )
        assert not comm.should_custom_ar(
            torch.empty(1024, dtype=torch.float32, device=device)
        )
        misaligned = torch.empty(1025, dtype=torch.float16, device=device)[1:]
        assert not comm.should_custom_ar(misaligned)
    finally:
        captures.clear()
        comm.close()


@pytest.mark.parametrize("bidirectional", [False, True])
@torch.inference_mode()
def test_ring4_hc_graph_matches_split_combine(bidirectional: bool) -> None:
    """Alternate ordinary and HC writes on the same counters and inboxes."""
    if int(os.environ.get("WORLD_SIZE", "0")) != 4:
        pytest.skip("Ring4 is defined only for four ranks")
    from sglang.kernels.ops.elementwise.hc_combine import (
        _hc_gate_partials,
        hc_combine_split,
    )
    from sglang.srt.distributed.device_communicators.ring4_all_reduce import (
        Ring4AllReduce,
    )
    from sglang.srt.environ import envs

    group = _init_cpu_group_once()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    with (
        envs.SGLANG_RING4_ORDER.override("0,1,2,3"),
        envs.SGLANG_RING4_MAX_BYTES.override(128 * 1024),
        envs.SGLANG_RING4_NUM_BLOCKS.override(4),
        envs.SGLANG_RING4_AUTOTUNE.override(False),
        envs.SGLANG_RING4_USE_REGISTER_CACHE.override(True),
        envs.SGLANG_RING4_BIDIRECTIONAL.override(bidirectional),
        envs.SGLANG_RING4_USE_TAGGED_PACKETS.override(False),
        envs.SGLANG_SM70_HC_COMBINE_NORM.override(False),
        envs.SGLANG_RING4_FUSE_HC_COMBINE.override(True),
    ):
        comm = Ring4AllReduce(group, device)
    if comm.disabled:
        pytest.skip("Ring4 requires a local NVLink cycle")
    try:
        for rows in (1, 4, 17, 24):
            x = torch.randn((rows, 2560), dtype=torch.float16, device=device)
            r = torch.randn((rows, 10240), dtype=x.dtype, device=device)
            n = torch.randn_like(r)
            w = torch.randn((4, 10240), dtype=x.dtype, device=device) * 0.02
            _hc_gate_partials(n, w)
            graph = torch.cuda.CUDAGraph()
            with comm.capture(), torch.cuda.graph(graph):
                partials = _hc_gate_partials(n, w)
                actual = comm.custom_all_reduce(x, hc=(r, partials))
            for _ in range(3):
                x.normal_()
                n.neg_()
                ref = hc_combine_split(comm.custom_all_reduce(x), r, n, w, 4, 2560)
                graph.replay()
                torch.testing.assert_close(
                    actual.view(torch.int16), ref.view(torch.int16), atol=0, rtol=0
                )
    finally:
        torch.cuda.synchronize()
        comm.close()


@pytest.mark.parametrize("capacity", [16, 128 * 1024])
@torch.inference_mode()
def test_ring4_tagged_counter_wrap_retires_inactive_tails(capacity: int) -> None:
    """An old large message must not satisfy a wrapped tag after small graphs."""
    if int(os.environ.get("WORLD_SIZE", "0")) != 4:
        pytest.skip("Ring4 is defined only for four ranks")
    from sglang.srt.distributed.device_communicators.ring4_all_reduce import (
        Ring4AllReduce,
    )
    from sglang.srt.distributed.device_communicators.ring4_utils import (
        ring4_workspace_size,
    )
    from sglang.srt.environ import envs

    group = _init_cpu_group_once()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    with (
        envs.SGLANG_RING4_ORDER.override("0,1,2,3"),
        envs.SGLANG_RING4_MAX_BYTES.override(capacity),
        envs.SGLANG_RING4_NUM_BLOCKS.override(4),
        envs.SGLANG_RING4_USE_REGISTER_CACHE.override(True),
        envs.SGLANG_RING4_OPT_SYNC.override(True),
        envs.SGLANG_RING4_USE_TAGGED_PACKETS.override(True),
    ):
        comm = Ring4AllReduce(group, device)
    if comm.disabled:
        pytest.skip("Ring4 requires a local NVLink cycle")
    captures = []
    try:
        for nbytes in (capacity, 16):
            inp = torch.full(
                (nbytes // 2,), comm.rank + 1, dtype=torch.float16, device=device
            )
            graph = torch.cuda.CUDAGraph()
            with comm.capture(), torch.cuda.graph(graph):
                torch.cuda._sleep(100000 * comm.rank)
                out = comm.custom_all_reduce(inp)
            captures.append((graph, inp, out))

        def replay(index, expected):
            graph, inp, out = captures[index]
            graph.replay()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(
                out, torch.full_like(inp, expected), rtol=0, atol=0
            )

        replay(0, 10)  # Leave tag=1 in the large message's tail.
        replay(1, 10)
        for generation in (1, 2):
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            values = (ctypes.c_uint64 * comm.num_blocks)(
                *([generation * 2**32 - 2] * comm.num_blocks)
            )
            # The u64 per-CTA counters occupy the allocation's final bytes.
            offset = (
                ring4_workspace_size(capacity, comm.num_blocks, True)
                - comm.num_blocks * 8
            )
            comm._lib.cudaMemcpy(
                ctypes.c_void_p(comm._allocation.value + offset),
                ctypes.cast(values, ctypes.c_void_p),
                ctypes.sizeof(values),
            )
            dist.barrier(group=group)
            replay(1, 10)  # low u32 = UINT32_MAX
            replay(1, 10)  # low u32 = 0: cleanup both banks, preserve dummy packets
            captures[0][1].fill_(10 * generation + comm.rank)
            replay(0, 40 * generation + 6)  # low u32 = 1 must carry fresh data
    finally:
        captures.clear()
        comm.close()


if __name__ == "__main__":
    # Only sweep the common world sizes (2, 4, 8, 16) by default: testing every
    # count in 2..16 serially overruns the per-file CI time budget, and numbers
    # in the middle are rare in practice. Use --num-gpu to exercise them
    # explicitly.
    multigpu_pytest_main(
        __name__,
        __file__,
        num_gpus=(2, 4, 8, 16),
        pre_launch_fn=_precompile_kernels,
    )
