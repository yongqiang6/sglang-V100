# Four-GPU NVLink ring all-reduce

This experimental CUDA SM70+ path handles small FP16 all-reduces on four GPUs
whose process-group ranks form a cycle. It is disabled by default. With
`CUDA_VISIBLE_DEVICES=0,1,5,4`, the default group-rank cycle `0,1,2,3` means the
physical cycle `0 -> 1 -> 5 -> 4 -> 0`.

The first round exchanges inputs on physical pairs `0 <-> 1` and `5 <-> 4`.
The second exchanges FP32 pair sums on `0 <-> 4` and `1 <-> 5`. Each rank maps
only its two neighbors. There are no diagonal GPU memory accesses, remote
atomics, or CUDA graph input registrations. Zero, NaN and infinity payloads
are independent of the sequence flags used for synchronization.

## Check correctness and measure graph latency

Run from the repository root, in the server's installed SGLang/CUDA environment:

```bash
CUDA_VISIBLE_DEVICES=0,1,5,4 \
torchrun --standalone --nproc-per-node=4 \
  scripts/v100/check_custom_all_reduce.py \
  --backend ring4 --layers 7 --benchmark-replays 200
```

For a comparable NCCL control, run the same command with `--backend nccl` and
`NCCL_P2P_LEVEL=NVL NCCL_ALGO=Ring NCCL_PROTO=LL` in the environment. The NCCL
control uses out-of-place NCCL without adding a clone kernel. The reported
`TIMING ... max_us` is the slowest rank's CUDA-event time per collective,
including inter-graph gaps; it is not an isolated kernel-duration measurement.
This latency probe intentionally reuses inputs (hot L2), matching back-to-back
NCCL microbenchmarks. For rotating-input measurements, the registered
`test/registered/kernels/benchmark/communication/bench_custom_all_reduce.py`
also includes `ring4` and `nccl-fp16` columns through the marker framework.
The script checks results before timing, logs each stage under
`/tmp/v100-custom-ar/`, and exits on a stage timeout (180 seconds by default).
Cold JIT compilation may need a larger `--stage-timeout`.

### Illegal instruction at the first eager all-reduce

The original patch used `fence.release.sys` in the shared
`sgl_kernel/distributed/ptx.cuh` helper. That standalone fence requires SM90+;
V100 is SM70. CUDA 12.8 ptxas accepted it for SM70, but the generated kernel
contained two instructions rejected by nvdisasm, matching the two publication
points. The helper now uses `fence.acq_rel.sys`, which supports SM70+ and
provides the required release ordering. The `st.release.sys` flag store and
`ld.acquire.sys` flag load are supported on SM70 and remain unchanged. See
the [PTX fence target requirements](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar).

Update the helper in the Python installation used by torchrun, then restart
all ranks. The JIT cache tracks transitive header contents and rebuilds the
module after this change. The fixed full kernel compiles and disassembles for
SM70, SM80 and SM90 with CUDA 12.8; GPU correctness and latency still require
the checks above.

The registered GPU test also exercises different graph shapes and odd call
counts, zero and non-finite inputs, FP16 pair-overflow cancellation, and fallback
eligibility:

```bash
CUDA_VISIBLE_DEVICES=0,1,5,4 \
python test/registered/kernels/ops/communication/test_custom_all_reduce.py \
  --num-gpu 4 -k ring4
```

## Enable for serving

Keep the original model, TP4, MTP and CUDA graph arguments. Add:

```bash
export CUDA_VISIBLE_DEVICES=0,1,5,4
export SGLANG_ENABLE_RING4_ALL_REDUCE=1
```

Do not pass `--disable-custom-all-reduce`. The new path does not require
`SGLANG_CUSTOM_AR_ALLOW_PCIE=1`; that flag belongs to the existing v2 path.
NCCL remains available for other collectives and unsupported all-reduces.

Optional knobs:

| Variable | Default | Meaning |
| --- | --- | --- |
| `SGLANG_RING4_ORDER` | `0,1,2,3` | Cyclic ordering of **group ranks**, not physical GPU IDs |
| `SGLANG_RING4_MAX_BYTES` | `131072` | Maximum FP16 input bytes; positive multiple of 16, at most 16 MiB |

Only four-rank, single-node groups with NVLink/P2P on every requested cycle edge
are enabled. Other tensors (dtype, contiguity, pointer/size alignment or byte
cap) fall through to the normal communication dispatcher. Initialization logs
`Ring4 enabled` with the selected neighbors and cap, or explains why the path
is disabled. The default cap uses about 1 MiB of workspace per rank.

Both rounds execute in one `ring4_all_reduce_kernel` launch. FP32 partials
preserve values that would overflow if the first pair sum were stored as FP16;
the final result is rounded to FP16. Reduction ordering can differ from NCCL,
so validate model outputs and MTP acceptance as well as throughput. Calls using
the same communicator must be ordered, including replays of different graphs
on different streams; concurrent independent calls need separate communicators.

No V100 numerical or performance result is claimed until the GPU checks run.
