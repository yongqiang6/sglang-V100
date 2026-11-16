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
| `SGLANG_RING4_NUM_BLOCKS` | `4` | Fixed CTA count per communicator, from 1 through 16 |
| `SGLANG_RING4_USE_REGISTER_CACHE` | `1` | Keep bounded small-message inputs and FP32 partials in registers |
| `SGLANG_RING4_OPT_SYNC` | `1` | Use the CTA-to-leader release and relaxed polling path |
| `SGLANG_RING4_USE_TAGGED_PACKETS` | `0` | Experimental u64 data/sequence packets, larger workspace and wire traffic |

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

## Compare the next optimization variants

The updated backend enables two independently switchable optimizations:

* `SGLANG_RING4_OPT_SYNC=1`: CTA producers synchronize before the leader's
  system-scope release store. This removes the extra per-writer fence. The
  receiver spins with relaxed loads, then performs a matching acquire before
  releasing its CTA; failed polls no longer invalidate L1 on SM70. Ordering
  relies on the CTA barrier preceding the release, as described in the
  [PTX memory model](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#release-and-acquire-patterns).
* `SGLANG_RING4_USE_REGISTER_CACHE=1`: small messages retain the input and FP32
  pair sums in registers, removing an input reread and both FP32 scratch
  accesses (5S logical local-memory bytes per rank for S input bytes). The
  neighbor payload is still 3S. At four CTAs, input sizes through 8 KiB use
  one vector per thread, through 32 KiB use up to four, and larger inputs use
  the original scratch loop. Both paths share the same workspace and counters.

Both settings default to 1 within the opt-in Ring4 backend. To reproduce the
previous implementation, set both to 0 and keep `SGLANG_RING4_NUM_BLOCKS=4`.
To isolate synchronization, enable only `SGLANG_RING4_OPT_SYNC`. Always restart
all ranks between variants. For each variant run:

```bash
CUDA_VISIBLE_DEVICES=0,1,5,4 \
torchrun --standalone --nproc-per-node=4 \
  scripts/v100/check_custom_all_reduce.py \
  --backend ring4 --layers 7 --benchmark-replays 200 --stage-timeout 360 \
  --bytes 5120 20480 81920 131072
```

`CONFIG` and `POLICY` log both switches and the fixed CTA count. Compare each
message size's `TIMING ... max_us` using identical settings. Then compare model
TPOT, tok/s and MTP acceptance on the same requests. Kernel duration includes
time waiting for other ranks; a reduction in protocol overhead need not remove
model-side arrival skew.

`SGLANG_RING4_NUM_BLOCKS` accepts 1 through 16 and defaults to 4. Try 1, 2 and
4 on the actual workload: fewer CTAs can reduce flag traffic but also reduce
payload parallelism. The count stays fixed for a communicator across all sizes
and graphs; changing it per call would invalidate inbox ownership. The register
thresholds are `blocks * 128 * 16` bytes for one tile and four times that for
four tiles. Changing the count requires restarting all ranks.

CUDA 12.8 compilation and disassembly passed on SM70, SM80 and SM90 for
1/2/4/8/16 CTAs, 0/1/4 register tiles and both sync modes (90 variants total),
with no stack, spills, traps or illegal instructions. At four CTAs on SM70 the
one/four-tile paths use 31/56 registers per thread. Updated GPU tests cover
dispatch boundaries, delayed ranks and graph switching. Dedicated GPU
correctness tests still need to run; subsequent user-supplied model performance
measurements are recorded below.

## Tagged packets: an opt-in latency experiment

The subsequent profile reports 2020 calls to the four-tile branch totaling
40.52 ms (20.06 us per call), and total GPU kernel time of 406.2 ms. The other
120 all-reduces from the earlier 2140-call profile are not included in that
branch statistic. The subsequently supplied full table adds 120 one-tile
calls totaling 8.51 ms (70.92 us each). Both branches total 49.03 ms / 2140
calls, or 22.91 us per call and 12.07% of cumulative GPU kernel time. Compared
with 63.16 ms in the previous version and 84.19 ms for the original NCCL run,
cumulative all-reduce time falls by 22.4% and 41.8%, respectively.

The one-tile branch accounts for 5.6% of calls but 17.4% of all-reduce time.
At four CTAs it covers messages through 8 KiB; its longer average is a clue
to different call-site arrival skew, not proof of a bandwidth bottleneck.
Embedding and MTP have possible small-message reductions, but assigning
these 120 calls requires call-site or multi-rank timeline evidence. Bringing
all 120 calls down to 20 us would remove about 6.1 ms (1.5%) from this
cumulative-kernel metric, not necessarily the same fraction of wall time.

Keep four CTAs for the first tagged comparison. Globally reducing to one CTA
shrinks the register threshold from 32 to 8 KiB, so every message currently
using the four-tile branch would fall back to scratch. Two CTAs shrink that
threshold to 16 KiB. Tuning the global count for the 120 small calls can
therefore change the dominant 2020-call path as well.

`SGLANG_RING4_USE_TAGGED_PACKETS=1` selects a separate protocol. Each aligned
u64 packet contains 32 bits of payload and a 32-bit sequence. A first-round
payload word contains two FP16 elements; a second-round word contains one
FP32 partial. Loads and stores both use `.relaxed.sys.global.v2.u64`. A
consumer checks both u64 elements' tags and uses the payload returned by
those exact loads, so no separate ready flag or acquire of unrelated data is
needed. The atomicity contract is per u64 element, not per 128-bit vector.
See the [PTX scalar/vector memory model](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#memory-operations-on-vector-data-types)
and [NCCL LL's data/flag packet design](https://github.com/NVIDIA/nccl/blob/master/src/device/prims_ll.h).

Normal calls retain only the final CTA barrier before updating counters.
There are no CTA barriers between the two exchanges. Each thread waits for
its own input and partial packets; empty CTAs exchange dummy packets in their
metadata slots to preserve both matchings across graph-size changes. Zero,
NaN and infinity remain ordinary payloads. FP32 partials are preserved.

The tradeoff is more traffic: first-round encoded input is 2S, second-round
encoded partials are 4S, for 6S per rank versus the separate-flag protocol's
3S. There is no FP32 scratch. With byte cap C and N CTAs, allocation size is
`align_up(12C, 128) + (4 * 128 + 8) * N`; the default is 1,574,944 bytes per
rank. This can help small latency-bound messages and hurt larger ones, so it
is disabled by default. The byte cap still refers to the original FP16 input.

The u64 call counter preserves epoch parity. Once its low 32 bits wrap, a
four-stage neighbor handshake drains the previous call, clears both packet
banks (including inactive tails) and dummy packets, and waits for every
matching CTA's cleanup before reusing them. Cleanup handshakes carry the full
u64 call number and occupy different bytes from dummy packets. Tag zero is
reserved for cleared storage; the wrap call uses UINT32_MAX in the other
epoch. This prevents an old large-message tag from falsely satisfying a new
large graph after many small graphs. Cleanup follows the same logical-vector
CTA ownership as data; a flat byte sweep would race other CTAs' new packets.

For an A/B comparison, first run the command above with the switch unset or
0, then restart all ranks and run:

```bash
CUDA_VISIBLE_DEVICES=0,1,5,4 SGLANG_RING4_USE_TAGGED_PACKETS=1 \
torchrun --standalone --nproc-per-node=4 \
  scripts/v100/check_custom_all_reduce.py \
  --backend ring4 --layers 7 --benchmark-replays 200 --stage-timeout 360 \
  --bytes 16 5120 20480 32768 81920 131072
```

`CONFIG` must show `tagged_packets=True`. The profile kernel name becomes
`ring4_all_reduce_tagged_kernel<...>`. Keep CTA count, cap and register-cache
settings identical for the first comparison. The sync switch only controls
the separate-flag protocol. Mode is fixed when the communicator allocates its
workspace; changing it requires restarting all ranks.

The existing GPU test now includes tagged graph switching, inactive CTAs,
non-finite values and FP16 overflow cancellation. A separate tagged test
replays large/small graphs across two simulated 32-bit tag wraps, including
the 16-byte workspace-cap boundary. These dedicated GPU correctness tests
still need to run; the user-supplied tagged performance result is below.

Validation completed locally: 15 tagged and six ordinary variants compiled
and disassembled on each of SM70/80/90 (63 total), with zero stack/spills and
no illegal instructions. The six ordinary SM70 instruction sequences match
the previous version. The full TVM-FFI exports compile against the pinned
headers. An abstract independent-vector model explored 15,676 states for
large/small/large and large/dummy/large calls without overwrites or deadlock;
negative controls detect single-bank reuse and skipped dummy handshakes.
These checks do not establish GPU execution correctness or performance.

## Tagged result for the supplied V100 workload

With four CTAs, the user measured the following profiles:

| Branch | Calls | Separate flags | Tagged packets | Mean before/after |
| --- | ---: | ---: | ---: | ---: |
| Four tiles | 2020 | 40.52 ms | 59.50 ms | 20.06 / 29.46 us |
| One tile | 120 | 8.51 ms | 6.71 ms | 70.92 / 55.92 us |
| All-reduce total | 2140 | 49.03 ms | 66.21 ms | 22.91 / 30.94 us |

The one-tile branch improves by 21.2%, but the dominant four-tile branch
regresses by 46.8%. Total all-reduce time increases by 17.18 ms (35.0%), and
cumulative GPU kernel time rises from 406.2 to 424.2 ms (4.4%). Other major
compute kernels remain close to the baseline. This experiment is a net
regression for this workload; use `SGLANG_RING4_USE_TAGGED_PACKETS=0`, retaining
register caching, optimized synchronization and four CTAs, then restart all
ranks. The experimental switch remains disabled by default in code.

The size-dependent result is consistent with the extra packet traffic and
polling work outweighing the synchronization savings in the larger branch;
it does not establish an isolated bandwidth bottleneck or exact crossover
size. Per-size microbenchmarks and cross-rank timelines are still needed.
Selecting tagged only for the one-tile calls would arithmetically combine to
47.23 ms, 1.8 ms below the baseline (about 0.44% of its cumulative kernel
time), but that is a hypothetical combination of separate runs. A real hybrid
implementation must keep each protocol's workspace and counters separate and
be measured as one run; changing only a per-call boolean on a shared workspace
would violate the different layout/counter contracts.
