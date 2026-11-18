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
| `SGLANG_RING4_NUM_BLOCKS` | `4` | `1..16`: fixed CTA count; `0`: 4 CTAs through 32 KiB, 16 CTAs above |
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

`CONFIG` and `POLICY` log both switches and the CTA workspace regions. Compare each
message size's `TIMING ... max_us` using identical settings. Then compare model
TPOT, tok/s and MTP acceptance on the same requests. Kernel duration includes
time waiting for other ranks; a reduction in protocol overhead need not remove
model-side arrival skew.

`SGLANG_RING4_NUM_BLOCKS` defaults to 4. Values 1 through 16 select one fixed
geometry across all sizes and graphs. Fewer CTAs can reduce flag traffic but
also reduce payload parallelism. The register thresholds are
`blocks * 128 * 16` bytes for one tile and four times that for four tiles.
Changing geometry on the same inbox would invalidate CTA ownership. The new
zero/auto mode therefore uses independent inboxes, as described below.
Changing the setting requires restarting all ranks.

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

## Automatic CTA selection for single-request and batched MTP

The supplied four-concurrent-request profiles used compact FP16 MoE partials:

| Metric | Fixed 4 CTAs | Fixed 16 CTAs |
| --- | ---: | ---: |
| Ring4 total | 177.30 ms / 2140 calls | 60.70 ms / 2140 calls |
| Dominant Ring4 branch | 172.17 ms / 2020 scratch calls | 58.03 ms / 2020 four-tile calls |
| Cumulative GPU kernel time | 828.7 ms | 716.8 ms |

Sixteen CTAs reduced cumulative Ring4 time by 65.8% and cumulative kernel time
by 13.5% for that four-request workload. The subsequent single-request results
do not establish a single-request advantage for four CTAs:

| Single-request run | Ring4 total | GPU kernel sum | Sum excluding Ring4 |
| --- | ---: | ---: | ---: |
| Explicit `3bc1df7926102ea12d201ac4be1e3a834dc3a399` retest, MTP 50%, 130 tok/s | 36.61 ms / 2140 calls | 397.6 ms | 360.99 ms |
| Earlier 4 CTAs, FP32 MoE partials | 49.03 ms / 2140 calls | 406.2 ms | 357.17 ms |
| New 4 CTAs, FP16 MoE partials | 186.89 ms / 2138 calls | 530.3 ms | 343.41 ms |
| New 16 CTAs, FP16 MoE partials | 182.10 ms / 2139 calls | 526.9 ms | 344.80 ms |
| New 4 CTAs, FP32 MoE partials restored | 196.00 ms / 2140 calls | 552.5 ms | 356.50 ms |

The matched FP16-partial runs are close for both CTA settings. Therefore the
earlier attribution of the single-request slowdown to sixteen CTAs is
withdrawn. Restoring FP32 partials also does not recover the older Ring4 time:
the new FP32 run spends 146.97 ms more in Ring4, while its other kernels total
only 0.67 ms less than the older FP32 reference. Gate/up plus its reduction is
40.42 ms with FP32 versus 28.50 ms with FP16, so the local storage optimization
has the expected compute-side benefit in these supplied profiles. It is not
enough to establish unprofiled end-to-end or all-rank benefit.

Ring4 includes waits for peer producers. The summaries cannot distinguish
slower peers, arrival skew, profiling effects and protocol/transport latency.
The persistent profile-time increase with partials off does not support
treating that switch as its sole cause. The user subsequently reported no
noticeable drop in actual output tok/s. This is qualitative rather than a
controlled throughput measurement, but it means an actual single-request
serving regression has not been established. Only the increase in measured
Ring4 kernel intervals is confirmed; profiler-period arrival skew or overhead
is a candidate explanation, not a proven cause.

Do not keep changing kernels solely to reduce this profile sum. First repeat
the same single-request and four-request workloads without profiling and
compare wall-clock output tok/s, TPOT and MTP acceptance. If that establishes
a material regression, use the existing model-free Ring4/NCCL probe under the
same idle-GPU conditions and timing method, then compare all four ranks'
timelines and kernel variants. A low standalone latency does not by itself
rule out communication/compute interactions in the model.

Auto mode below is a capacity-based experiment motivated by the four-request
profile improvement; it is not an established fix for the single-request
profile-time increase. Its end-to-end benefit, and the choice of four CTAs for
small messages, still need measurement in otherwise-matched unprofiled runs.

The explicit known-good commit retest measured 33.11 ms / 2020 four-tile
calls (16.39 us each), plus 3.50 ms / 120 one-tile calls (29.17 us each),
with single-request MTP 50% and reported 130 output tok/s. The later FP32
profile's 196.00 ms Ring4 sum is 5.35 times that interval, but actual output
tok/s for the later version under the same workload has not yet been supplied.
Do not convert that kernel-time ratio into a throughput regression claim.

The only committed changes after `3bc1df7` are `9b828c644a` (tagged packets)
and `72ec0320c3` (optional FP16 MoE partials). With tagged off, local CUDA 12.8
SM70 recompilation of individual JIT-style modules found all four pairs
`(blocks, tiles) = (4,1), (4,4), (16,1), (16,4)` identical between the baseline
and current ordinary branch in ELF `.text` bytes, including scheduling control,
and per-kernel `.nv.info` metadata. The one/four-tile kernels use 31/56 registers
and no stack or spills. Workspace sizing, default knobs and JIT compiler flags
also preserve the ordinary baseline configuration. Artifacts are in
`/tmp/ring4-baseline-3bc-compare/` on the development host. This verifies the
local compiler result, not the target machine's built modules or runtime.

The user reported that the intermediate commit `9b828c644a` matched the
`3bc1df7` result with tagged packets off. This narrows the comparison to
`72ec0320c3` and differences between the runs. With FP16 partials off, the
Python wrapper still allocates FP32 scratch and loads the revised CUDA
extension. Local CUDA 12.8 SM70 builds of the device code from each commit
produced identical machine-code bytes for all eight kernels used by the FP32
path, including the down kernels and both router kernels. The device-only
comparison does not exercise extension loading or graph replay.

Compare a clean `72ec0320c3` checkout with tagged packets and FP16 partials
off against the intermediate commit. Check the imported SGLang path and
startup settings, warm up the same workload, then measure output tok/s without
profiling before collecting an equivalent profile. The baseline lists 260
`fast_topk` calls while the later pasted summaries omit that row. A difference
in summary cutoff, workload or dispatch can account for the omission.

Use this opt-in mode to select from both measured geometries in one process:

```bash
export SGLANG_RING4_NUM_BLOCKS=0
export SGLANG_RING4_USE_REGISTER_CACHE=1
export SGLANG_RING4_OPT_SYNC=1
export SGLANG_RING4_USE_TAGGED_PACKETS=0
```

Messages through 32 KiB use four CTAs, and larger messages use sixteen. For
FP16 `[rows, 2560]`, each row is 5120 bytes: up to six rows select four CTAs;
sixteen/twenty rows (80/100 KiB) select sixteen. This follows the tensor's
actual byte size, including MTP verify rows and CUDA-graph padding, not a
request-count estimate. The input cap stays at 128 KiB by default. If it is
raised above that, messages beyond the sixteen-CTA register limit still use
the existing scratch path.

Each geometry has its own payload banks, flags and counters. Both regions
live in one zero-initialized cudaMalloc allocation, separated at 128-byte
boundaries; each rank still opens exactly its two neighbor IPC mappings.
The smaller region is capped at 32 KiB. At the default 128 KiB cap, untagged
auto mode uses 1,321,152 bytes (about 1.26 MiB) per rank, versus 1,050,640 bytes
for fixed four CTAs. A cap of at most 32 KiB allocates only the four-CTA region.
Kernel templates for all regions are loaded before graph capture. Per-call
selection reads host-known shape only, adds the same region offset to all
three mapped pointers, and captures the existing fixed-geometry kernel.
It neither resets counters nor changes a region's CTA ownership.

Restart all ranks, then first check the size boundary and graph transitions:

```bash
CUDA_VISIBLE_DEVICES=0,1,5,4 \
SGLANG_RING4_NUM_BLOCKS=0 \
torchrun --standalone --nproc-per-node=4 \
  scripts/v100/check_custom_all_reduce.py \
  --backend ring4 --layers 7 --benchmark-replays 200 --stage-timeout 360 \
  --bytes 5120 20480 32768 32784 81920 131072
```

Startup should report `blocks=0` and `regions=[(32768, 4), (131072, 16)]`;
the probe's `POLICY` includes each size's selected region. A model profile
should contain `<4,1,true>` / `<4,4,true>` for small messages and
`<16,4,true>` for the larger messages within the default cap. The registered
GPU test also switches geometry repeatedly inside one graph, as well as
between graphs with delayed ranks and odd collective counts, for both flag
and tagged protocols. These auto-mode GPU checks and model timings still need
to run on the target GPUs.

Local validation passed six CPU topology/layout/selection checks, including
every 16-byte-aligned size through 128 KiB and separate flag/counter ranges
for both protocols. Because this environment lacks PyTorch, only the test
harness base class was replaced with unittest's base; production utility
functions and CI registration were loaded from their source files. A further
84 host integration cases ran the real communicator constructor, environment
descriptors and kernel Python wrapper with CUDA/JIT/IPC boundaries stubbed:
fixed/auto geometry, both protocols, cache on/off, all three pointer offsets,
capacity arguments and initialization-time module preloading were checked.
Python lint/formatting and registered-test validation passed. These checks do
not execute CUDA or establish the auto-mode performance.
