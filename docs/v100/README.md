# SGLang on NVIDIA V100 (SM70)

This branch re-ports the V100 work from the `sglang-V100` fork (forked from
upstream `cdd06011a`, 2026-06-01) onto current upstream SGLang, layer by layer.
All seven steps are ported. Each step lists what was left out on purpose and
what still needs a V100 to validate.

| Step | Scope | Status |
| --- | --- | --- |
| 1 | Environment: CUDA 12.8 toolkit, torch cu126, dependency overrides, patched FlashInfer, Docker/host installer, environment check | Done |
| 2 | Base runtime: SM70 floor, `SGL_KERNEL_V100_ONLY` AOT build, FlashInfer SM<80 paths, `moe_sum_reduce` fallback | Done |
| 3 | Attention: TileLang prefill/decode behind `triton`, `page_size=16` default, Triton SM70 decode tuning, FP8 KV on SM70 | Done |
| 4 | GDN: TileLang linear-attention backend, Triton chunk retune, FP16 Mamba state on SM70 | Done |
| 5 | Quantization: Marlin-V100 GPTQ/AWQ/FP8; TurboMind FP16 MoE, block-FP8 W8A16 and AWQ W4A16; QPN8 FP8 decode | Done |
| 6 | Speculative decoding on upstream DFlash v2 / DSpark | Done (TileLang native verify not ported) |
| 7 | Qwen3.8 Flash Next (QSA, PLE, NVFP4), PCIe custom all-reduce, MiniMax-H3 on V100 | Done (fork decode kernels, QSA long-context decode pieces, W8A16 dense, prefill Marlin geometry and greedy TP top-1 ported) |

## Why CUDA 12.8 with torch cu126

- Upstream pins `torch==2.14.1`. The PyPI wheel is a CUDA 13.0 build compiled
  for `sm_75 sm_80 sm_86 sm_89 sm_90 sm_100 sm_120` only; CUDA 13 dropped Volta.
- PyTorch 2.14's `cu126` x86_64 wheel is built for
  `sm_50 sm_60 sm_70 sm_75 sm_80 sm_86 sm_90`, so it is the torch build used here
  (`https://download.pytorch.org/whl/cu126`).
- The toolkit (`nvcc`, used by the sglang-kernel build, FlashInfer JIT and
  TileLang JIT) is CUDA 12.8. Upstream pins `tilelang==0.1.12`, whose
  `tl_templates/cuda/common.h` has
  `static_assert(false, "tl::st_bulk_shared requires CUDA >= 12.8")` for older
  toolkits. nvcc 12.6 trips it in the host pass of `nvcc --shared`, which is
  how TileLang's `cython` execution backend builds; the SM70 GDN kernels use
  that backend, so they need nvcc >= 12.8. (The attention kernels use the
  default `tvm_ffi` backend, which compiles device code only and works with
  12.6.) CUDA 12.8 still targets `sm_70`; CUDA 13 does not.
  `check_v100_env.py` requires nvcc 12.8 or 12.9.
- Torch keeps its CUDA 12.6 runtime wheels. A 12.8 toolkit against a 12.6
  torch is a minor-version mismatch, which torch's extension builder accepts;
  use a driver that supports CUDA 12.8 (R570 or newer, still Volta-capable).
  This mix has not been run on a V100 yet.
- torch 2.14.1 pins `triton~=3.8.0`; its default `ptxas` is CUDA 12.9 and
  assembles `sm_70` (the bundled `ptxas-blackwell`, CUDA 13.3, does not and is
  only used for Blackwell).

## Install

Host (conda env `sglang-v100`, installs CUDA 12.8 under `/usr/local/cuda-12.8` if missing):

```bash
bash scripts/v100/install_v100.sh
```

Docker:

```bash
DOCKER_BUILDKIT=1 docker build -f docker/v100.Dockerfile -t sglang-v100 .
```

Both build the two external V100 kernel libraries, marlin_v100
(`scripts/v100/setup_v100_marlin.sh`) and the TurboMind SM70 extension
(`scripts/v100/setup_v100_turbomind.sh`); either script can be rerun on its
own in an activated environment. They install into the SGLang package, or into
`SGLANG_V100_EXT_DIR` when it is set (the image uses `/opt/v100-ext`); the
runtime searches both.

Validate an environment (add `--no-gpu` on a machine without a V100):

```bash
python scripts/v100/check_v100_env.py
```

## What the V100 environment changes

`scripts/v100/requirements.py` derives the dependency list from
`python/pyproject.toml`, so upstream pin bumps flow through automatically:

- Installed separately: `torch`, `torchvision`, `torchaudio` and `torchcodec`
  from the cu126 index at their pyproject pins (`requirements.py --torch-index`),
  `flashinfer-python` (v0.7.2 source + `patches/v100/flashinfer-0.7.2-sm70.patch`)
  and `sglang-kernel` (source build with `-DSGL_KERNEL_V100_ONLY=ON`). The PyPI
  `torchaudio` 2.11.0 and `torchcodec` 0.17.0 wheels link `libcudart.so.13` (and
  `libnvrtc.so.13`), which a cu126 install does not have; `check_v100_env.py`
  fails on any torch extension package that links a CUDA 13 library.
- Dropped (CUDA 13 or SM80+ only, imported lazily by SGLang): `flash-attn-4`,
  `humming-kernels`, `nvshmem4py-cu13`, `sgl-deep-ep`, `sgl-deep-gemm`, `sgl-flash-mla`.
- Rewritten: `cuda-python>=12.6,<13`, and every `[cu13]` extra is removed, so no
  `libcudart.so.13` lands next to torch's CUDA 12 runtime.
- `nvidia-nccl-cu13` is removed and torch's pinned `nvidia-nccl-cu12` reinstalled.

The FlashInfer patch (rebased from the fork's 0.6.12 patch onto v0.7.2):
accepts SM70 in `check_cuda_arch`, re-tunes the HMMA884 (SM70) FMHA-v2 kernel
specs for V100 shared memory, replaces `cuda::fast_mod_div` with plain division in
`fastdiv.cuh`, and gives `sampling.cuh` reduce functors for SM<75.
With v0.7.2's vendored CCCL, `sampling.cu`, `renorm.cu` and `fastdiv.cuh`
compile for `sm_70` (CUDA 12.6 and 12.8) with or without the last two hunks; only the
`check_cuda_arch` hunk is strictly required. The others are kept until a V100
run shows they can be dropped.

## What the runtime changes

- `model_runner_components/load_model_utils.py`: minimum compute capability is
  SM70 (was SM75); pre-SM80 GPUs still switch to float16.
- `kernels/aot/CMakeLists.txt`: `SGL_KERNEL_V100_ONLY=ON` builds one
  `sgl_kernel/sm70/common_ops` module for `sm_70` and skips FA3, FlashMLA,
  InfLLM-V2 and the SM80+ sources (`dsv4_norm_rope`, `es_*`,
  `fused_qknorm_rope_kernel`, `moe_sum_reduce`); their op registrations in
  `csrc/common_extension.cc` are guarded by the same macro.
- `sgl_kernel/load_utils.py` loads `sm70/` on SM70; `sgl_kernel/elementwise.py`
  keeps RMSNorm on the AOT kernels below SM80 (FlashInfer's CuTe-DSL norm uses `cp.async`).
- `layers/attention/flashinfer_backend.py`: below SM80 the wrappers get
  `backend="auto"` (FlashInfer still resolves it to FA2), which keeps SGLang's
  FA2-only fast prefill-plan paths off; decode tensor cores are off and
  `fast_decode_plan` is not installed during CUDA graph capture. These are the
  paths the fork saw crash on V100.
- `fused_moe.py`: below SM80 the Triton `moe_sum_reduce` replaces the AOT one.

Upstream already selects FlashInfer (or Triton) as the default MHA backend on
non-Hopper GPUs, so the fork's `server_args` default-backend change is not needed.

## Step 3: attention

The fork's standalone `tilelang_fa_v100` backend targeted the old CUDA-graph
API. Upstream gates many features on the backend *name* (`"triton"` appears in
hybrid-model, KV-dtype and model-override allowlists), so the port keeps the
name and changes what it builds on SM70:

- `layers/attention/tilelang_v100_backend.py`: `TileLangV100AttnBackend`
  subclasses `TritonAttnBackend`. Metadata, CUDA graphs, speculative verify, SWA
  and DCP stay on the inherited Triton code. It overrides only eager
  EXTEND/MIXED prefill (TileLang paged kernel; page table built from the
  physical slots `runner_ids.pack_read_stream` returns) and batch-1 grouped
  G6/D256 decode. Unsupported layers (SWA, logit cap, cross/encoder attention,
  MLA, other head dims) and any graph capture fall back to Triton.
- `attention_registry.create_triton_backend` builds it on SM70 when TileLang
  imports; `SGLANG_V100_DISABLE_TILELANG_ATTN=1` restores plain Triton.
- Resolution: SM70 defaults to `--attention-backend triton` and, with it,
  `--page-size 16`. `tilelang_fa_v100` / `flash_attn_v100` are deprecated
  aliases for `triton`.
- Kernels moved to `sglang/kernels/ops/attention/tilelang_fa_v100/` (TileLang)
  and `sglang/kernels/jit/csrc/attention/` (CUDA long-context decode, QSA
  combine). `T.gemm_v2` became `T.gemm` for tilelang 0.1.12.
- Triton decode/extend kernels take an `SM70_FP8` constexpr: FP8 KV (E4M3 or
  E5M2) is passed as bytes and decoded in-kernel, since Triton has no FP8
  operands on SM70. The grouped decode tile is 16 on SM70, and
  `TritonAttnBackend` raises `max_kv_splits` (up to 128, >=128 tokens per split)
  to fill 80 SMs.
- `runner/sm70_tilelang_warmup.py` compiles the prefill kernel for
  power-of-two batch sizes during runner warmup.
- The fork's `SGLANG_V100_*` / `SGLANG_SM70_QSA_COMBINE` knobs are registered in
  `environ.py` under "NVIDIA V100 (SM70)" with their old names. Boolean values
  now follow `EnvBool` (`true/1/yes/y`, `false/0/no/n`; `on/off` is no longer accepted).

Not ported: native linear speculative verify in the TileLang backend (see step 6).

E5M2 KV writes: `Tensor.to(torch.float8_e5m2)` rounds FP16 magnitudes above
57344 to infinity. On SM70 `MHATokenToKVPool` writes E5M2 through
`kernels/ops/kvcache/e5m2_satfinite.py`, a Triton cast that matches torch's
round-to-nearest-even bit for bit where torch stays finite and saturates
elsewhere (the fork's TurboMind-built CUDA writer, reimplemented without the
extension; the scatter stays the existing store kernel).

## Step 4: GDN (Qwen3.5 / Qwen3.6 linear attention)

Upstream reorganized GDN into per-mode kernels behind
`--linear-attn-{decode,prefill}-backend`, so the fork's hard-wired SM70 paths
become one more backend plus SM70 defaults:

- `layers/attention/linear/kernels/gdn_tilelang.py`: `TileLangGDNKernel`,
  selected with `--linear-attn-decode-backend tilelang` and/or
  `--linear-attn-prefill-backend tilelang` (SM70 only; other GPUs raise).
  Packed decode runs the persistent TileLang recurrence; decode calls carrying
  ReplaySSM ring caches, unpacked decode and target verify stay on Triton.
  Prefill runs the chunked TileLang kernels and, when the batch tracks Mamba
  prefix-cache states, returns the per-64-token checkpoints in the
  `[1, num_chunks, HV, V, K]` layout the tracker reads from Triton.
- Kernels live in `kernels/ops/attention/linear/gdn_tilelang_sm70.py` (packed
  decode) and `gdn_chunked_tilelang_sm70.py` (chunked prefill, K=V=128, FP16
  activations, FP16 or FP32 state pool). Their tuning knobs are
  `SGLANG_V100_GDN_*` in `environ.py`.
- Triton retune on SM70, kept for the default `triton` GDN backend:
  `chunk_delta_h.py` defaults to `BV=16`, 8 warps (the fork measured 12.6x over
  `BV=32`, 4 warps on Qwen3.6-27B TP4); `chunk_o.py` autotunes `BK`/`BV`/warps/
  stages on SM70 outside graph capture (the fixed H100 launch was 45% of V100
  prefill time). `SGLANG_GDN_CHUNK_H_*` still override.
- `configs/mamba_utils.py`: below SM80 the conv and SSM state default to FP16,
  since the model runs in FP16 and FP16 conv states cannot be written into a
  BF16 cache. `SGLANG_MAMBA_CONV_DTYPE` / `SGLANG_MAMBA_SSM_DTYPE` still win.

The fork's FP16-state verify fix and SM70 `BV=8` verify launch are ported with
speculative decoding (step 6); its Qwen3.8 QSA/HC fusions are not (step 7).

## Step 5a: Marlin GPTQ / AWQ on SM70 (marlin_v100)

SGLang's JIT Marlin kernels (dense GEMM, MoE GEMM, GPTQ/AWQ repack) compile to
empty bodies below SM80: on V100 they launch and write nothing. The fork's fix
is kept: the external [marlin_v100](https://github.com/zhinianqin/marlin_v100)
library (vLLM op schemas, real SM70 kernels), pinned and patched by
`scripts/v100/setup_v100_marlin.sh` (called from `install_v100.sh` and the
Docker image; `SGLANG_V100_EXT_DIR` adds a search directory). The patches:
C++20 for torch 2.14's headers (marlin_v100 targets torch 2.10), and the fork's
measured MoE CTA/split-K selections. The fork's bf16-compat patch is dropped; it
is only needed below CUDA 12.8.

- `kernels/ops/gemm/sm70_marlin_v100.py` loads `_sm70_marlin_v100_{dense,moe}.abi3.so`
  on SM70; `gptq_marlin_gemm`, `moe_wna16_marlin_gemm`, `gptq_marlin_repack` and
  `awq_marlin_repack` dispatch to it when both are loaded. The fork only routed
  MoE and FP8 dense layers; dense GPTQ/AWQ layers would still have hit the stub.
- marlin_v100 reads metadata in its own layout: scales in logical `[groups, N]`
  order and zero points as fp16 `zero_point * scale`. `marlin_utils`
  (`marlin_permute_scales`, `marlin_zero_points`, `awq_to_marlin_zero_points`,
  `moe_awq_to_marlin_zero_points`) emit that layout on SM70, and `is_zp_float`
  follows the zero-point dtype.
- It skips MoE blocks with a negative expert id without writing their rows, so
  on SM70 a caller-provided output is zeroed when `zero_inactive_output` is set.
- `gptq_marlin` / `awq_marlin` report SM70 as supported when the library is
  loaded, so `gptq`/`awq` checkpoints are promoted as on SM80+, except act-order
  (`desc_act`) GPTQ, which marlin_v100 rejects. NVFP4 Marlin runs on SM70 (see
  step 7); MXFP4 Marlin raises there.
- `fused_marlin_moe` uses the Triton `moe_sum_reduce` below SM80.
- FP8 checkpoints: `Fp8Config` admits SM70 and FP8 linear layers auto-select
  weight-only FP8 Marlin (`can_auto_enable_marlin_fp8`) when marlin_v100 is
  loaded; the fork reached the same state through a generic loader bypass. FP8
  MoE layers are not supported on SM70 (no Triton FP8 there; the fork did not
  target them either).
- Kernel limits on SM70: FP16 activations/outputs only, `size_n % 64 == 0`,
  `size_k % 32 == 0`, groups -1/32/64/128 (FP8: -1/128).

Triton fused MoE: the fork's tuned `E=256,N=128,device_name=Tesla_V100-SXM2-32GB`
config (FP16 Qwen3.6 MoE) is kept under `triton_3_5_1/`, where it was measured;
upstream's lookup falls back to it on triton 3.8. The fork's `SGLANG_MOE_BLOCK_*`
sweep variables are not ported; tune with `benchmark/kernels/fused_moe_triton/`.

## Step 5b: TurboMind SM70 GEMMs and QPN8

The fork's fastest V100 paths use LMDeploy TurboMind GEMMs (built from
1Cat-vLLM's SM70 port) instead of Marlin. `setup_v100_turbomind.sh` builds them
as one torch library, `_sm70_turbomind_v100.so` (`torch.ops.sglang_sm70_turbomind`),
from pinned sparse checkouts of 1Cat-vLLM (`6ada86ed`) and CUTLASS v4.4.2
headers, plus the fork's two sources kept in
`kernels/jit/csrc/sm70_turbomind/`. `kernels/ops/gemm/sm70_turbomind.py` loads
it on SM70 only; without it every layer below keeps its Marlin or Triton path.

- FP16 MoE (`quantization/sm70_fp16_moe.py`): unquantized FP16 `FusedMoE`
  layers take TurboMind's grouped GEMM (gate/up interleaved at load, fused
  gated SiLU, permute/unpermute from the same library). It covers the contract
  the fork validated: gated SiLU, no bias, no clamps or `gemm1_alpha`, router
  weights applied after the experts, `routed_scaling_factor` 1 and no expert
  parallelism or A2A backend. Other layers stay on Triton.
  `SGLANG_SM70_FP16_MOE=0` disables it.
- Block-FP8 linear (`quantization/sm70_turbomind_fp8.py`): `[128, 128]`-block
  FP8 checkpoints run TurboMind W8A16 instead of FP8 Marlin
  (`SGLANG_SM70_FP8_BACKEND=auto|turbomind|marlin`; `turbomind` fails if it
  cannot be used). For the measured Qwen3.8-27B-FP8 TP4 shapes, decode
  (M <= 8) uses QPN8 and prefills of `SGLANG_SM70_FP8_PREFILL_MIN_TOKENS`
  (3920) tokens or more dequantize into a shared 85 MiB workspace and run a
  dense FP16 GEMM. `SGLANG_SM70_FP8_DECODE_QPN8`, `SGLANG_SM70_FP8_QPN8_FASTDEC`
  and `SGLANG_SM70_FP8_PREFILL_EXACT_DENSE` turn those off.
- QPN8 (`kernels/ops/gemm/sm70_qpn8.py`, `kernels/jit/csrc/gemm/sm70_fp8_qpn8_decode.cu`,
  adapted from [v100-skinny](https://github.com/dnv2003/v100-skinny), MIT):
  streams packed E4M3 codes and decodes them into `mma.sync.m8n8k4` operands.
  JIT-built on first use.
- AWQ (`quantization/sm70_turbomind_awq.py`): with the library loaded,
  `AWQConfig` admits SM70, and both the AWQ and AWQ-Marlin linear kernels
  repack group-32/64/128 weights once for TurboMind W4A16; selected
  Qwen3.6-27B-AWQ TP4 shapes run 4096-token prefill chunks as dequantize plus
  dense GEMM. `SGLANG_SM70_AWQ_TURBOMIND` / `SGLANG_SM70_AWQ_PREFILL_EXACT_DENSE`
  turn them off. AWQ MoE layers stay on marlin_v100.

Not ported: the fork's fused gated-SiLU epilogues for FP8 `gate_up_proj`
(QPN8 and TurboMind W8A16), which make the linear return `silu(gate) * up` and
need the model's MLP to skip its own activation; and its TurboMind E5M2 KV
writer, which step 3 replaced with a Triton cast.

## Step 6: speculative decoding

Most of the fork's speculative commits backport upstream work (DFlash v2, relay
and WAR-barrier refactors) that current upstream already has. Ported deltas:

- GDN target verify with an FP16 state pool (SM70's default) now reloads each
  draft token's stored FP16 state before the next step, matching decode, which
  persists FP16 after every token. It used to carry the FP32 accumulator
  through the chain and could accept tokens decode would not produce. Upstream
  already rounds BF16 state when matching the CuTeDSL decode; that is unchanged.
- SM70 verify launch for Qwen3.6-27B TP4 MTP (`N=1, H=4, HV=12, K=V=128`,
  2 or 4 draft tokens): `BV=8` (192 CTAs instead of 48), bit-identical to BV=32.

Not ported, by design:

- The fork's lazy `TRTLLMMLABackend` import in `eagle_worker_v2`: it worked
  around a FlashInfer older than the MLA backend expected. The port builds the
  FlashInfer version upstream pins, so the module-level import is unchanged.
- The fork's DFlash sampling changes (penalties, min-p, seeded coins): they are
  model-agnostic and written against the fork's DFlash, which upstream's
  DFlash v2 has since replaced; they are not V100 adaptations.
- Native linear verify and the long-context DFlash paths in the TileLang
  attention backend. Upstream runs target verify inside CUDA graphs, where the
  ported backend uses the inherited Triton path; the fork's TileLang verify
  kernel still compiles for `sm_70` (step 3), but switching verify to it needs
  a V100 to check it against Triton first.

## Step 7: Qwen3.8 Flash Next and MiniMax-H3

Upstream now ships Qwen3.8 Flash Next (`models/qwen4_exp.py`, MTP, PLE), so this
step is the fork's SM70 deltas on top of it. MiniMax-H3 is a diffusion model
(`multimodal_gen`).

- NVFP4 on SM70: upstream already falls back to weight-only FP4 Marlin below
  Blackwell (SM80-99). `fp4_utils.nvfp4_uses_marlin` extends that to SM70 when
  marlin_v100 is loaded (FP4 GEMM `auto` backend, the NVFP4 MoE Marlin fallback
  and `ModelOptFp4Config`'s capability floor). The rest of upstream's FP4 Marlin
  prep already produces marlin_v100's layout: logical scales on SM70 and the
  same S0E5M3 scale encoding as the fork's SM70 helper. The one difference is
  the global scale, which marlin_v100 reads as FP32 (one per expert for MoE);
  on SM70 it is computed from the FP32 checkpoint value. FP16 activations only
  (always the case on V100).

- NVFP4 MoE memory on SM70: a Marlin expert takes exactly the bytes of its
  checkpoint layout, so SM70 repacks the expert weights and block scales back
  into the loaded storage instead of building new tensors. With upstream's
  out-of-place repack, Qwen3.8 Flash Next ran out of memory on 32 GiB V100s at
  TP4 during this step: allocated memory rose from 21.8 GiB after loading to
  31.1 GiB. The per-layer allocation sizes in that log show the old expert
  tensors were not being released. Repacking in place leaves no second copy to
  hold. SM70 also skips the swizzled block-scale placeholders, which only
  FlashInfer reads (2.1 GiB per GPU for that model at TP4); the fork freed the
  same placeholders after loading.

- PCIe custom all-reduce: upstream disables custom all-reduce above two GPUs
  without full NVLink. `SGLANG_CUSTOM_AR_ALLOW_PCIE=1` keeps it (V100 PCIe
  cards, or SXM2 boards whose GPUs are not all NVLink peers) and restricts
  `CustomAllReduceV2` to one-shot push for messages up to
  `SGLANG_CUSTOM_AR_PCIE_MAX_BYTES` (128 KiB, decode-sized); pull and two-shot
  modes are off and larger messages use NCCL. Off by default, as in the fork.
  Until the fix that made the opt-in reach `CustomAllReduceV2`, setting it
  only logged a line and all-reduces stayed on NCCL. It has since run on 4x
  V100 PCIe (one-shot push inside CUDA graphs).
- MiniMax-H3 (`multimodal_gen`):
  - On SM70, `validate_server_args` runs every BF16 component (DiT, VAEs, text
    encoders) in FP16 and keeps FP32 ones; an explicit BF16
    `--component-precisions` entry is rejected.
  - `--attention-backend tilelang_fa_v100` selects a diffusion backend whose
    packed varlen attention for FP16, non-causal, head-dim-128 inputs (H3's
    contract) runs the fork's TileLang kernel
    (`kernels/ops/attention/tilelang_dense_varlen_sm70.py`); every other call
    is SDPA. It resolves to SDPA on other GPUs.
  - `--quantization v100_w4a16_awq` quantizes the rank-local DiT linear
    weights online (round-to-nearest, asymmetric UINT4, group 128, AWQ
    layout) and runs them on TurboMind's W4A16 GEMM; `--quantization
    v100_w8a16` stores per-channel INT8 and dequantizes for cuBLAS. Both load
    the DiT in FP16 (`QuantizationConfig.requires_fp16_source`), honor
    `--quantization-ignored-layers` and saturate FP16 overflow. The deployment
    command is in the MiniMax-H3 cookbook page.

### Qwen3.8 Flash Next on SM70

Its full-attention layers use QSA sparse attention, which upstream serves with
FlashAttention (FA2 is SM80+, FA4 is Hopper/Blackwell) and FP8 indexer
GEMMs, none of which run on Volta. The fork's SM70 routes are ported onto
upstream's QSA code; the routing lives in
`layers/attention/qsa/sm70.py`:

- Prefix-free prefills up to `SGLANG_SM70_QSA_DENSE_PREFILL_MAX_TOKENS`
  (8192) tokens run dense causal attention with the TileLang D256 kernel; the
  indexer still compresses keys but skips the selection. The fork measured the
  sparse Triton gather at 29.5 ms per layer against 3.55 ms dense (4K tokens,
  TP4). Longer prefills stay sparse (Triton).
- When `--context-length` fits that threshold and the cache is E5M2, decode
  reads the paged cache densely (TileLang grouped decode). FP16 caches stay
  on the direct-cache route below: `can_use_dense_decode` is E5M2-only.
- Otherwise prefill with a cached prefix (one request), decode and MTP verify,
  at the exact TP4 shape (6 query heads, 1 KV head, head dim 256) with an E5M2
  or FP16 cache, read the selected keys from the cache with the fork's CUDA
  kernels: E5M2 is dequantized during the load, FP16 is copied directly.
  Set `--kv-cache-dtype auto` for FP16 or `fp8_e5m2` for E5M2; an A/B on a V100
  is still needed to pick the default.
- Any other decode runs upstream's Triton packed-decode kernel instead of
  FlashAttention, as on ROCm.
- The indexer runs FP16 (Volta's MMA is FP16-only): `--qsa-indexer-dtype auto`
  resolves to float16 and the other values raise. Decode pads index heads to
  16, except at the TP4 shape (4 heads, dim 128), where the fork's CUDA scorer
  reads them unpadded.
- Pages are 16 tokens (64 elsewhere), so a ratio-4 compressed page is 4 rows,
  which the TileLang scorer now accepts on SM70.
- Long-context indexer and top-k decode: `fast_topk` uses the fork's V2
  8-way bank-replicated histograms, with an 80-SM multi-CTA split-K path for
  batches up to 32 and score widths of 4096 or more (`SGLANG_FAST_TOPK_SPLITK=0`
  restores the single-CTA path), an FP16 input path via `fast_topk_f16`, and
  `SGLANG_FAST_TOPK_V2=0` to restore the previous 1024-thread single-CTA
  kernel (FP16 scores are cast to FP32 for that fallback). The SM70 indexer
  scorer groups whole target-verify rows (`draft_token_num` 4 or 8) into the
  native `hmma.884` four-warp kernel (`SGLANG_SM70_IDX_WMMA_LEGACY=1` restores
  row-wise scoring). The native QSA split combine accepts up to 256 rows for 4
  or 6 heads, with an optional fused sigmoid gate variant;
  `SGLANG_SM70_QSA_COMBINE_MAX_BATCH=64` restores the previous 64-row bound
  and `SGLANG_SM70_QSA_COMBINE=0` falls back to the TileLang combine.
- PLE: the N-gram table is offloaded to host memory by default even at FP16
  (it does not fit a 32 GB V100 next to the weights), and the host gather
  decodes its FP8 bytes as Triton's software `fp8e4b15` times 256, which is
  exact for every finite E4M3 code. HC and PLE tensors use FP16. The pinned
  host gather runs a persistent CTA-capped grid (8 CTAs up to 512 rows, 32 up
  to 4096, 48 above) and masks out-of-shard ids so small decode/verify gathers
  do not flood the SMs or read other TP ranks' host rows. The FP16 PLE gate
  reduction (`fused_qwen4_gate_reduce`, fusing the K*Q dot, ReLU gate and
  value broadcast) runs for both decode and target verify, and the target
  verify short convolution (`fused_qwen4_verify_conv`) accepts FP16 state and
  intermediate caches; both mirror eager FP16 rounding.
- Opt-in W8A16 dense (`SGLANG_SM70_W8A16_DENSE=1`, off by default): after
  loading, qualifying FP16 dense projections (`in_proj_qkvz`, `out_proj`,
  `qkv_proj`, `o_proj`, `shared_expert.gate_up_proj`,
  `shared_expert.down_proj`) and the hyper-connection mix down/up weights are
  quantized in place on GPU to symmetric per-row INT8 stored as uint8 with
  FP16 row scales, halving their HBM traffic and VRAM. The
  `sm70_w8a16_dense` extension provides GEMV, small-N split-K, small-K, wide-K
  HMMA (N>=16384, K%128==0), software-pipelined HMMA for 5..64 rows, fused HC
  down/up and a dequantize-plus-cuBLAS fallback above 64 rows; the DFlash2
  draft candidate selector can build a quantized copy of the local target
  `lm_head` shard for rows up to 64 (target verification stays FP16). The
  extension builds under `SGLANG_SM70_W8A16_BUILD_DIR`.
  `SGLANG_SM70_W8A16_HMMA_MIN_M` (default 5) is the lowest row count routed to
  the HMMA kernels instead of GEMV/HC-small; set it to 4 to send a single
  request's MTP verify rows through HMMA for A/B measurement. HMMA launches of
  up to eight rows use one m-block (8 rows) instead of two (16 rows), halving
  the padded tensor-core work for 5..8 rows. Fork measurements on
  4x V100 32 GB at TP4: ~1.22 GB/GPU freed, C16 +8%, Code-Edit C4 +12.3%;
  V100 accuracy, acceptance and speed still need an A/B here.

The deployment command is in the Qwen3.8 Flash Next cookbook page. Upstream
already initializes the offloaded table on the meta device, so the fork's
transient-VRAM fix (`qwen4_exp_v100.py`) is not needed.

MTP checkpoint loading selects only the shards needed by the draft model:
`Qwen4ExpForCausalLMMTP` declares `checkpoint_weight_prefixes = ("mtp.",)` and
`model_loader/shard_selection.py` keeps the indexed safetensors shards holding
those weights. Missing indexes fall back to the ordinary loader, while an
index that names an unavailable shard fails loudly. Target embeddings and the
LM head are shared by the worker after loading.

Ported from the fork's decode-speed work: the NVFP4 MoE decode kernel and its
top-10 router (`kernels/ops/moe/sm70_nvfp4_moe_decode.py`; the fork's CUDA
source, only clang-formatted). At the TP4 decode shape (at most 4 tokens, 512 experts, top-10,
hidden 2560, expert slice 160) the Marlin runner and `fused_topk` use them in
place of Marlin and the Triton router; anything else, or a failed build, stays
on those. They read the Marlin-repacked weights and SM70 scale bytes that
upstream's prep produces, which match the fork's for FP16 (same marlin_v100
pin and repack, same scale encoding, a scale factor of 1). The extension builds
at first use under `SGLANG_V100_DECODE_CUDA_BUILD_DIR/nvfp4_moe`;
`SGLANG_V100_NVFP4_MOE_DECODE=0` turns it off.

Also ported, with the fork's CUDA sources (clang-formatted only) behind new
hooks in upstream's restructured code:

- Dense GEMV and few-row GEMM (`kernels/ops/gemm/sm70_dense_gemv.py`): FP16
  projections at one row, and at two to seven rows for MTP verify, for the
  fork's measured TP4 shapes (attention and GDN projections, shared expert,
  router, LM head shard). The two-to-seven-row kernels use the fork's V2
  layout: hoisted weight FP16-to-FP32 conversion, streaming `__ldcs` weight
  loads, 8/16/32/64/128/256-lane K parallelism with cross-warp reduction,
  optional two-row weight reuse and prefetch; rows 3/5/6/7 reuse the tuned
  four-row launch geometry. `UnquantizedLinearMethod` and the LM head take
  them for bias-free, aligned inputs; other shapes stay on cuBLAS.
  `SGLANG_SM70_DENSE_GEMV=0` turns them off.
- Hyper-connection mix (`sm70_hc_mix.py`): down projection with SiLU, then an
  up projection fusing sigmoid, multiply and the stream mean, in place of the
  persistent Triton mix, which is pathologically slow on SM70. From two rows
  up the down projection also computes the combine's inject-gate partials.
- Qwen projections (`sm70_qwen_fusions.py`): the shared expert's gate_up with
  SiLU-and-mul, the GDN qkvz + ba projections in one launch at decode, and at
  MTP verify both projections written straight into the split GDN inputs. The
  two-to-seven-row GDN projection uses the V2 128-thread/64-lane kernel with
  shared-memory cross-warp reduction and streaming weight loads.
- GDN decode (`kernels/ops/attention/linear/sm70_gdn_decode.py`): one-warp
  CUDA kernels for packed single-step decode (1 to 8 rows) and MTP target
  verify (draft chains with per-step FP16 state snapshots), replacing the
  Triton GDN decode and verify kernels at the exact layouts. Tree verify,
  masked/ring writes, non-FP16 states and other wide shapes stay on Triton.
  `SGLANG_SM70_CUDA_GDN_DECODE=0` restores the Triton paths. Target verify
  now slices the padded intermediate-index table to the request count it
  indexes; without that, the real GDN verify path missed the SM70 kernel.
- GDN v6 verify fusions (`SGLANG_SM70_GDN_VERIFY_CONV_MW`,
  `SGLANG_SM70_GDN_REPLAY_SSM`, both on by default): for linear chains of one
  to four requests and one to four draft tokens with FP16 state, a multi-CTA
  kernel fuses conv1d, the per-step conv-window cache and the GDN verify,
  removing the Triton conv update launch per layer. Verify writes 1 KiB
  compact FP32 records per step instead of full FP16 state snapshots; commit
  replays them with the exact FP16 rounding sequence into the accepted slot
  (plus the interval-crossing track slot) and copies the accepted conv window
  through the deduplicated view strides. Tree verify, other state dtypes,
  other shapes and ReplaySSM ring modes keep the Triton paths and full
  snapshots.
- MTP draft preparation: `qwen4_exp_mtp.py` routes the bias-free FP16
  `fc_embedding` and `fc_hidden` projections through `sm70_dense_gemv`, and
  `eagle_prepare_for_decode` stages both page-aligned KV length vectors
  through one contiguous 4-slot pinned host ring buffer and one async copy
  instead of two synchronous pageable copies.
- MTP local top-1 (`speculative/sm70_draft_top1.py`, opt-in with
  `SGLANG_SM70_MTP_LOCAL_TOP1=1`): for native Qwen4 MTP with ordinary TP,
  `topk=1`, the full vocabulary and no rejection sampling, the draft LM head
  keeps FP16 rank-local logits and exchanges only each rank's best (logit,
  global id) pair, then picks the lowest id on ties. This port uses the
  existing TP all-gather exchange; the fork's NVLink P2P variant is not
  available in this tree.
- Greedy prompt lookup (`speculative/prompt_lookup.py`, opt-in with
  `SGLANG_SM70_PROMPT_LOOKUP=1`, off by default): for native Qwen MTP-3/4 on
  SM70 with top-k one, no adaptive speculation or rejection sampling and
  `pp_size=1`, each greedy request in a decode batch keeps its own eight-token
  suffix index over the prompt n-grams. If every row's suffix matches, the
  three-token lookup proposals replace the whole MTP draft chain and skip its
  CUDA graph; if only some rows hit, the MTP draft still runs for the batch and
  the hitting rows' draft tokens are overridden. Grammar batches fall back to
  ordinary MTP, and multimodal requests or requests with sampling
  `custom_params={"prompt_lookup": false}` are excluded per row. The target
  verifier, state commit and draft extend are unchanged; CPU history advances
  from verified GPU outputs through one pinned async copy per batch, and
  prefill discards only the prefilled requests' state.
- The PLE gate/value kernel's FP16 branch, which reproduces eager FP16
  rounding, on SM70 only (BF16 code generation is unchanged).

`SGLANG_SM70_QWEN_FUSIONS=0` turns off the last three. Left out on purpose:
the fork's shared-expert gate kernel (upstream fuses that gate already) and
its GDN QKV-prefix reuse (upstream's fused ratio-three split replaces it).
Two smaller pieces from the fork:

- Prefill MoE geometry (`sm70_marlin_v100.py`): two NVFP4 prefill shapes, the
  512 to 2048 token gate/up GEMM and the down GEMM of a 4096-token chunk, launch
  with the fork's tuned CTA geometry through marlin_v100's
  `SM70_MARLIN_MOE_*` overrides, cleared again for every other shape. Decode
  shapes already use the geometry compiled into marlin_v100. Setting any of
  those variables yourself turns this off.
- Greedy TP top-1 (`layers/greedy_tp_top1.py`, opt-in with
  `SGLANG_V100_GREEDY_TP_TOP1=1`): when every request is greedy and nothing
  reads the logits (no logprobs, penalties, grammar, logit bias or custom
  processor), each TP rank exchanges its best (logit, token id) pair instead
  of all-gathering the vocabulary logits. The result is the exact argmax, with
  the lowest id on ties. It runs on eager steps only, never inside a CUDA
  graph. Target verify of EAGLE/MTP `topk=1` chains also takes it, since
  verification only needs the target argmax; `eagle_sample` then commits the
  returned ids without materializing logits. Trees, other speculative
  algorithms, sampling batches and graph replays keep the full-logits path.

Verify steps of two to seven rows stay on these paths in one launch: the
few-row GEMM, the hyper-connection mix and inject gates, the GDN projections
and verify launch, the NVFP4 MoE kernel with its router, and the QSA split
combine. Rows are requests times draft tokens. QSA rejects more draft tokens
than its compress ratio, so Qwen3.8 Flash Next stops at four
(`--speculative-num-steps 3 --speculative-num-draft-tokens 4`); the other row
counts come from fewer draft tokens or several requests. The fork ran and
measured two and four rows only; the others reuse the four-row launch
configurations.

Concurrent requests multiply the verify rows (requests x draft tokens), past
what one launch of those kernels takes. Three of them cover such batches, none
measured on a V100 yet, each with a switch for A/B runs:

- The NVFP4 MoE kernel and its router take up to 64 rows; they are indexed by
  route, so they scale with the rows as Marlin does.
  `SGLANG_V100_NVFP4_MOE_DECODE_MAX_TOKENS=7` restores Marlin above seven rows.
- The hyper-connection mix takes up to 64 rows, in place of the persistent
  Triton mix. From 8 rows (`SGLANG_SM70_HC_MIX_GEMM_MIN_ROWS`) it runs as two
  cuBLAS FP16 GEMMs, which use the tensor cores with FP32 accumulation, and
  the combine computes its own gates. The row kernels accumulate on CUDA
  cores: profiles of 4 requests x 4 draft tokens on V100 put them at about
  8 us per row and mix in 4-row launches and 10 us in 16-row launches, a
  quarter to a third of the GPU time. `SGLANG_SM70_HC_MIX_GEMM_MIN_ROWS=65`
  keeps batches on the row kernels (`SGLANG_SM70_HC_MIX_LAUNCH_ROWS` rows per
  launch, 7 to 16), and `SGLANG_SM70_HC_MIX_MAX_ROWS=7` turns the batched
  path off. On the same V100 workload the GEMMs took about 17 us each, and
  the GPU time of 20 decode steps fell from 997 ms to 813 ms.
- The GDN verify projections can run the same way, but stay off by default:
  cuBLAS reads those weights once for the whole batch.
  `SGLANG_SM70_GDN_PROJ_MAX_ROWS=32` tries it.
- Opt-in HC decode fusions: `SGLANG_SM70_HC_COMBINE_NORM=1` fuses the gate
  combine with the following per-branch Gemma RMSNorm in one SM70 kernel;
  `SGLANG_SM70_SHARDED_HC=1` shards the FP16 mix across four TP ranks (one
  stream per rank, up to eight rows), with partials summed by the TP
  all-reduce (the ring4 communicator with `SGLANG_ENABLE_RING4_ALL_REDUCE=1`).
  `SGLANG_SM70_PAIR_SHARDED_HC=1` is the two-way neighbor-pair compromise:
  each rank keeps half the HC mix weights, saving about 0.6 GB/GPU at the
  default 95 modules. Even positions in `SGLANG_RING4_ORDER` own streams 0-1
  and odd positions own 2-3. By default each mix uses one packed TP
  all-reduce **per projection** for up to 256 rows. Larger prefill
  chunks gather the partner half over neighbor CUDA IPC into a shared
  full-weight scratch and reuse `hc_mix_gemm`. It requires TP4, `pp_size=1`,
  no DP attention or MoE A2A, works with W8A16 dense (pair-sharded HC takes
  precedence over W8A16 HC), and is off by default. The three HC paths require
  the exact FP16 HC shape; `SGLANG_SM70_SHARDED_HC` keeps the full weights for
  rows above eight.

The native QSA split combine accepts up to 256 rows and 4 or 6 heads
(including an optional sigmoid gate); the draft's FP16 MoE keeps buffers for 64
rows, which is 16 requests x 4 draft tokens. The few-row GEMM stays at seven
rows; larger batches use cuBLAS. Chunked launches compute each row exactly as
a single request's launch does.

With the MoE, hyper-connection and QSA paths above (four-row hyper-connection
launches), 4 concurrent requests were reported at 239 tok/s on 4x V100 PCIe,
against 131 tok/s single-stream; the decode step was GPU-bound, with NCCL
all-reduces another 14% of it. With `SGLANG_CUSTOM_AR_ALLOW_PCIE=1` working,
those all-reduces dropped from 68 to 30 us each (16 rows, 80 KB).

On a 4x V100 PCIe server, upstream without any of the fork's
decode work ran Qwen3.8 Flash Next at about 38 tok/s with MTP (accept length
3.05), against about 70 on the fork's image. With the ported kernels the same
server was reported at about 65 tok/s single-stream (MTP 3 steps / 4 draft
tokens, `NCCL_P2P_LEVEL=NVL`, so NCCL all-reduces went through host memory).

### Full-batch MoE Down with gated shared expert (experimental)

For Qwen4 TP4 FP16 target verify, set these flags on all ranks before
initialization and CUDA graph capture.

```bash
export SGLANG_ENABLE_RING4_ALL_REDUCE=1
export SGLANG_V100_NVFP4_MOE_DECODE=1
export SGLANG_V100_MOE_DOWN_FUSE_SHARED_FULL=1
```

The full-batch flag defaults to off. It takes precedence over
`SGLANG_V100_MOE_DOWN_RING4_OVERLAP` and works independently of the split
store flag `SGLANG_V100_MOE_DOWN_FUSE_SHARED`. The existing eligibility
checks apply, including at least 16 verify rows and a full message within
the Ring4 byte cap (up to 25 rows at the default 128 KiB). Unsupported
inputs use the normal FFN path.

Shared projection and gating run on a side stream alongside routed Gate/up.
One Down kernel combines the gated shared output after rounding the routed
sum to FP16. Each eligible FFN issues one full-batch Ring4 reduction.
For a four-GPU graph comparison, keep bidirectional exchange off because
splitting can change the FP32 pairing order.

```bash
PYTHONPATH=python SGLANG_RING4_BIDIRECTIONAL=0 torchrun --standalone --nproc-per-node=4 scripts/v100/check_moe_down_ring4.py --rows 16 17 24
```

The benchmark simulates shared projection with a copy. Compare
`full+shared` with `full` and confirm throughput separately on the model.

### Ring4 with HC Combine (experimental)

Set `SGLANG_ENABLE_RING4_ALL_REDUCE=1` and `SGLANG_RING4_FUSE_HC_COMBINE=1`
on every rank before initialization and graph capture. The latter defaults
to off. The Qwen4 FP16 SM70 target verify path supports 1–32 rows within
the Ring4 byte cap, with four 2560-wide branches. Tagged packets and
`SGLANG_SM70_HC_COMBINE_NORM=1` disable this fusion.

Eligible attention and FFN sums round the reduced value to FP16 in registers
and write the four updated residual streams directly. The kernel reuses HC
Mix gate partials when present. Otherwise the existing split gate kernel
runs before the collective. Full-batch fused MoE Down can hand its local
partial to the FFN boundary for this operation. Split Down already completes
both reductions, so only the attention side can fuse on those layers.

Look for `ring4_all_reduce_hc_kernel` in a short trace. Compare cycle time,
accepted tokens and throughput with the same CTA policy and direction.
Startup tuning measures ordinary reductions and shares the selected geometry
with HC. The widened stores may favor a different CTA count.

### Ring4 startup tuning (experimental)

With `SGLANG_ENABLE_RING4_ALL_REDUCE=1`, set `SGLANG_RING4_AUTOTUNE=1` on all
four ranks to benchmark CTA counts and register tiles during initialization.
This defaults to off and requires `SGLANG_RING4_USE_REGISTER_CACHE=1` (default).
It overrides `SGLANG_RING4_NUM_BLOCKS` and adds JIT startup time and separate
workspace regions per CTA count.

For 5, 20, 40, 60, 80 and 120 KiB messages within the configured byte cap,
rank 0 logs the median of the slowest rank's time per round and the winning
configuration. Other sizes use 4 CTAs through 32 KiB and 16 above it.
The selection lasts for the communicator's lifetime.

### Bidirectional Ring4 (experimental)

Set `SGLANG_ENABLE_RING4_ALL_REDUCE=1` and `SGLANG_RING4_BIDIRECTIONAL=1`
on all four ranks. The latter defaults to off and works with or without
startup tuning. Odd CTAs exchange with the second neighbor first. Even
CTAs retain the original order. A single active CTA uses one direction.
The default untagged protocol still sends one FP16 input and one FP32 pair
sum per element, with no additional collective.

Changing the pairing can change FP32 rounding and the final FP16 output.
When both options are enabled, the selected CTA count also determines which
elements reverse direction. Compare acceptance length and throughput across
C1/C2/C4/C6 before enabling this in production.

### Direct HC pair exchange (experimental)

Enable all three flags before loading the model on every rank.

```bash
export SGLANG_ENABLE_RING4_ALL_REDUCE=1
export SGLANG_SM70_PAIR_SHARDED_HC=1
export SGLANG_SM70_HC_PAIR_IPC=1
```

Check for `HC pair IPC enabled` and the expected first neighbor in each rank's
log. With an active Ring4 communicator, adjacent ranks exchange only their
own FP16 partials in one round per projection. They use 2,634,752 additional
bytes per communicator for independent double buffers and sequence counters.
For 1–8 rows the post kernel sums the Down partials before SiLU and computes
the injection partials. Up uses a separate pair sum. For 9–256 rows both
projections use separate pair sums. Larger batches retain weight gathering.
Without an active workspace, the packed TP path remains in use. Keep calls
ordered across streams and graph replays. Set the IPC flag to 0 and restart
to restore packed sums, or disable pair sharding to restore replicated weights.

On a four-GPU NVLink cycle, compare packed and direct graphs with the same
weights, changing inputs and alternating row counts. The script checks both
outputs bitwise and reports worst-rank median latency over hot graph replays.
It raises the benchmark's Ring4 capacity to fit the largest packed input.

```bash
PYTHONPATH=python torchrun --standalone --nproc-per-node=4 scripts/v100/check_hc_pair_ipc.py
PYTHONPATH=python python3 scripts/v100/check_hc_pair_ipc.py --loopback --rows 1 4 5 8 9 24 256
```

Loopback uses the same GPU as sender and receiver and cannot assess peer
synchronization or NVLink performance. For c1 MTP4 compare all three model
configurations with fixed prompts and acceptance settings. Record actual
tokens per cycle, throughput, latency and memory. Each eligible HC mix
replaces two packed TP calls, so 95 such mixes would remove 190 packed calls
per target forward. Two neighbor exchanges per mix remain.

## Verification status

Done without V100 hardware:

- `-DSGL_KERNEL_V100_ONLY=ON` builds with CUDA 12.6 against torch 2.14.1:
  one `sgl_kernel/sm70/common_ops.abi3.so` whose 29 cubins are all `sm_70`, with
  the SM80+ ops absent and no `flash_ops` / `infllm_ops` / FlashMLA modules.
  `check_v100_env.py --no-gpu` passes on that build.
- The default (non-V100) configure still reaches and includes FlashMLA.
- Patched FlashInfer `sampling.cu` / `renorm.cu` compile for `sm_70`.
- The full serial build needs ~5.5 GiB per compiler process (see `safe_jobs.sh`).
- Step 3, compiled for `sm_70` without a GPU: the patched Triton decode
  (normal, grouped) and extend kernels with FP16, E5M2 and E4M3 KV and the
  split-count kernel (Triton 3.8, `GPUTarget("cuda", 70)`); all 13 TileLang
  kernel factories (paged prefill D64/128/256, sliding window, grouped decode,
  linear verify, FP8 gather, dense D256 variants) with tilelang 0.1.12 and
  nvcc 12.8 (and 12.6); and `sm70_longctx_decode.cu` with nvcc 12.6 and 12.8.
  Unpatched, the grouped decode kernel fails to compile for `sm_70` with E4M3
  or E5M2 KV.
- Step 4, compiled for `sm_70` without a GPU (nvcc 12.8, Qwen3.6-27B TP4
  shapes): the six TileLang GDN kernels (packed decode with FP16 and FP32
  state, KKT inverse, chunked forward with and without checkpoints, chunked
  state/output), the Triton `chunk_h` SM70 default and all 24 `chunk_o`
  autotune configs. With nvcc 12.6 the TileLang GDN kernels fail on the
  tilelang header described above.
- Resolution on a simulated SM70 platform is covered by
  `test_model_overrides.py::test_sm70_defaults_to_triton_with_16_token_pages`.

- E5M2 KV cast: bit-exact with torch on every in-range FP16 value and
  saturating on the rest (all 65536 patterns, Triton interpreter); compiles for
  `sm_70`. `test/registered/kernels/ops/kvcache/test_e5m2_satfinite.py` runs it
  on GPU.
- Step 7: NVFP4 on SM70 is covered at the contract level (FP32 global scale,
  capability gates, MXFP4 rejection, the MoE repack reusing the loaded storage
  and matching the out-of-place result) in `test_sm70_marlin_v100.py`. Run on
  CPU at Qwen3.8 Flash Next TP4 shapes (512 experts) with stubbed kernels, the
  repack holds memory flat across layers. No NVFP4 checkpoint has completed
  loading on a V100 with this change yet.
- NVFP4 MoE decode kernel: all seven kernels compile for `sm_70` with
  PyTorch's extension flags (nvcc 12.8, no spills). `test_sm70_marlin_v100.py`
  pins the scale bytes against the kernel's reader for every E4M3 code, and
  the gates that keep every other shape and MoE variant on Marlin. It has not
  run on a V100 in this tree.
- Decode GEMV and Qwen fusions: all 23 kernel instantiations build for `sm_70`
  through the JIT loader, and the FP16 PLE branch compiles for `sm_70` (its
  BF16 PTX is identical to before). `test_sm70_decode_fusions.py` pins each
  gate's refusals and the routing of SM70 inject-gate partials. Not run on a
  V100 in this tree.
- SM70 GDN decode: the 72 packed-decode and verify kernel instantiations build
  through the JIT loader on the local GPU (no spills) and match the Triton
  packed-decode and verify kernels to FP16 rounding (`<= 1.3e-4` state/output
  difference, including strided QKV, FP16/FP32 `A_log`/`dt_bias`, int32/int64
  indices and negative state slots). Neither the build nor the kernels have
  run on a V100 in this tree.
- QSA FP16/E5M2 cache read: `sm70_longctx_decode.cu` builds through torch's
  extension loader on the local GPU, and `sm70_cuda_qsa_decode` /
  `sm70_cuda_qsa_prefill` match a PyTorch reference for both cache dtypes
  (rtol 0.005, atol 0.001), including FP16 CUDA-graph replay and bit-identical
  results for E5M2 values stored as FP16. Not run on a V100 in this tree.
- MTP shard selection: `test_default_model_loader.py` covers index filtering,
  missing-required-shard failure, `Source` propagation and both the normal and
  prefetch-resolved weight iterator paths on CPU.
- Rank 5 small-GEMM / Qwen-GDN V2: the JIT module builds through the local GPU
  loader, and two-to-seven-row launches match torch FP32 matmul to FP16
  rounding for the tuned 2560 shapes, including `L=128` shared reductions,
  `R=2` row reuse, prefetch, and the `L=8/32` warp-reduction paths.
  `test_sm70_decode_fusions.py` pins the launch geometry forwarded to the JIT
  templates. HMMA dense/HC/GDN was left out; it targets M>=5, while single
  stream MTP verify is four rows.
- Rank 4 MTP/verify/GDN fusions: the JIT module builds through the local GPU
  loader and the new kernels were checked against the full-snapshot path on
  local GPU: compact ReplaySSM records replay bit-exactly into main and track
  SSM slots for one, two and four requests, conv-window copy matches both
  dense and deduplicated strides, `verify_conv_mw` matches the separate
  conv+verify path to FP16 rounding for both multi-CTA and u4 launches, and
  `src_indices_raw` maps to the right source row. `test_sm70_decode_fusions.py`
  and `test_sm70_mtp_rank4_cpu.py` cover the dispatch gates, wrapper argument
  forwarding, pinned-ring reuse and greedy/local top-1 selection on CPU. Not
  run on a V100 in this tree.
- Rank 4 pieces left out: direct QSA block indices (width 512) and cached
  `_mtp_prune_row_indices` depend on the grouped QSA prefill and stage-boundary
  row selection that this tree does not have; NVLink P2P sparse TP verify and
  `local_top1_f16` need the NV2 P2P module; MTP branch-sharded HC needs the
  branch-sharded HC path; upstream already has the `seq_lens_cpu=None`
  pass-through, fused QSA output gate, topk-1 chain constants and single-launch
  replay metadata that superseded `mamba_replay_metadata`.
- Rank 7 QSA long-context decode: the fast_topk V2 module builds through the
  local GPU loader and matches `torch.topk` values and indices for 512 and
  2048, FP32/FP16 inputs, non-zero row starts, single-CTA and split-K paths,
  and CUDA graph replay. The `SGLANG_FAST_TOPK_V2=0` legacy module also builds
  and matches `torch.topk` for FP32 and FP16 scores. The QSA combine kernel
  matches a PyTorch reference for 4 and 6 heads, batches 1 to 256, clamped
  lengths, and contiguous or strided gates (gated and ungated). The grouped
  HMMA indexer verify kernel builds through torch's extension loader and
  matches the row-wise kernel and a PyTorch reference for group sizes 4 and 8,
  varying per-row context lengths, odd widths and multi-tile grid-stride loops.
  `test_qsa_sm70_routing.py` and `test_sm70_decode_fusions.py` cover grouped
  verify dispatch and whole-row grouping, fast_topk V2/legacy and split-K
  boundaries, the combine batch switch and gate validation on CPU. Not run on
  a V100 in this tree.
- Rank 7 pieces left out: direct compressed-512 decode (fork's compressed-g4
  decode kernel, direct block indices/`return_block_indices`, `eff_sel=2051`
  and graph fixes, plus the pending QSA output-gate hook that would call the
  gated combine), grouped QSA HMMA prefill (the zero-copy plan, 7-bucket plan,
  exact bmax32 TopK, parallel warp-independent singletons and 1024-thread
  plan), and MQA HMMA prefill (`sm70_qsa_mqa_prefill` and its
  `qsa_mqa_prefill` hook). These mainly affect prefill/TTFT; the grouped
  combine's gated entry point is ported and tested but not yet wired into the
  attention output gate.
- Rank 8 W8A16 dense: the `sm70_w8a16_dense` extension builds through torch's
  extension loader on the local GPU and matches dequantized-weight references
  for every kernel band (GEMV M=1..4 and M=5 large-N, small-K, split-K,
  HMMA M=5..64 with bias and short K, the wide-K K128 HMMA at M=8..48 and
  64-row fallback, the M>64 dequantize fallback, fused HC mix M=1..70, 20
  repeated calls keeping split-K counters reset, and CUDA graph capture and
  replay). At Qwen3.8 TP4 shapes the quantized output is within ~0.8-0.9% RMS
  of the FP16 matmul. `test_sm70_w8a16_dense.py` covers the allowlist/deny
  gates, quantization math, wrapper/kernel dispatch, HC and UnquantizedLinear
  hooks, loader post-load hook, and DFlash2 W8A16 draft head selection on CPU.
  The HMMA minimum-row switch and the one-m-block launches for up to eight rows
  were checked on the local GPU against the dequantized-weight reference for
  M=1..8 across the GEMV/HMMA/HC bands (including forcing M=1..4 through HMMA
  and CUDA graph replay); small-K and small-N GEMV dispatch now handle M=5..8
  instead of truncating to four rows. Not run on a V100 in this tree, and
  accuracy/hash/accept-length gates with `SGLANG_SM70_W8A16_DENSE=1` are
  still open.
- Pair-sharded FP16 HC: the `sm70_hc_pair_sharded` kernels were checked on
  the local GPU against the eager mix for 1..8 rows (max relative error
  < 0.1%), the full-weight gather from both pair sides is bit-exact, and the
  CPU dispatch/slicing/post-load tests cover both pair positions and the
  W8A16 precedence. Not yet run on a V100 with four GPUs for IPC/neighbor
  pairing or throughput.
- Greedy prompt lookup: the ported `GreedyPromptLookup` / `PromptSuffixIndex`
  unit tests pass on CPU, including suffix-history updates from verified
  outputs, per-row proposals and opt-out in multi-request batches, unsupported
  batch fallback, and the all-hit bypass / partial override of the draft path;
  the async pinned-history case passes on the local GPU. Not yet measured on a
  V100 for accept length or throughput.
- Rank 9/10 PLE bundle: on the local GPU the capped/masked PLE pinned gather
  matches the torch gather (including exact FP8-to-FP16 decoding), the FP16
  gate-reduce fusion matches eager FP16 output bit for bit across 7.1M elements
  at hidden widths 2560 and 2048, and the FP16 verify short-conv fusion matches
  the generic PLE path (output and intermediate cache) for conv kernel 2/4 and
  dilations 1/3. `test_sm70_ple_fusions.py` covers the gather CTA cap, gate
  and verify-conv gates, wrapper launch parameters and PLE forward routing on
  CPU. Still to do on a V100: measure the PLE bundle on Flash-Next and verify
  end-to-end hashes; remaining rank-9/10 items are tracked in the plan.
- Step 6: in the Triton interpreter, FP16-state chain verify equals T
  sequential decodes bit for bit (23.6% of outputs differ without the reload),
  and the SM70 BV=8 verify launch equals BV=32
  (`test_fused_verify_triton_gdn.py`).
- Step 5a: the three marlin_v100 patches apply at the pinned revision. Without
  `marlin-v100-torch-cxx20.patch` its C++17 build fails on torch 2.14's headers;
  with it, `setup_v100_marlin.sh` builds marlin_v100 for `sm_70` with nvcc 12.8.
  Here 5 of its 25 objects were compiled, including the dense u4 and u4b8 GEMMs.
  Each GEMM unit takes 45-50 minutes serially and peaks at 7.3 GiB in `cicc`,
  so the script budgets 10 GiB per job. The link and op registration were not
  reached. The SM70 metadata
  and dispatch contracts are covered by
  `test/registered/unit/layers/quantization/test_sm70_marlin_v100.py`.

- Step 5b: the fork's `fp16_moe_gemm.cu`, the ported `bindings.cpp` and the
  QPN8 kernel compile for `sm_70` with nvcc 12.8 against torch 2.14.1's
  headers. Layer selection (which FP16 MoE, FP8 and AWQ layers take TurboMind,
  and that a forced `turbomind` backend fails without it) is covered by
  `test/registered/unit/layers/quantization/test_sm70_turbomind.py`.
  From empty source directories, `setup_v100_turbomind.sh` fetches both
  pinned sparse checkouts and builds the library with nvcc 12.8. That took 14
  minutes at `MAX_JOBS=1` and under 3 GiB per compiler process, producing only
  `sm_70` cubins. Every op the Python layers call is registered, and
  `check_v100_env.py --no-gpu` finds the library through `SGLANG_V100_EXT_DIR`.
- Step 7, Qwen3.8 Flash Next: compiled for `sm_70` in FP16 at the TP4 shapes:
  the QSA TileLang scorers (prefill, relative prefill, mask, decode with 4- and
  16-row compressed pages), the QSA sparse-attention, gather, block-expansion
  and PLE Triton kernels (all within 96 KiB of shared memory, including the
  E5M2-to-FP16 gathers), the HC, PLE and gate Triton kernels, and the JIT CUDA
  grouped Gemma RMSNorm, HC combine, QSA indexer and fast top-k. The FP8 PLE
  decode is checked exactly against E4M3 (`test_qwen4_ple_offload.py`); the
  SM70 routing, indexer dtype and head padding by
  `test/registered/unit/layers/attention/test_qsa_sm70_routing.py`; the
  16-token pages and FP16 offload default by `test_model_overrides.py`.
- Step 7: the PCIe all-reduce mode is covered by
  `test_custom_all_reduce_v2_capability.py::test_pcie_config_selects_only_one_shot_push`.
  For MiniMax-H3, the TileLang dense varlen kernel compiles for `sm_70`;
  backend selection, FP16 admission and the W4A16/W8A16 contracts (AWQ nibble
  order, error within half a quantization step, FP16 DiT loading) are covered
  by `test_cuda_attention_backend.py`, `test_minimax_h3_admission.py` and
  `test_v100_quantization.py` under `multimodal_gen/test/unit/`.

Still needs a V100: `check_v100_env.py` without `--no-gpu`, serving a model,
CUDA graph capture, the FlashInfer JIT attention paths, numerical checks of
the TileLang and FP8 Triton attention, the TileLang GDN kernels and the
TurboMind and QPN8 GEMMs against a reference, and an H3 generation.
