// SPDX-License-Identifier: Apache-2.0
// Native Volta (SM70) CUDA GDN packed decode and MTP target-verify kernels.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sglang::sm70_gdn_decode {

namespace details {

__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(fp16_t x) { return __half2float(x); }

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ void st_global_cs_u2(void* ptr, uint2 val) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" ::"l"(ptr), "r"(val.x), "r"(val.y) : "memory");
}

__device__ __forceinline__ void load_k128_vec4(const fp16_t* ptr, int lane, float2& v01, float2& v23) {
  uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr) + lane);
  const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
  v01 = __half22float2(h2[0]);
  v23 = __half22float2(h2[1]);
}

// One warp per CTA owns BV value rows and all 128 key columns of one value
// head. Zero shared memory, zero block synchronization.
template <int BV, typename ALogT, typename DtBiasT, typename IdxT>
__global__ void sm70_gdn_packed_decode_kernel(
    const fp16_t* __restrict__ mixed_qkv,
    const fp16_t* __restrict__ a_ptr,
    const fp16_t* __restrict__ b_ptr,
    const ALogT* __restrict__ A_log_ptr,
    const DtBiasT* __restrict__ dt_bias_ptr,
    fp16_t* __restrict__ ssm_states,
    fp16_t* __restrict__ out_ptr,
    const IdxT* __restrict__ cache_indices,
    float scale,
    int64_t stride_qkv,
    int64_t stride_a,
    int64_t stride_b,
    int64_t stride_ssm_slot,
    int H,
    int HV,
    bool use_qk_l2norm) {
  const int lane = threadIdx.x;
  const int i_vblk = blockIdx.x;
  const int i_nhv = blockIdx.y;
  const int i_b = i_nhv / HV;
  const int i_hv = i_nhv - i_b * HV;
  const int i_h = i_hv / (HV / H);

  const int64_t slot = static_cast<int64_t>(cache_indices[i_b]);
  const int v0 = i_vblk * BV;
  fp16_t* o_base = out_ptr + static_cast<int64_t>(i_nhv) * 128;

  if (slot < 0) {
    if (lane < BV) {
      o_base[v0 + lane] = __float2half_rn(0.0f);
    }
    return;
  }

  const fp16_t* qkv_row = mixed_qkv + static_cast<int64_t>(i_b) * stride_qkv;
  const fp16_t* q_ptr = qkv_row + static_cast<int64_t>(i_h) * 128;
  const fp16_t* k_ptr = qkv_row + static_cast<int64_t>(H + i_h) * 128;
  const fp16_t* v_ptr = qkv_row + static_cast<int64_t>(2 * H + i_hv) * 128;

  float2 q01, q23, k01, k23;
  load_k128_vec4(q_ptr, lane, q01, q23);
  load_k128_vec4(k_ptr, lane, k01, k23);

  if (use_qk_l2norm) {
    float q_sq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
    float k_sq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
    float q_inv = rsqrtf(q_sq + 1e-6f) * scale;
    float k_inv = rsqrtf(k_sq + 1e-6f);
    q01.x *= q_inv;
    q01.y *= q_inv;
    q23.x *= q_inv;
    q23.y *= q_inv;
    k01.x *= k_inv;
    k01.y *= k_inv;
    k23.x *= k_inv;
    k23.y *= k_inv;
  } else {
    q01.x *= scale;
    q01.y *= scale;
    q23.x *= scale;
    q23.y *= scale;
  }

  const float a_val = __half2float(__ldg(a_ptr + static_cast<int64_t>(i_b) * stride_a + i_hv));
  const float b_val = __half2float(__ldg(b_ptr + static_cast<int64_t>(i_b) * stride_b + i_hv));
  const float A_val = to_f32(__ldg(A_log_ptr + i_hv));
  const float dt_val = to_f32(__ldg(dt_bias_ptr + i_hv));
  const float x = a_val + dt_val;
  const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
  const float decay = expf(-expf(A_val) * sp);
  const float beta = 1.0f / (1.0f + expf(-b_val));

  float v_lane = (lane < BV) ? __half2float(__ldg(v_ptr + v0 + lane)) : 0.0f;
  float o_lane = 0.0f;

  fp16_t* h_head = ssm_states + slot * stride_ssm_slot + static_cast<int64_t>(i_hv) * (128 * 128);

#pragma unroll
  for (int u = 0; u < BV; ++u) {
    fp16_t* h_row = h_head + static_cast<int64_t>(v0 + u) * 128;
    uint2 h_raw = __ldg(reinterpret_cast<const uint2*>(h_row) + lane);
    const __half2* hh = reinterpret_cast<const __half2*>(&h_raw);
    float2 h01 = __half22float2(hh[0]);
    float2 h23 = __half22float2(hh[1]);

    h01.x *= decay;
    h01.y *= decay;
    h23.x *= decay;
    h23.y *= decay;

    float kv = warp_reduce_sum(h01.x * k01.x + h01.y * k01.y + h23.x * k23.x + h23.y * k23.y);
    float v_val = __shfl_sync(0xffffffffu, v_lane, u);
    float dv = (v_val - kv) * beta;

    h01.x = fmaf(k01.x, dv, h01.x);
    h01.y = fmaf(k01.y, dv, h01.y);
    h23.x = fmaf(k23.x, dv, h23.x);
    h23.y = fmaf(k23.y, dv, h23.y);

    uint2 h_out;
    __half2* ho = reinterpret_cast<__half2*>(&h_out);
    ho[0] = __floats2half2_rn(h01.x, h01.y);
    ho[1] = __floats2half2_rn(h23.x, h23.y);
    reinterpret_cast<uint2*>(h_row)[lane] = h_out;

    float ov = warp_reduce_sum(h01.x * q01.x + h01.y * q01.y + h23.x * q23.x + h23.y * q23.y);
    if (lane == u) {
      o_lane = ov;
    }
  }

  if (lane < BV) {
    o_base[v0 + lane] = __float2half_rn(o_lane);
  }
}

// One warp per CTA walks a request's draft chain in registers, storing each
// step's FP16 state to the intermediate cache with streaming stores.
template <int BV, typename ALogT, typename DtBiasT, typename IdxT, typename SeqT>
__global__ void sm70_gdn_verify_kernel(
    const fp16_t* __restrict__ q_base,
    const fp16_t* __restrict__ k_base,
    const fp16_t* __restrict__ v_base,
    const fp16_t* __restrict__ a_base,
    const fp16_t* __restrict__ b_base,
    const ALogT* __restrict__ A_log_ptr,
    const DtBiasT* __restrict__ dt_bias_ptr,
    fp16_t* __restrict__ h0_source,
    const IdxT* __restrict__ h0_indices,
    const SeqT* __restrict__ cu_seqlens,
    fp16_t* __restrict__ inter_buf,
    const IdxT* __restrict__ inter_indices,
    fp16_t* __restrict__ out_base,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    int64_t stride_q_t,
    int64_t stride_k_t,
    int64_t stride_v_t,
    int64_t stride_a_t,
    int64_t stride_b_t,
    int64_t stride_h0_slot,
    int64_t stride_inter_slot,
    int64_t stride_inter_step,
    int H,
    int HV,
    int fixed_T,
    bool use_qk_l2norm,
    bool disable_state_update,
    bool cache_intermediate,
    bool quantize_each_step) {
  const int lane = threadIdx.x;
  const int i_vblk = blockIdx.x;
  const int i_nhv = blockIdx.y;
  const int i_n = i_nhv / HV;
  const int i_hv = i_nhv - i_n * HV;
  const int i_h = i_hv / (HV / H);
  const int v0 = i_vblk * BV;

  int bos, T_step;
  if (cu_seqlens != nullptr) {
    bos = static_cast<int>(cu_seqlens[i_n]);
    int eos = static_cast<int>(cu_seqlens[i_n + 1]);
    T_step = eos - bos;
  } else {
    bos = i_n * fixed_T;
    T_step = fixed_T;
  }
  if (T_step <= 0) return;

  const int64_t h0_idx = static_cast<int64_t>(h0_indices[i_n]);
  float2 h01[BV], h23[BV];

  if (h0_idx >= 0) {
    const fp16_t* h_head = h0_source + h0_idx * stride_h0_slot + static_cast<int64_t>(i_hv) * (128 * 128);
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      uint2 raw = __ldg(reinterpret_cast<const uint2*>(h_head + static_cast<int64_t>(v0 + u) * 128) + lane);
      const __half2* hh = reinterpret_cast<const __half2*>(&raw);
      h01[u] = __half22float2(hh[0]);
      h23[u] = __half22float2(hh[1]);
    }
  } else {
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u] = make_float2(0.0f, 0.0f);
      h23[u] = make_float2(0.0f, 0.0f);
    }
  }

  const float neg_exp_A = -expf(to_f32(__ldg(A_log_ptr + i_hv)));
  const float dt_val = to_f32(__ldg(dt_bias_ptr + i_hv));
  const int64_t inter_idx =
      (cache_intermediate && inter_indices != nullptr) ? static_cast<int64_t>(inter_indices[i_n]) : -1;
  fp16_t* inter_slot_base =
      (inter_idx >= 0) ? (inter_buf + inter_idx * stride_inter_slot + static_cast<int64_t>(i_hv) * (128 * 128))
                       : nullptr;

  for (int t = 0; t < T_step; ++t) {
    const int64_t tok = static_cast<int64_t>(bos + t);
    const fp16_t* q_ptr = q_base + tok * stride_q_t + static_cast<int64_t>(i_h) * 128;
    const fp16_t* k_ptr = k_base + tok * stride_k_t + static_cast<int64_t>(i_h) * 128;
    const fp16_t* v_ptr = v_base + tok * stride_v_t + static_cast<int64_t>(i_hv) * 128;

    float2 q01, q23, k01, k23;
    load_k128_vec4(q_ptr, lane, q01, q23);
    load_k128_vec4(k_ptr, lane, k01, k23);

    if (use_qk_l2norm) {
      float q_sq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
      float k_sq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
      float q_inv = rsqrtf(q_sq + 1e-6f) * scale;
      float k_inv = rsqrtf(k_sq + 1e-6f);
      q01.x *= q_inv;
      q01.y *= q_inv;
      q23.x *= q_inv;
      q23.y *= q_inv;
      k01.x *= k_inv;
      k01.y *= k_inv;
      k23.x *= k_inv;
      k23.y *= k_inv;
    } else {
      q01.x *= scale;
      q01.y *= scale;
      q23.x *= scale;
      q23.y *= scale;
    }

    const float a_val = __half2float(__ldg(a_base + tok * stride_a_t + i_hv));
    const float b_val = __half2float(__ldg(b_base + tok * stride_b_t + i_hv));
    const float x = a_val + dt_val;
    const float bx = softplus_beta * x;
    const float sp = (bx <= softplus_threshold) ? (log1pf(expf(bx)) / softplus_beta) : x;
    const float decay = expf(neg_exp_A * sp);
    const float beta = 1.0f / (1.0f + expf(-b_val));

    float v_lane = (lane < BV) ? __half2float(__ldg(v_ptr + v0 + lane)) : 0.0f;
    float o_lane = 0.0f;

    fp16_t* o_base = out_base + (tok * HV + i_hv) * 128;
    fp16_t* c_head = (inter_slot_base != nullptr) ? (inter_slot_base + static_cast<int64_t>(t) * stride_inter_step)
                                                  : nullptr;

#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u].x *= decay;
      h01[u].y *= decay;
      h23[u].x *= decay;
      h23[u].y *= decay;

      float kv = warp_reduce_sum(h01[u].x * k01.x + h01[u].y * k01.y + h23[u].x * k23.x + h23[u].y * k23.y);
      float v_val = __shfl_sync(0xffffffffu, v_lane, u);
      float dv = (v_val - kv) * beta;

      h01[u].x = fmaf(k01.x, dv, h01[u].x);
      h01[u].y = fmaf(k01.y, dv, h01[u].y);
      h23[u].x = fmaf(k23.x, dv, h23[u].x);
      h23[u].y = fmaf(k23.y, dv, h23[u].y);

      float ov = warp_reduce_sum(h01[u].x * q01.x + h01[u].y * q01.y + h23[u].x * q23.x + h23[u].y * q23.y);
      if (lane == u) {
        o_lane = ov;
      }

      if (c_head != nullptr) {
        __half2 p01 = __floats2half2_rn(h01[u].x, h01[u].y);
        __half2 p23 = __floats2half2_rn(h23[u].x, h23[u].y);
        uint2 h_out;
        __half2* ho = reinterpret_cast<__half2*>(&h_out);
        ho[0] = p01;
        ho[1] = p23;
        st_global_cs_u2(reinterpret_cast<uint2*>(c_head + static_cast<int64_t>(v0 + u) * 128) + lane, h_out);
        if (quantize_each_step) {
          h01[u] = __half22float2(p01);
          h23[u] = __half22float2(p23);
        }
      }
    }

    if (lane < BV) {
      o_base[v0 + lane] = __float2half_rn(o_lane);
    }
  }

  if (!disable_state_update && h0_idx >= 0) {
    fp16_t* h_head = h0_source + h0_idx * stride_h0_slot + static_cast<int64_t>(i_hv) * (128 * 128);
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      uint2 h_out;
      __half2* ho = reinterpret_cast<__half2*>(&h_out);
      ho[0] = __floats2half2_rn(h01[u].x, h01[u].y);
      ho[1] = __floats2half2_rn(h23[u].x, h23[u].y);
      reinterpret_cast<uint2*>(h_head + static_cast<int64_t>(v0 + u) * 128)[lane] = h_out;
    }
  }
}

struct PackedDecodeArgs {
  const fp16_t* mixed_qkv;
  const fp16_t* a;
  const fp16_t* b;
  const void* A_log;
  const void* dt_bias;
  fp16_t* ssm_states;
  fp16_t* out;
  const void* cache_indices;
  float scale;
  int64_t stride_qkv;
  int64_t stride_a;
  int64_t stride_b;
  int64_t stride_ssm_slot;
  int B;
  int H;
  int HV;
  bool use_qk_l2norm;
};

template <int BV, typename ALogT, typename DtBiasT, typename IdxT>
void launch_packed_decode_bv(const PackedDecodeArgs& p, DLDevice device) {
  dim3 grid(128 / BV, static_cast<unsigned>(p.B * p.HV));
  host::LaunchKernel(grid, 32, device)(
      sm70_gdn_packed_decode_kernel<BV, ALogT, DtBiasT, IdxT>,
      p.mixed_qkv,
      p.a,
      p.b,
      static_cast<const ALogT*>(p.A_log),
      static_cast<const DtBiasT*>(p.dt_bias),
      p.ssm_states,
      p.out,
      static_cast<const IdxT*>(p.cache_indices),
      p.scale,
      p.stride_qkv,
      p.stride_a,
      p.stride_b,
      p.stride_ssm_slot,
      p.H,
      p.HV,
      p.use_qk_l2norm);
}

struct VerifyArgs {
  const fp16_t* q;
  const fp16_t* k;
  const fp16_t* v;
  const fp16_t* a;
  const fp16_t* b;
  const void* A_log;
  const void* dt_bias;
  fp16_t* h0_source;
  const void* h0_indices;
  const void* cu_seqlens;
  fp16_t* inter_buf;
  const void* inter_indices;
  fp16_t* out;
  float scale;
  float softplus_beta;
  float softplus_threshold;
  int64_t stride_q_t;
  int64_t stride_k_t;
  int64_t stride_v_t;
  int64_t stride_a_t;
  int64_t stride_b_t;
  int64_t stride_h0_slot;
  int64_t stride_inter_slot;
  int64_t stride_inter_step;
  int N;
  int fixed_T;
  int H;
  int HV;
  bool use_qk_l2norm;
  bool disable_state_update;
  bool quantize_each_step;
};

template <int BV, typename ALogT, typename DtBiasT, typename IdxT, typename SeqT>
void launch_verify_bv(const VerifyArgs& p, DLDevice device) {
  if (p.N <= 0) return;
  dim3 grid(128 / BV, static_cast<unsigned>(p.N * p.HV));
  host::LaunchKernel(grid, 32, device)(
      sm70_gdn_verify_kernel<BV, ALogT, DtBiasT, IdxT, SeqT>,
      p.q,
      p.k,
      p.v,
      p.a,
      p.b,
      static_cast<const ALogT*>(p.A_log),
      static_cast<const DtBiasT*>(p.dt_bias),
      p.h0_source,
      static_cast<const IdxT*>(p.h0_indices),
      static_cast<const SeqT*>(p.cu_seqlens),
      p.inter_buf,
      static_cast<const IdxT*>(p.inter_indices),
      p.out,
      p.scale,
      p.softplus_beta,
      p.softplus_threshold,
      p.stride_q_t,
      p.stride_k_t,
      p.stride_v_t,
      p.stride_a_t,
      p.stride_b_t,
      p.stride_h0_slot,
      p.stride_inter_slot,
      p.stride_inter_step,
      p.H,
      p.HV,
      p.fixed_T,
      p.use_qk_l2norm,
      p.disable_state_update,
      p.inter_buf != nullptr,
      p.quantize_each_step);
}

}  // namespace details

/**
 * \brief Packed GDN decode for small batches (1 to 8 rows).
 *
 * \param mixed_qkv       [B, 2*H*128 + HV*128] FP16 packed Q/K/V
 * \param a               [B, HV] FP16 gate input
 * \param b               [B, HV] FP16 beta input
 * \param A_log           [HV] FP32 or FP16 decay parameter
 * \param dt_bias         [HV] FP32 or FP16 time-step bias
 * \param ssm_states      [slots, HV, 128, 128] FP16 state pool updated in place
 * \param out             [B, 1, HV, 128] FP16 output
 * \param cache_indices   [B] int32 or int64 state slot per row, negative skips
 * \param scale           attention scale
 * \param H               number of key heads
 * \param HV              number of value heads
 * \param use_qk_l2norm   apply per-head L2 normalization inside the kernel
 */
void packed_decode(
    tvm::ffi::TensorView mixed_qkv,
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView A_log,
    tvm::ffi::TensorView dt_bias,
    tvm::ffi::TensorView ssm_states,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView cache_indices,
    double scale,
    int64_t H,
    int64_t HV,
    bool use_qk_l2norm) {
  using namespace host;

  auto B_ = SymbolicSize{"batch"};
  auto HV_ = SymbolicSize{"num_v_heads"};
  auto QKVDim_ = SymbolicSize{"qkv_dim"};
  auto Slots_ = SymbolicSize{"slots"};
  auto MixedStride_ = SymbolicSize{"mixed_qkv_stride"};
  auto AStride_ = SymbolicSize{"a_stride"};
  auto BStride_ = SymbolicSize{"b_stride"};
  auto SlotStride_ = SymbolicSize{"slot_stride"};
  auto alog_dtype = SymbolicDType{};
  auto dt_dtype = SymbolicDType{};
  auto idx_dtype = SymbolicDType{};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({B_, QKVDim_})
      .with_strides({MixedStride_, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(mixed_qkv);
  TensorMatcher({B_, HV_})
      .with_strides({AStride_, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .verify(a);
  TensorMatcher({B_, HV_})
      .with_strides({BStride_, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .verify(b);
  TensorMatcher({HV_}).with_dtype<fp32_t, fp16_t>(alog_dtype).with_device(device).verify(A_log);
  TensorMatcher({HV_}).with_dtype<fp32_t, fp16_t>(dt_dtype).with_device(device).verify(dt_bias);
  TensorMatcher({Slots_, HV_, 128, 128})
      .with_strides({SlotStride_, 128 * 128, 128, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(ssm_states);
  TensorMatcher({B_, 1, HV_, 128}).with_dtype<fp16_t>().with_device(device).verify(out);
  TensorMatcher({B_}).with_dtype<int32_t, int64_t>(idx_dtype).with_device(device).verify(cache_indices);

  const int64_t batch = B_.unwrap();
  const int64_t hv = HV_.unwrap();
  const int64_t qkv_dim = QKVDim_.unwrap();
  RuntimeCheck(batch >= 1, "packed_decode: batch must be at least 1");
  RuntimeCheck(hv == HV && H > 0 && HV % H == 0, "packed_decode: invalid H/HV");
  RuntimeCheck(
      qkv_dim > hv * 128 && (qkv_dim - hv * 128) % 256 == 0,
      "packed_decode: mixed_qkv width must be 2*H*128 + HV*128");
  const int64_t inferred_h = (qkv_dim - hv * 128) / 256;
  RuntimeCheck(inferred_h == H, "packed_decode: H does not match mixed_qkv width");

  const details::PackedDecodeArgs args{
      .mixed_qkv = static_cast<const fp16_t*>(mixed_qkv.data_ptr()),
      .a = static_cast<const fp16_t*>(a.data_ptr()),
      .b = static_cast<const fp16_t*>(b.data_ptr()),
      .A_log = A_log.data_ptr(),
      .dt_bias = dt_bias.data_ptr(),
      .ssm_states = static_cast<fp16_t*>(ssm_states.data_ptr()),
      .out = static_cast<fp16_t*>(out.data_ptr()),
      .cache_indices = cache_indices.data_ptr(),
      .scale = static_cast<float>(scale),
      .stride_qkv = mixed_qkv.stride(0),
      .stride_a = a.stride(0),
      .stride_b = b.stride(0),
      .stride_ssm_slot = ssm_states.stride(0),
      .B = static_cast<int>(batch),
      .H = static_cast<int>(H),
      .HV = static_cast<int>(hv),
      .use_qk_l2norm = use_qk_l2norm,
  };

  const bool a_f32 = alog_dtype.is_type<fp32_t>();
  const bool d_f32 = dt_dtype.is_type<fp32_t>();
  const bool i_i64 = idx_dtype.is_type<int64_t>();
  const DLDevice dev = device.unwrap();

  auto go = [&](auto at, auto dt) {
    using AT = decltype(at);
    using DT = decltype(dt);
    if (batch <= 2) {
      if (i_i64) {
        details::launch_packed_decode_bv<4, AT, DT, int64_t>(args, dev);
      } else {
        details::launch_packed_decode_bv<4, AT, DT, int32_t>(args, dev);
      }
    } else if (batch <= 8) {
      if (i_i64) {
        details::launch_packed_decode_bv<8, AT, DT, int64_t>(args, dev);
      } else {
        details::launch_packed_decode_bv<8, AT, DT, int32_t>(args, dev);
      }
    } else {
      if (i_i64) {
        details::launch_packed_decode_bv<16, AT, DT, int64_t>(args, dev);
      } else {
        details::launch_packed_decode_bv<16, AT, DT, int32_t>(args, dev);
      }
    }
  };
  if (a_f32 && !d_f32) {
    go(fp32_t{}, fp16_t{});
  } else if (a_f32 && d_f32) {
    go(fp32_t{}, fp32_t{});
  } else if (!a_f32 && !d_f32) {
    go(fp16_t{}, fp16_t{});
  } else {
    go(fp16_t{}, fp32_t{});
  }
}

/**
 * \brief GDN target-verify / single-step recurrent update on SM70.
 *
 * \param q                  [1, T, H, 128] FP16, K inner stride 128
 * \param k                  [1, T, H, 128] FP16
 * \param v                  [1, T, HV, 128] FP16
 * \param a                  [T, HV] or [1, T, HV] FP16 gate input
 * \param b                  [T, HV] or [1, T, HV] FP16 beta input
 * \param A_log              [HV] FP32 or FP16
 * \param dt_bias            [HV] FP32 or FP16
 * \param h0_source          [slots, HV, 128, 128] FP16 state pool
 * \param h0_indices         [N] int32 or int64 state slot per request
 * \param cu_seqlens         optional [N+1] int32 or int64 token offsets
 * \param inter_buf          optional [slots, steps, HV, 128, 128] FP16 state snapshots
 * \param inter_indices      optional [N] int32 or int64 snapshot slot per request
 * \param out                [1, T, HV, 128] FP16 output
 * \param scale              attention scale
 * \param softplus_beta      softplus slope
 * \param softplus_threshold softplus linear threshold
 * \param N                  number of requests
 * \param fixed_T            tokens per request when cu_seqlens is absent
 * \param H                  number of key heads
 * \param HV                 number of value heads
 * \param use_qk_l2norm      apply per-head L2 normalization inside the kernel
 * \param disable_state_update  leave h0_source unchanged
 * \param quantize_each_step    round the running state to FP16 after drafting each token
 */
void verify(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView A_log,
    tvm::ffi::TensorView dt_bias,
    tvm::ffi::TensorView h0_source,
    tvm::ffi::TensorView h0_indices,
    tvm::ffi::Optional<tvm::ffi::TensorView> cu_seqlens_opt,
    tvm::ffi::Optional<tvm::ffi::TensorView> inter_buf_opt,
    tvm::ffi::Optional<tvm::ffi::TensorView> inter_indices_opt,
    tvm::ffi::TensorView out,
    double scale,
    double softplus_beta,
    double softplus_threshold,
    int64_t N,
    int64_t fixed_T,
    int64_t H,
    int64_t HV,
    bool use_qk_l2norm,
    bool disable_state_update,
    bool quantize_each_step) {
  using namespace host;

  auto T_ = SymbolicSize{"tokens"};
  auto H_ = SymbolicSize{"num_k_heads"};
  auto HV_ = SymbolicSize{"num_v_heads"};
  auto N_ = SymbolicSize{"num_seqs"};
  auto Slots_ = SymbolicSize{"state_slots"};
  auto SlotStride_ = SymbolicSize{"state_slot_stride"};
  auto QStride_ = SymbolicSize{"q_token_stride"};
  auto KStride_ = SymbolicSize{"k_token_stride"};
  auto VStride_ = SymbolicSize{"v_token_stride"};
  auto AStride_ = SymbolicSize{"a_token_stride"};
  auto BStride_ = SymbolicSize{"b_token_stride"};
  auto alog_dtype = SymbolicDType{};
  auto dt_dtype = SymbolicDType{};
  auto idx_dtype = SymbolicDType{};
  auto seq_dtype = SymbolicDType{};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({1, T_, H_, 128})
      .with_strides({-1, QStride_, 128, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(q);
  TensorMatcher({1, T_, H_, 128})
      .with_strides({-1, KStride_, 128, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(k);
  TensorMatcher({1, T_, HV_, 128})
      .with_strides({-1, VStride_, 128, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .verify(v);

  auto verify_ab = [&](const tvm::ffi::TensorView& t, SymbolicSize& token_stride) {
    if (t.dim() == 2) {
      TensorMatcher({T_, HV_})
          .with_strides({token_stride, 1})
          .with_dtype<fp16_t>()
          .with_device(device)
          .verify(t);
    } else {
      RuntimeCheck(t.dim() == 3, "verify: a/b must be 2D or 3D");
      TensorMatcher({1, T_, HV_})
          .with_strides({-1, token_stride, 1})
          .with_dtype<fp16_t>()
          .with_device(device)
          .verify(t);
    }
  };
  verify_ab(a, AStride_);
  verify_ab(b, BStride_);

  TensorMatcher({HV_}).with_dtype<fp32_t, fp16_t>(alog_dtype).with_device(device).verify(A_log);
  TensorMatcher({HV_}).with_dtype<fp32_t, fp16_t>(dt_dtype).with_device(device).verify(dt_bias);
  TensorMatcher({Slots_, HV_, 128, 128})
      .with_strides({SlotStride_, 128 * 128, 128, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(h0_source);
  TensorMatcher({N_}).with_dtype<int32_t, int64_t>(idx_dtype).with_device(device).verify(h0_indices);
  RuntimeCheck(N_.unwrap() == N, "verify: h0_indices length must equal N");
  RuntimeCheck(N > 0, "verify: N must be positive");

  if (cu_seqlens_opt.has_value()) {
    auto SeqLen_ = SymbolicSize{"cu_seqlens_len"};
    TensorMatcher({SeqLen_})
        .with_dtype<int32_t, int64_t>(seq_dtype)
        .with_device(device)
        .verify(cu_seqlens_opt.value());
    RuntimeCheck(SeqLen_.unwrap() == N + 1, "verify: cu_seqlens must have N + 1 entries");
  }

  int64_t inter_slot_stride = 0;
  int64_t inter_step_stride = 0;
  fp16_t* inter_ptr = nullptr;
  const void* inter_idx_ptr = nullptr;
  if (inter_buf_opt.has_value()) {
    auto InterSlots_ = SymbolicSize{"inter_slots"};
    auto InterSteps_ = SymbolicSize{"inter_steps"};
    auto InterSlotStride_ = SymbolicSize{"inter_slot_stride"};
    auto InterStepStride_ = SymbolicSize{"inter_step_stride"};
    TensorMatcher({InterSlots_, InterSteps_, HV_, 128, 128})
        .with_strides({InterSlotStride_, InterStepStride_, 128 * 128, 128, 1})
        .with_dtype<fp16_t>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(inter_buf_opt.value());
    RuntimeCheck(inter_indices_opt.has_value(), "verify: intermediate_states_buffer requires indices");
    TensorMatcher({N_}).with_dtype<int32_t, int64_t>(idx_dtype).with_device(device).verify(inter_indices_opt.value());
    inter_slot_stride = InterSlotStride_.unwrap();
    inter_step_stride = InterStepStride_.unwrap();
    inter_ptr = static_cast<fp16_t*>(inter_buf_opt.value().data_ptr());
    inter_idx_ptr = inter_indices_opt.value().data_ptr();
  }

  TensorMatcher({1, T_, HV_, 128}).with_dtype<fp16_t>().with_device(device).verify(out);

  const int64_t tokens = T_.unwrap();
  const int64_t k_heads = H_.unwrap();
  const int64_t v_heads = HV_.unwrap();
  RuntimeCheck(k_heads == H && v_heads == HV && H > 0 && HV % H == 0, "verify: invalid H/HV");
  RuntimeCheck(fixed_T > 0, "verify: fixed_T must be positive");
  if (!cu_seqlens_opt.has_value()) {
    RuntimeCheck(fixed_T == tokens, "verify: fixed_T must match k.shape[1] without cu_seqlens");
  }

  const details::VerifyArgs args{
      .q = static_cast<const fp16_t*>(q.data_ptr()),
      .k = static_cast<const fp16_t*>(k.data_ptr()),
      .v = static_cast<const fp16_t*>(v.data_ptr()),
      .a = static_cast<const fp16_t*>(a.data_ptr()),
      .b = static_cast<const fp16_t*>(b.data_ptr()),
      .A_log = A_log.data_ptr(),
      .dt_bias = dt_bias.data_ptr(),
      .h0_source = static_cast<fp16_t*>(h0_source.data_ptr()),
      .h0_indices = h0_indices.data_ptr(),
      .cu_seqlens = cu_seqlens_opt.has_value() ? cu_seqlens_opt.value().data_ptr() : nullptr,
      .inter_buf = inter_ptr,
      .inter_indices = inter_idx_ptr,
      .out = static_cast<fp16_t*>(out.data_ptr()),
      .scale = static_cast<float>(scale),
      .softplus_beta = static_cast<float>(softplus_beta),
      .softplus_threshold = static_cast<float>(softplus_threshold),
      .stride_q_t = q.stride(1),
      .stride_k_t = k.stride(1),
      .stride_v_t = v.stride(1),
      .stride_a_t = a.stride(a.dim() - 2),
      .stride_b_t = b.stride(b.dim() - 2),
      .stride_h0_slot = h0_source.stride(0),
      .stride_inter_slot = inter_slot_stride,
      .stride_inter_step = inter_step_stride,
      .N = static_cast<int>(N),
      .fixed_T = static_cast<int>(fixed_T),
      .H = static_cast<int>(H),
      .HV = static_cast<int>(HV),
      .use_qk_l2norm = use_qk_l2norm,
      .disable_state_update = disable_state_update,
      .quantize_each_step = quantize_each_step,
  };

  const bool a_f32 = alog_dtype.is_type<fp32_t>();
  const bool d_f32 = dt_dtype.is_type<fp32_t>();
  const bool i_i64 = idx_dtype.is_type<int64_t>();
  const bool s_i64 = cu_seqlens_opt.has_value() && seq_dtype.is_type<int64_t>();
  const DLDevice dev = device.unwrap();

  auto go_bv = [&](auto bv_tag, auto at, auto dt) {
    constexpr int BV = decltype(bv_tag)::value;
    using AT = decltype(at);
    using DT = decltype(dt);
    if (!i_i64 && !s_i64) {
      details::launch_verify_bv<BV, AT, DT, int32_t, int32_t>(args, dev);
    } else if (i_i64 && !s_i64) {
      details::launch_verify_bv<BV, AT, DT, int64_t, int32_t>(args, dev);
    } else if (!i_i64 && s_i64) {
      details::launch_verify_bv<BV, AT, DT, int32_t, int64_t>(args, dev);
    } else {
      details::launch_verify_bv<BV, AT, DT, int64_t, int64_t>(args, dev);
    }
  };
  auto go = [&](auto at, auto dt) {
    if (N <= 2) {
      go_bv(std::integral_constant<int, 4>{}, at, dt);
    } else if (N <= 4) {
      go_bv(std::integral_constant<int, 8>{}, at, dt);
    } else {
      go_bv(std::integral_constant<int, 16>{}, at, dt);
    }
  };
  if (a_f32 && !d_f32) {
    go(fp32_t{}, fp16_t{});
  } else if (a_f32 && d_f32) {
    go(fp32_t{}, fp32_t{});
  } else if (!a_f32 && !d_f32) {
    go(fp16_t{}, fp16_t{});
  } else {
    go(fp16_t{}, fp32_t{});
  }
}

}  // namespace sglang::sm70_gdn_decode
