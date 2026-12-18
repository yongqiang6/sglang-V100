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

__device__ __forceinline__ void st_global_cs_u4(void* ptr, uint4 val) {
  asm volatile(
      "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(ptr),
      "r"(val.x),
      "r"(val.y),
      "r"(val.z),
      "r"(val.w)
      : "memory");
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
  uint4 val;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(ptr));
  return val;
}

__device__ __forceinline__ int64_t load_idx_any(const void* ptr, int64_t i, bool is_i64) {
  return is_i64 ? static_cast<int64_t>(reinterpret_cast<const int64_t*>(ptr)[i])
                : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

__device__ __forceinline__ float load_scalar_any(const void* ptr, int i, bool is_f32) {
  return is_f32 ? reinterpret_cast<const float*>(ptr)[i]
                : __half2float(reinterpret_cast<const fp16_t*>(ptr)[i]);
}

__device__ __forceinline__ void load_k128_vec4(const fp16_t* ptr, int lane, float2& v01, float2& v23) {
  uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr) + lane);
  const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
  v01 = __half22float2(h2[0]);
  v23 = __half22float2(h2[1]);
}

__device__ __forceinline__ void gdn_conv1d_128ch_direct(
    const fp16_t* __restrict__ raw_qkv,
    const fp16_t* __restrict__ conv_states,
    const fp16_t* __restrict__ conv_w,
    const fp16_t* __restrict__ conv_bias,
    fp16_t* __restrict__ inter_conv_window,
    fp16_t s_out[4][128],
    int64_t bos,
    int64_t h0_idx,
    int64_t inter_idx,
    int64_t stride_qkv,
    int64_t stride_cs_slot,
    int64_t stride_cs_dim,
    int64_t stride_cs_win,
    int64_t stride_icw_slot,
    int64_t stride_icw_step,
    int64_t stride_icw_dim,
    int64_t stride_icw_win,
    int chan_base,
    int T_step,
    int ch_local,
    bool do_write,
    bool use_silu) {
  const int c = chan_base + ch_local;
  uint2 wr = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(c) * 4));
  const __half2* wh = reinterpret_cast<const __half2*>(&wr);
  float2 wf01 = __half22float2(wh[0]);
  float2 wf23 = __half22float2(wh[1]);
  const float w0 = wf01.x;
  const float w1 = wf01.y;
  const float w2 = wf23.x;
  const float w3 = wf23.y;
  const float b_val = (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + c)) : 0.0f;

  fp16_t s0_h, s1_h, s2_h;
  if (h0_idx >= 0) {
    const fp16_t* cs =
        conv_states + h0_idx * stride_cs_slot + static_cast<int64_t>(c) * stride_cs_dim;
    s0_h = __ldg(cs);
    s1_h = __ldg(cs + stride_cs_win);
    s2_h = __ldg(cs + 2 * stride_cs_win);
  } else {
    s0_h = __float2half_rn(0.0f);
    s1_h = __float2half_rn(0.0f);
    s2_h = __float2half_rn(0.0f);
  }

  for (int t = 0; t < T_step; ++t) {
    const fp16_t xh = __ldg(raw_qkv + (bos + t) * stride_qkv + c);
    float acc = b_val + __half2float(s0_h) * w0 + __half2float(s1_h) * w1 +
                __half2float(s2_h) * w2 + __half2float(xh) * w3;
    s0_h = s1_h;
    s1_h = s2_h;
    s2_h = xh;
    if (do_write && h0_idx >= 0 && inter_idx >= 0) {
      fp16_t* dst = inter_conv_window + inter_idx * stride_icw_slot +
                    static_cast<int64_t>(t) * stride_icw_step +
                    static_cast<int64_t>(c) * stride_icw_dim;
      dst[0] = s0_h;
      dst[stride_icw_win] = s1_h;
      dst[2 * stride_icw_win] = s2_h;
    }
    if (use_silu) {
      acc = acc / (1.0f + __expf(-acc));
    }
    s_out[t][ch_local] = __float2half_rn(acc);
  }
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
    bool quantize_each_step,
    bool replay_ssm) {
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
    float dv_lane = 0.0f;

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
        dv_lane = dv;
      }

      if (c_head != nullptr) {
        __half2 p01 = __floats2half2_rn(h01[u].x, h01[u].y);
        __half2 p23 = __floats2half2_rn(h23[u].x, h23[u].y);
        if (!replay_ssm) {
          uint2 h_out;
          __half2* ho = reinterpret_cast<__half2*>(&h_out);
          ho[0] = p01;
          ho[1] = p23;
          st_global_cs_u2(reinterpret_cast<uint2*>(c_head + static_cast<int64_t>(v0 + u) * 128) + lane, h_out);
        }
        if (quantize_each_step || replay_ssm) {
          h01[u] = __half22float2(p01);
          h23[u] = __half22float2(p23);
        }
      }
    }

    if (replay_ssm && c_head != nullptr) {
      float* rec = reinterpret_cast<float*>(c_head);
      if (lane < BV) {
        rec[128 + v0 + lane] = dv_lane;
      }
      if (i_vblk == 0) {
        reinterpret_cast<float4*>(rec)[lane] = make_float4(k01.x, k01.y, k23.x, k23.y);
        if (lane == 0) {
          rec[256] = decay;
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
  bool replay_ssm;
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
      p.quantize_each_step,
      p.replay_ssm);
}

// ---------------------------------------------------------------------------
// Multi-CTA Fused Conv1d + GDN Verify for 1 <= N <= 4 (saturates all 80 SMs)
// Eliminates 30x _causal_conv1d_update_kernel + conv_out HBM round-trip on BS=1..4
// ---------------------------------------------------------------------------
template <int BV, int NWARPS, bool REPLAY_SSM>
__global__ void __launch_bounds__(NWARPS * 32, 6)
sm70_gdn_verify_conv_mw_kernel(
    const fp16_t* __restrict__ raw_qkv,
    const fp16_t* __restrict__ conv_states,
    const fp16_t* __restrict__ conv_w,
    const fp16_t* __restrict__ conv_bias,
    fp16_t* __restrict__ inter_conv_window,
    const fp16_t* __restrict__ a_base,
    const fp16_t* __restrict__ b_base,
    const void* __restrict__ A_log_ptr,
    const void* __restrict__ dt_bias_ptr,
    const fp16_t* __restrict__ h0_source,
    const void* __restrict__ h0_indices,
    fp16_t* __restrict__ inter_ssm,
    const void* __restrict__ inter_indices,
    fp16_t* __restrict__ out_base,
    float scale, float softplus_beta, float softplus_threshold,
    int64_t stride_qkv,
    int64_t stride_cs_slot, int64_t stride_cs_dim, int64_t stride_cs_win,
    int64_t stride_icw_slot, int64_t stride_icw_step, int64_t stride_icw_dim, int64_t stride_icw_win,
    int64_t stride_a_t, int64_t stride_b_t,
    int64_t stride_h0_slot, int64_t stride_is_slot, int64_t stride_is_step,
    int H, int HV, int T_step,
    bool use_silu, bool a_f32, bool d_f32, bool idx_i64) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int i_nhv = blockIdx.y;
  const int i_n = i_nhv / HV;
  const int i_hv = i_nhv - i_n * HV;
  const int G = HV / H;
  const int i_h = i_hv / G;
  const bool write_qk = (blockIdx.x == 0 && i_hv == i_h * G);
  const int v_cta_base = blockIdx.x * (NWARPS * BV);
  const int v0 = v_cta_base + warp * BV;
  const int bos = i_n * T_step;

  __shared__ float4 s_q[4][32];
  __shared__ float4 s_k[4][32];
  __shared__ fp16_t s_qk_tmp[2][4][128];
  __shared__ fp16_t s_v[4][NWARPS * BV];
  __shared__ float s_decay[4];
  __shared__ float s_beta[4];

  const int64_t h0_idx = load_idx_any(h0_indices, i_n, idx_i64);
  const int64_t inter_idx = (inter_indices != nullptr)
                                ? load_idx_any(inter_indices, i_n, idx_i64)
                                : -1;

  // Issue initial state loads first to overlap HBM latency with conv1d prologue
  float2 h01[BV], h23[BV];
  if (h0_idx >= 0) {
    const fp16_t* h_head = h0_source + h0_idx * stride_h0_slot + static_cast<int64_t>(i_hv) * 16384;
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

  // Fused 4-tap Conv1d + SiLU: 128 threads compute Q(128ch) + K(128ch) + V(NWARPS*BV ch)
  gdn_conv1d_128ch_direct(
      raw_qkv, conv_states, conv_w, conv_bias, inter_conv_window,
      s_qk_tmp[0], bos, h0_idx, inter_idx, stride_qkv,
      stride_cs_slot, stride_cs_dim, stride_cs_win,
      stride_icw_slot, stride_icw_step, stride_icw_dim, stride_icw_win,
      i_h * 128, T_step, tid, write_qk, use_silu);
  gdn_conv1d_128ch_direct(
      raw_qkv, conv_states, conv_w, conv_bias, inter_conv_window,
      s_qk_tmp[1], bos, h0_idx, inter_idx, stride_qkv,
      stride_cs_slot, stride_cs_dim, stride_cs_win,
      stride_icw_slot, stride_icw_step, stride_icw_dim, stride_icw_win,
      (H + i_h) * 128, T_step, tid, write_qk, use_silu);
  if (tid < NWARPS * BV) {
    const int c = (2 * H + i_hv) * 128 + v_cta_base + tid;
    uint2 wr = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(c) * 4));
    const __half2* wh = reinterpret_cast<const __half2*>(&wr);
    float2 wf01 = __half22float2(wh[0]);
    float2 wf23 = __half22float2(wh[1]);
    const float w0 = wf01.x, w1 = wf01.y, w2 = wf23.x, w3 = wf23.y;
    const float b_val = (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + c)) : 0.0f;
    fp16_t s0_h, s1_h, s2_h;
    if (h0_idx >= 0) {
      const fp16_t* cs = conv_states + h0_idx * stride_cs_slot + static_cast<int64_t>(c) * stride_cs_dim;
      s0_h = __ldg(cs);
      s1_h = __ldg(cs + stride_cs_win);
      s2_h = __ldg(cs + 2 * stride_cs_win);
    } else {
      s0_h = __float2half_rn(0.0f);
      s1_h = __float2half_rn(0.0f);
      s2_h = __float2half_rn(0.0f);
    }
    for (int t = 0; t < T_step; ++t) {
      const fp16_t xh = __ldg(raw_qkv + (bos + t) * stride_qkv + c);
      float acc = b_val
          + __half2float(s0_h) * w0
          + __half2float(s1_h) * w1
          + __half2float(s2_h) * w2
          + __half2float(xh) * w3;
      s0_h = s1_h;
      s1_h = s2_h;
      s2_h = xh;
      if (h0_idx >= 0 && inter_idx >= 0) {
        fp16_t* dst = inter_conv_window
            + inter_idx * stride_icw_slot
            + static_cast<int64_t>(t) * stride_icw_step
            + static_cast<int64_t>(c) * stride_icw_dim;
        dst[0] = s0_h;
        dst[stride_icw_win] = s1_h;
        dst[2 * stride_icw_win] = s2_h;
      }
      if (use_silu) {
        acc = acc / (1.0f + __expf(-acc));
      }
      s_v[t][tid] = __float2half_rn(acc);
    }
  }
  __syncthreads();

  if (warp < T_step) {
    uint2 qr = *reinterpret_cast<const uint2*>(&s_qk_tmp[0][warp][lane * 4]);
    uint2 kr = *reinterpret_cast<const uint2*>(&s_qk_tmp[1][warp][lane * 4]);
    const __half2* qh = reinterpret_cast<const __half2*>(&qr);
    const __half2* kh = reinterpret_cast<const __half2*>(&kr);
    float2 q01 = __half22float2(qh[0]), q23 = __half22float2(qh[1]);
    float2 k01 = __half22float2(kh[0]), k23 = __half22float2(kh[1]);
    float q_inv = rsqrtf(warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y) + 1e-6f) * scale;
    float k_inv = rsqrtf(warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y) + 1e-6f);
    s_q[warp][lane] = make_float4(q01.x * q_inv, q01.y * q_inv, q23.x * q_inv, q23.y * q_inv);
    s_k[warp][lane] = make_float4(k01.x * k_inv, k01.y * k_inv, k23.x * k_inv, k23.y * k_inv);
    if (lane == 0) {
      const int64_t tok = static_cast<int64_t>(bos + warp);
      const float neg_exp_A = -expf(load_scalar_any(A_log_ptr, i_hv, a_f32));
      const float dt_val = load_scalar_any(dt_bias_ptr, i_hv, d_f32);
      const float av = __half2float(__ldg(a_base + tok * stride_a_t + i_hv));
      const float bv = __half2float(__ldg(b_base + tok * stride_b_t + i_hv));
      const float x = av + dt_val;
      const float bx = softplus_beta * x;
      const float sp = (bx <= softplus_threshold) ? (log1pf(expf(bx)) / softplus_beta) : x;
      s_decay[warp] = expf(neg_exp_A * sp);
      s_beta[warp] = 1.0f / (1.0f + expf(-bv));
    }
  }
  __syncthreads();

  fp16_t* inter_slot = (inter_idx >= 0)
                           ? (inter_ssm + inter_idx * stride_is_slot + static_cast<int64_t>(i_hv) * 16384)
                           : nullptr;
  for (int t = 0; t < T_step; ++t) {
    const int64_t tok = static_cast<int64_t>(bos + t);
    const float4 qv = s_q[t][lane];
    const float4 kv4 = s_k[t][lane];
    const float decay = s_decay[t];
    const float beta = s_beta[t];
    float v_lane = (lane < BV) ? __half2float(s_v[t][warp * BV + lane]) : 0.0f;
    float o_lane = 0.0f;
    float dv_lane = 0.0f;
    fp16_t* o_base = out_base + (tok * HV + i_hv) * 128;
    fp16_t* c_head = (inter_slot != nullptr)
                         ? (inter_slot + static_cast<int64_t>(t) * stride_is_step)
                         : nullptr;
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u].x *= decay; h01[u].y *= decay;
      h23[u].x *= decay; h23[u].y *= decay;
      float kv = warp_reduce_sum(h01[u].x * kv4.x + h01[u].y * kv4.y +
                                 h23[u].x * kv4.z + h23[u].y * kv4.w);
      float v_val = __shfl_sync(0xffffffff, v_lane, u);
      float dv = (v_val - kv) * beta;
      h01[u].x = fmaf(kv4.x, dv, h01[u].x);
      h01[u].y = fmaf(kv4.y, dv, h01[u].y);
      h23[u].x = fmaf(kv4.z, dv, h23[u].x);
      h23[u].y = fmaf(kv4.w, dv, h23[u].y);
      float ov = warp_reduce_sum(h01[u].x * qv.x + h01[u].y * qv.y +
                                 h23[u].x * qv.z + h23[u].y * qv.w);
      if (lane == u) {
        o_lane = ov;
        dv_lane = dv;
      }
      if (c_head != nullptr) {
        __half2 p01 = __floats2half2_rn(h01[u].x, h01[u].y);
        __half2 p23 = __floats2half2_rn(h23[u].x, h23[u].y);
        if constexpr (!REPLAY_SSM) {
          uint2 ho;
          reinterpret_cast<__half2*>(&ho)[0] = p01;
          reinterpret_cast<__half2*>(&ho)[1] = p23;
          st_global_cs_u2(reinterpret_cast<uint2*>(c_head + static_cast<int64_t>(v0 + u) * 128) + lane, ho);
        }
        h01[u] = __half22float2(p01);
        h23[u] = __half22float2(p23);
      }
    }
    if constexpr (REPLAY_SSM) {
      if (c_head != nullptr) {
        float* rec = reinterpret_cast<float*>(c_head);
        if (lane < BV) {
          rec[128 + v0 + lane] = dv_lane;
        }
        if (blockIdx.x == 0 && warp == 0) {
          reinterpret_cast<float4*>(rec)[lane] = kv4;
          if (lane == 0) rec[256] = decay;
        }
      }
    }
    if (lane < BV) {
      o_base[v0 + lane] = __float2half_rn(o_lane);
    }
  }
}

template <int BV, int NWARPS, bool REPLAY_SSM>
__global__ void __launch_bounds__(NWARPS * 32, 6)
sm70_gdn_verify_conv_mw_u4_kernel(
    const fp16_t* __restrict__ raw_qkv,
    const fp16_t* __restrict__ conv_states,
    const fp16_t* __restrict__ conv_w,
    const fp16_t* __restrict__ conv_bias,
    fp16_t* __restrict__ inter_conv_window,
    const fp16_t* __restrict__ a_base,
    const fp16_t* __restrict__ b_base,
    const void* __restrict__ A_log_ptr,
    const void* __restrict__ dt_bias_ptr,
    const fp16_t* __restrict__ h0_source,
    const void* __restrict__ h0_indices,
    fp16_t* __restrict__ inter_ssm,
    const void* __restrict__ inter_indices,
    fp16_t* __restrict__ out_base,
    float scale, float softplus_beta, float softplus_threshold,
    int64_t stride_qkv,
    int64_t stride_cs_slot,
    int64_t stride_icw_slot, int64_t stride_icw_step,
    int64_t stride_a_t, int64_t stride_b_t,
    int64_t stride_h0_slot, int64_t stride_is_slot, int64_t stride_is_step,
    int H, int HV, int T_step,
    bool use_silu, bool a_f32, bool d_f32, bool idx_i64) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int i_nhv = blockIdx.y;
  const int i_n = i_nhv / HV;
  const int i_hv = i_nhv - i_n * HV;
  const int G = HV / H;
  const int i_h = i_hv / G;
  const bool write_qk = (blockIdx.x == 0 && i_hv == i_h * G);
  const int v_cta_base = blockIdx.x * (NWARPS * BV);
  const int v0 = v_cta_base + warp * BV;
  const int bos = i_n * T_step;

  __shared__ float4 s_q[4][32];
  __shared__ float4 s_k[4][32];
  __shared__ fp16_t s_v[4][NWARPS * BV];
  __shared__ float s_decay[4];
  __shared__ float s_beta[4];
  struct ConvSmemMWU4 {
    fp16_t cs[2][384];
    fp16_t raw[2][4][128];
    fp16_t qk_out[2][4][128];
    fp16_t icw[2][4][384];
  };
  __shared__ ConvSmemMWU4 sm;

  const int64_t h0_idx = load_idx_any(h0_indices, i_n, idx_i64);
  const int64_t inter_idx = (inter_indices != nullptr)
                                ? load_idx_any(inter_indices, i_n, idx_i64)
                                : -1;

  // Coalesced uint4 loads of Q & K conv_states (96 uint4s) + raw_qkv (<= 128 uint4s)
  const int qk_bases[2] = {i_h * 128, (H + i_h) * 128};
  if (tid < 96) {
    const int grp = (tid >= 48) ? 1 : 0;
    const int u4_i = tid - grp * 48;
    if (h0_idx >= 0) {
      const fp16_t* cs_slot = conv_states + h0_idx * stride_cs_slot;
      *reinterpret_cast<uint4*>(&sm.cs[grp][u4_i * 8]) =
          __ldg(reinterpret_cast<const uint4*>(cs_slot + static_cast<int64_t>(qk_bases[grp]) * 3) + u4_i);
    } else {
      *reinterpret_cast<uint4*>(&sm.cs[grp][u4_i * 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  const int total_raw_u4 = 2 * T_step * 16;
  if (tid < total_raw_u4) {
    const int u4_i = tid & 15;
    const int gt = tid >> 4;
    const int grp = gt / T_step;
    const int t = gt - grp * T_step;
    *reinterpret_cast<uint4*>(&sm.raw[grp][t][u4_i * 8]) =
        __ldg(reinterpret_cast<const uint4*>(raw_qkv + (bos + t) * stride_qkv + qk_bases[grp]) + u4_i);
  }

  // Overlap initial SSM state h0 loads with SMEM conv input loads
  float2 h01[BV], h23[BV];
  if (h0_idx >= 0) {
    const fp16_t* h_head = h0_source + h0_idx * stride_h0_slot + static_cast<int64_t>(i_hv) * 16384;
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
  __syncthreads();

  // Compute Q and K conv1d from SMEM (2 channels per thread)
#pragma unroll
  for (int grp = 0; grp < 2; ++grp) {
    const int c = qk_bases[grp] + tid;
    uint2 wr = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(c) * 4));
    const __half2* wh = reinterpret_cast<const __half2*>(&wr);
    float2 wf01 = __half22float2(wh[0]);
    float2 wf23 = __half22float2(wh[1]);
    const float w0 = wf01.x, w1 = wf01.y, w2 = wf23.x, w3 = wf23.y;
    const float b_val = (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + c)) : 0.0f;

    fp16_t s0_h = sm.cs[grp][tid * 3 + 0];
    fp16_t s1_h = sm.cs[grp][tid * 3 + 1];
    fp16_t s2_h = sm.cs[grp][tid * 3 + 2];
    for (int t = 0; t < T_step; ++t) {
      const fp16_t xh = sm.raw[grp][t][tid];
      float acc = b_val
          + __half2float(s0_h) * w0
          + __half2float(s1_h) * w1
          + __half2float(s2_h) * w2
          + __half2float(xh) * w3;
      s0_h = s1_h;
      s1_h = s2_h;
      s2_h = xh;
      if (write_qk) {
        sm.icw[grp][t][tid * 3 + 0] = s0_h;
        sm.icw[grp][t][tid * 3 + 1] = s1_h;
        sm.icw[grp][t][tid * 3 + 2] = s2_h;
      }
      if (use_silu) {
        acc = acc / (1.0f + __expf(-acc));
      }
      sm.qk_out[grp][t][tid] = __float2half_rn(acc);
    }
  }

  // Compute V conv1d for this CTA's NWARPS*BV channels (8 or 16 channels)
  if (tid < NWARPS * BV) {
    const int c = (2 * H + i_hv) * 128 + v_cta_base + tid;
    uint2 wr = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(c) * 4));
    const __half2* wh = reinterpret_cast<const __half2*>(&wr);
    float2 wf01 = __half22float2(wh[0]);
    float2 wf23 = __half22float2(wh[1]);
    const float w0 = wf01.x, w1 = wf01.y, w2 = wf23.x, w3 = wf23.y;
    const float b_val = (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + c)) : 0.0f;
    fp16_t s0_h, s1_h, s2_h;
    if (h0_idx >= 0) {
      const fp16_t* cs = conv_states + h0_idx * stride_cs_slot + static_cast<int64_t>(c) * 3;
      s0_h = __ldg(cs);
      s1_h = __ldg(cs + 1);
      s2_h = __ldg(cs + 2);
    } else {
      s0_h = __float2half_rn(0.0f);
      s1_h = __float2half_rn(0.0f);
      s2_h = __float2half_rn(0.0f);
    }
    for (int t = 0; t < T_step; ++t) {
      const fp16_t xh = __ldg(raw_qkv + (bos + t) * stride_qkv + c);
      float acc = b_val
          + __half2float(s0_h) * w0
          + __half2float(s1_h) * w1
          + __half2float(s2_h) * w2
          + __half2float(xh) * w3;
      s0_h = s1_h;
      s1_h = s2_h;
      s2_h = xh;
      if (h0_idx >= 0 && inter_idx >= 0) {
        fp16_t* dst = inter_conv_window
            + inter_idx * stride_icw_slot
            + static_cast<int64_t>(t) * stride_icw_step
            + static_cast<int64_t>(c) * 3;
        dst[0] = s0_h;
        dst[1] = s1_h;
        dst[2] = s2_h;
      }
      if (use_silu) {
        acc = acc / (1.0f + __expf(-acc));
      }
      s_v[t][tid] = __float2half_rn(acc);
    }
  }
  __syncthreads();

  // Coalesced uint4 write-out of Q+K inter_conv_window (only blockIdx.x==0 && write_qk)
  if (write_qk && h0_idx >= 0 && inter_idx >= 0) {
    fp16_t* icw_slot = inter_conv_window + inter_idx * stride_icw_slot;
    const int total_u4 = 2 * T_step * 48;
    for (int i = tid; i < total_u4; i += 128) {
      const int gt = i / 48;
      const int u4_i = i - gt * 48;
      const int grp = gt / T_step;
      const int t = gt - grp * T_step;
      st_global_cs_u4(
          reinterpret_cast<uint4*>(icw_slot + static_cast<int64_t>(t) * stride_icw_step
                                   + static_cast<int64_t>(qk_bases[grp]) * 3) + u4_i,
          *reinterpret_cast<const uint4*>(&sm.icw[grp][t][u4_i * 8]));
    }
  }

  if (warp < T_step) {
    uint2 qr = *reinterpret_cast<const uint2*>(&sm.qk_out[0][warp][lane * 4]);
    uint2 kr = *reinterpret_cast<const uint2*>(&sm.qk_out[1][warp][lane * 4]);
    const __half2* qh = reinterpret_cast<const __half2*>(&qr);
    const __half2* kh = reinterpret_cast<const __half2*>(&kr);
    float2 q01 = __half22float2(qh[0]), q23 = __half22float2(qh[1]);
    float2 k01 = __half22float2(kh[0]), k23 = __half22float2(kh[1]);
    float q_inv = rsqrtf(warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y) + 1e-6f) * scale;
    float k_inv = rsqrtf(warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y) + 1e-6f);
    s_q[warp][lane] = make_float4(q01.x * q_inv, q01.y * q_inv, q23.x * q_inv, q23.y * q_inv);
    s_k[warp][lane] = make_float4(k01.x * k_inv, k01.y * k_inv, k23.x * k_inv, k23.y * k_inv);
    if (lane == 0) {
      const int64_t tok = static_cast<int64_t>(bos + warp);
      const float neg_exp_A = -expf(load_scalar_any(A_log_ptr, i_hv, a_f32));
      const float dt_val = load_scalar_any(dt_bias_ptr, i_hv, d_f32);
      const float av = __half2float(__ldg(a_base + tok * stride_a_t + i_hv));
      const float bv = __half2float(__ldg(b_base + tok * stride_b_t + i_hv));
      const float x = av + dt_val;
      const float bx = softplus_beta * x;
      const float sp = (bx <= softplus_threshold) ? (log1pf(expf(bx)) / softplus_beta) : x;
      s_decay[warp] = expf(neg_exp_A * sp);
      s_beta[warp] = 1.0f / (1.0f + expf(-bv));
    }
  }
  __syncthreads();

  fp16_t* inter_slot = (inter_idx >= 0)
                           ? (inter_ssm + inter_idx * stride_is_slot + static_cast<int64_t>(i_hv) * 16384)
                           : nullptr;
  for (int t = 0; t < T_step; ++t) {
    const int64_t tok = static_cast<int64_t>(bos + t);
    const float4 qv = s_q[t][lane];
    const float4 kv4 = s_k[t][lane];
    const float decay = s_decay[t];
    const float beta = s_beta[t];
    float v_lane = (lane < BV) ? __half2float(s_v[t][warp * BV + lane]) : 0.0f;
    float o_lane = 0.0f;
    float dv_lane = 0.0f;
    fp16_t* o_base = out_base + (tok * HV + i_hv) * 128;
    fp16_t* c_head = (inter_slot != nullptr)
                         ? (inter_slot + static_cast<int64_t>(t) * stride_is_step)
                         : nullptr;
#pragma unroll
    for (int u = 0; u < BV; ++u) {
      h01[u].x *= decay; h01[u].y *= decay;
      h23[u].x *= decay; h23[u].y *= decay;
      float kv = warp_reduce_sum(h01[u].x * kv4.x + h01[u].y * kv4.y +
                                 h23[u].x * kv4.z + h23[u].y * kv4.w);
      float v_val = __shfl_sync(0xffffffff, v_lane, u);
      float dv = (v_val - kv) * beta;
      h01[u].x = fmaf(kv4.x, dv, h01[u].x);
      h01[u].y = fmaf(kv4.y, dv, h01[u].y);
      h23[u].x = fmaf(kv4.z, dv, h23[u].x);
      h23[u].y = fmaf(kv4.w, dv, h23[u].y);
      float ov = warp_reduce_sum(h01[u].x * qv.x + h01[u].y * qv.y +
                                 h23[u].x * qv.z + h23[u].y * qv.w);
      if (lane == u) {
        o_lane = ov;
        dv_lane = dv;
      }
      if (c_head != nullptr) {
        __half2 p01 = __floats2half2_rn(h01[u].x, h01[u].y);
        __half2 p23 = __floats2half2_rn(h23[u].x, h23[u].y);
        if constexpr (!REPLAY_SSM) {
          uint2 ho;
          reinterpret_cast<__half2*>(&ho)[0] = p01;
          reinterpret_cast<__half2*>(&ho)[1] = p23;
          st_global_cs_u2(reinterpret_cast<uint2*>(c_head + static_cast<int64_t>(v0 + u) * 128) + lane, ho);
        }
        h01[u] = __half22float2(p01);
        h23[u] = __half22float2(p23);
      }
    }
    if constexpr (REPLAY_SSM) {
      if (c_head != nullptr) {
        float* rec = reinterpret_cast<float*>(c_head);
        if (lane < BV) {
          rec[128 + v0 + lane] = dv_lane;
        }
        if (blockIdx.x == 0 && warp == 0) {
          reinterpret_cast<float4*>(rec)[lane] = kv4;
          if (lane == 0) rec[256] = decay;
        }
      }
    }
    if (lane < BV) {
      o_base[v0 + lane] = __float2half_rn(o_lane);
    }
  }
}

struct ConvMWArgs {
  const fp16_t* raw_qkv;
  const fp16_t* conv_states;
  const fp16_t* conv_w;
  const fp16_t* conv_bias;
  fp16_t* inter_conv_window;
  const fp16_t* a;
  const fp16_t* b;
  const void* A_log;
  const void* dt_bias;
  const fp16_t* h0_source;
  const void* h0_indices;
  fp16_t* inter_ssm;
  const void* inter_indices;
  fp16_t* out;
  float scale;
  float softplus_beta;
  float softplus_threshold;
  int64_t stride_qkv;
  int64_t stride_cs_slot;
  int64_t stride_cs_dim;
  int64_t stride_cs_win;
  int64_t stride_icw_slot;
  int64_t stride_icw_step;
  int64_t stride_icw_dim;
  int64_t stride_icw_win;
  int64_t stride_a_t;
  int64_t stride_b_t;
  int64_t stride_h0_slot;
  int64_t stride_is_slot;
  int64_t stride_is_step;
  int N;
  int H;
  int HV;
  int T_step;
  bool use_silu;
  bool a_f32;
  bool d_f32;
  bool idx_i64;
};

template <int BV, int NWARPS, bool REPLAY_SSM>
void launch_verify_conv_mw(const ConvMWArgs& p, DLDevice device, bool u4_aligned) {
  dim3 grid(128 / (BV * NWARPS), static_cast<unsigned>(p.N * p.HV));
  if (u4_aligned) {
    host::LaunchKernel(grid, NWARPS * 32, device)(
        sm70_gdn_verify_conv_mw_u4_kernel<BV, NWARPS, REPLAY_SSM>,
        p.raw_qkv,
        p.conv_states,
        p.conv_w,
        p.conv_bias,
        p.inter_conv_window,
        p.a,
        p.b,
        p.A_log,
        p.dt_bias,
        p.h0_source,
        p.h0_indices,
        p.inter_ssm,
        p.inter_indices,
        p.out,
        p.scale,
        p.softplus_beta,
        p.softplus_threshold,
        p.stride_qkv,
        p.stride_cs_slot,
        p.stride_icw_slot,
        p.stride_icw_step,
        p.stride_a_t,
        p.stride_b_t,
        p.stride_h0_slot,
        p.stride_is_slot,
        p.stride_is_step,
        p.H,
        p.HV,
        p.T_step,
        p.use_silu,
        p.a_f32,
        p.d_f32,
        p.idx_i64);
  } else {
    host::LaunchKernel(grid, NWARPS * 32, device)(
        sm70_gdn_verify_conv_mw_kernel<BV, NWARPS, REPLAY_SSM>,
        p.raw_qkv,
        p.conv_states,
        p.conv_w,
        p.conv_bias,
        p.inter_conv_window,
        p.a,
        p.b,
        p.A_log,
        p.dt_bias,
        p.h0_source,
        p.h0_indices,
        p.inter_ssm,
        p.inter_indices,
        p.out,
        p.scale,
        p.softplus_beta,
        p.softplus_threshold,
        p.stride_qkv,
        p.stride_cs_slot,
        p.stride_cs_dim,
        p.stride_cs_win,
        p.stride_icw_slot,
        p.stride_icw_step,
        p.stride_icw_dim,
        p.stride_icw_win,
        p.stride_a_t,
        p.stride_b_t,
        p.stride_h0_slot,
        p.stride_is_slot,
        p.stride_is_step,
        p.H,
        p.HV,
        p.T_step,
        p.use_silu,
        p.a_f32,
        p.d_f32,
        p.idx_i64);
  }
}

struct ReplayCommitArgs {
  const fp16_t* ssm_src;
  fp16_t* ssm_dst;
  const fp16_t* conv_src;
  fp16_t* conv_dst;
  const void* state_indices;
  const void* step_or_commit;
  const void* track_indices;
  const void* track_step_or_pre;
  const void* src_indices;
  int64_t mamba_track_interval;
  int64_t HV;
  int64_t conv_row_elems;
  int64_t conv_win;
  int64_t conv_elems_per_cta;
  int64_t ssm_src_l;
  int64_t ssm_src_r;
  int64_t ssm_src_s;
  int64_t ssm_src_h;
  int64_t ssm_dst_l;
  int64_t ssm_dst_r;
  int64_t ssm_dst_h;
  int64_t conv_src_l;
  int64_t conv_src_r;
  int64_t conv_src_s;
  int64_t conv_src_d;
  int64_t conv_src_w;
  int64_t conv_dst_l;
  int64_t conv_dst_r;
  int64_t src_req_size;
  int64_t src_step_size;
  int64_t dst_req_size;
  bool state_i64;
  bool step_i64;
  bool track_idx_i64;
  bool track_step_i64;
  bool src_idx_i64;
  bool from_commit_lens;
};

__global__ void __launch_bounds__(256, 4)
sm70_gdn_replay_commit_kernel(const ReplayCommitArgs p) {
  const int64_t req = blockIdx.x;
  const int64_t layer = blockIdx.y;
  const int64_t blk = blockIdx.z;

  const int64_t src_row =
      (p.src_indices != nullptr) ? load_idx_any(p.src_indices, req, p.src_idx_i64) : req;
  if (src_row < 0 || src_row >= p.src_req_size) return;

  int64_t step_idx;
  int64_t track_step = -1;
  int64_t track_dst = -1;
  if (p.from_commit_lens) {
    const int64_t cl = load_idx_any(p.step_or_commit, req, p.step_i64);
    step_idx = cl - 1;
    if (p.track_indices != nullptr && p.track_step_or_pre != nullptr &&
        p.mamba_track_interval > 0) {
      const int64_t pre = load_idx_any(p.track_step_or_pre, req, p.track_step_i64);
      const int64_t post = pre + cl;
      const int64_t q_pre = pre / p.mamba_track_interval;
      const int64_t q_post = post / p.mamba_track_interval;
      if (q_pre != q_post) {
        const int64_t track_pt = q_post * p.mamba_track_interval;
        int64_t ith = track_pt - pre - 1;
        if (ith < 0) ith = 0;
        if (ith < cl) {
          track_step = ith;
          track_dst = load_idx_any(p.track_indices, req, p.track_idx_i64);
        }
      }
    }
  } else {
    step_idx = load_idx_any(p.step_or_commit, req, p.step_i64);
    if (p.track_indices != nullptr && p.track_step_or_pre != nullptr) {
      track_step = load_idx_any(p.track_step_or_pre, req, p.track_step_i64);
      if (track_step >= 0) {
        track_dst = load_idx_any(p.track_indices, req, p.track_idx_i64);
      }
    }
  }

  const int64_t dst_idx = load_idx_any(p.state_indices, req, p.state_i64);
  const bool do_main = step_idx >= 0 && step_idx < p.src_step_size && dst_idx >= 0 &&
                       dst_idx < p.dst_req_size;
  const bool do_track = track_step >= 0 && track_step < p.src_step_size &&
                        track_dst >= 0 && track_dst < p.dst_req_size;
  if (!do_main && !do_track) return;

  if (blk >= p.HV) {
    const int64_t local_blk = blk - p.HV;
    const int64_t e_start = local_blk * p.conv_elems_per_cta;
    const int64_t e_end =
        (e_start + p.conv_elems_per_cta < p.conv_row_elems)
            ? (e_start + p.conv_elems_per_cta)
            : p.conv_row_elems;
    for (int64_t e = e_start + threadIdx.x; e < e_end; e += 256) {
      const int64_t d = e / p.conv_win;
      const int64_t w = e - d * p.conv_win;
      if (do_main) {
        const int64_t src_off = layer * p.conv_src_l + src_row * p.conv_src_r +
                                step_idx * p.conv_src_s + d * p.conv_src_d +
                                w * p.conv_src_w;
        const int64_t dst_off =
            layer * p.conv_dst_l + dst_idx * p.conv_dst_r + e;
        p.conv_dst[dst_off] = __ldg(p.conv_src + src_off);
      }
      if (do_track) {
        const int64_t src_off = layer * p.conv_src_l + src_row * p.conv_src_r +
                                track_step * p.conv_src_s + d * p.conv_src_d +
                                w * p.conv_src_w;
        const int64_t dst_off =
            layer * p.conv_dst_l + track_dst * p.conv_dst_r + e;
        p.conv_dst[dst_off] = __ldg(p.conv_src + src_off);
      }
    }
    return;
  }

  const int tid = threadIdx.x;
  const int64_t max_t = (do_main && do_track)
                            ? (step_idx > track_step ? step_idx : track_step)
                            : (do_main ? step_idx : track_step);

  __shared__ float s_k[4][128];
  __shared__ float s_dv[4][128];
  __shared__ float s_decay[4];
  const fp16_t* rec_head_base =
      p.ssm_src + layer * p.ssm_src_l + src_row * p.ssm_src_r + blk * p.ssm_src_h;
  for (int t = 0; t <= max_t; ++t) {
    const float* rec =
        reinterpret_cast<const float*>(rec_head_base + t * p.ssm_src_s);
    if (tid < 128) {
      s_k[t][tid] = __ldg(rec + tid);
    } else {
      s_dv[t][tid - 128] = __ldg(rec + tid);
    }
    if (tid == 0) {
      s_decay[t] = __ldg(rec + 256);
    }
  }
  __syncthreads();

  const bool has_h0 = dst_idx >= 0 && dst_idx < p.dst_req_size;
  const uint4* h0_head =
      has_h0 ? reinterpret_cast<const uint4*>(
                   p.ssm_dst + layer * p.ssm_dst_l + dst_idx * p.ssm_dst_r +
                   blk * p.ssm_dst_h)
             : nullptr;
  uint4* d_main_head =
      do_main ? reinterpret_cast<uint4*>(
                    p.ssm_dst + layer * p.ssm_dst_l + dst_idx * p.ssm_dst_r +
                    blk * p.ssm_dst_h)
              : nullptr;
  uint4* d_trk_head =
      do_track ? reinterpret_cast<uint4*>(
                     p.ssm_dst + layer * p.ssm_dst_l + track_dst * p.ssm_dst_r +
                     blk * p.ssm_dst_h)
               : nullptr;

  const int k_u4 = tid & 15;
  const int v_lane = tid >> 4;
#pragma unroll
  for (int iter = 0; iter < 8; iter += 2) {
    const int va = iter * 16 + v_lane;
    const int vb = (iter + 1) * 16 + v_lane;
    const int idx_a = va * 16 + k_u4;
    const int idx_b = vb * 16 + k_u4;
    uint4 raw_a = has_h0 ? ld_global_cs_u4(h0_head + idx_a) : make_uint4(0u, 0u, 0u, 0u);
    uint4 raw_b = has_h0 ? ld_global_cs_u4(h0_head + idx_b) : make_uint4(0u, 0u, 0u, 0u);

    const __half2* ha = reinterpret_cast<const __half2*>(&raw_a);
    float2 a0 = __half22float2(ha[0]);
    float2 a1 = __half22float2(ha[1]);
    float2 a2 = __half22float2(ha[2]);
    float2 a3 = __half22float2(ha[3]);
    const __half2* hb = reinterpret_cast<const __half2*>(&raw_b);
    float2 b0 = __half22float2(hb[0]);
    float2 b1 = __half22float2(hb[1]);
    float2 b2 = __half22float2(hb[2]);
    float2 b3 = __half22float2(hb[3]);

    for (int t = 0; t <= max_t; ++t) {
      const float decay = s_decay[t];
      const float4 ka = *reinterpret_cast<const float4*>(&s_k[t][k_u4 * 8 + 0]);
      const float4 kb = *reinterpret_cast<const float4*>(&s_k[t][k_u4 * 8 + 4]);
      const float dv_a = s_dv[t][va];
      const float dv_b = s_dv[t][vb];

      a0.x *= decay;
      a0.y *= decay;
      a1.x *= decay;
      a1.y *= decay;
      a2.x *= decay;
      a2.y *= decay;
      a3.x *= decay;
      a3.y *= decay;
      a0.x = fmaf(ka.x, dv_a, a0.x);
      a0.y = fmaf(ka.y, dv_a, a0.y);
      a1.x = fmaf(ka.z, dv_a, a1.x);
      a1.y = fmaf(ka.w, dv_a, a1.y);
      a2.x = fmaf(kb.x, dv_a, a2.x);
      a2.y = fmaf(kb.y, dv_a, a2.y);
      a3.x = fmaf(kb.z, dv_a, a3.x);
      a3.y = fmaf(kb.w, dv_a, a3.y);

      b0.x *= decay;
      b0.y *= decay;
      b1.x *= decay;
      b1.y *= decay;
      b2.x *= decay;
      b2.y *= decay;
      b3.x *= decay;
      b3.y *= decay;
      b0.x = fmaf(ka.x, dv_b, b0.x);
      b0.y = fmaf(ka.y, dv_b, b0.y);
      b1.x = fmaf(ka.z, dv_b, b1.x);
      b1.y = fmaf(ka.w, dv_b, b1.y);
      b2.x = fmaf(kb.x, dv_b, b2.x);
      b2.y = fmaf(kb.y, dv_b, b2.y);
      b3.x = fmaf(kb.z, dv_b, b3.x);
      b3.y = fmaf(kb.w, dv_b, b3.y);

      __half2 pa0 = __floats2half2_rn(a0.x, a0.y);
      __half2 pa1 = __floats2half2_rn(a1.x, a1.y);
      __half2 pa2 = __floats2half2_rn(a2.x, a2.y);
      __half2 pa3 = __floats2half2_rn(a3.x, a3.y);
      __half2 pb0 = __floats2half2_rn(b0.x, b0.y);
      __half2 pb1 = __floats2half2_rn(b1.x, b1.y);
      __half2 pb2 = __floats2half2_rn(b2.x, b2.y);
      __half2 pb3 = __floats2half2_rn(b3.x, b3.y);
      uint4 pack_a;
      uint4 pack_b;
      reinterpret_cast<__half2*>(&pack_a)[0] = pa0;
      reinterpret_cast<__half2*>(&pack_a)[1] = pa1;
      reinterpret_cast<__half2*>(&pack_a)[2] = pa2;
      reinterpret_cast<__half2*>(&pack_a)[3] = pa3;
      reinterpret_cast<__half2*>(&pack_b)[0] = pb0;
      reinterpret_cast<__half2*>(&pack_b)[1] = pb1;
      reinterpret_cast<__half2*>(&pack_b)[2] = pb2;
      reinterpret_cast<__half2*>(&pack_b)[3] = pb3;

      if (do_track && t == track_step) {
        st_global_cs_u4(d_trk_head + idx_a, pack_a);
        st_global_cs_u4(d_trk_head + idx_b, pack_b);
      }
      if (do_main && t == step_idx) {
        st_global_cs_u4(d_main_head + idx_a, pack_a);
        st_global_cs_u4(d_main_head + idx_b, pack_b);
      }
      if (t < max_t) {
        a0 = __half22float2(pa0);
        a1 = __half22float2(pa1);
        a2 = __half22float2(pa2);
        a3 = __half22float2(pa3);
        b0 = __half22float2(pb0);
        b1 = __half22float2(pb1);
        b2 = __half22float2(pb2);
        b3 = __half22float2(pb3);
      }
    }
  }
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
    bool quantize_each_step,
    bool replay_ssm) {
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
    if (replay_ssm) {
      RuntimeCheck(
          (reinterpret_cast<uintptr_t>(inter_ptr) & 15u) == 0 &&
              ((inter_slot_stride * 2) & 15) == 0 && ((inter_step_stride * 2) & 15) == 0,
          "verify: replay_ssm requires 16-byte aligned intermediate storage");
    }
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
      .replay_ssm = replay_ssm,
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

/**
 * \brief Fused conv1d and GDN target verify for 1 to 4 requests and steps.
 */
void verify_conv_mw(
    tvm::ffi::TensorView raw_qkv,
    tvm::ffi::TensorView conv_states,
    tvm::ffi::TensorView conv_w,
    tvm::ffi::Optional<tvm::ffi::TensorView> conv_bias_opt,
    tvm::ffi::TensorView inter_conv_window,
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView A_log,
    tvm::ffi::TensorView dt_bias,
    tvm::ffi::TensorView h0_source,
    tvm::ffi::TensorView h0_indices,
    tvm::ffi::TensorView inter_ssm,
    tvm::ffi::TensorView inter_indices,
    tvm::ffi::TensorView out,
    double scale,
    double softplus_beta,
    double softplus_threshold,
    int64_t N,
    int64_t T_step,
    int64_t H,
    int64_t HV,
    bool use_silu,
    bool replay_ssm) {
  using namespace host;

  RuntimeCheck(N > 0 && T_step >= 1 && T_step <= 4, "verify_conv_mw: invalid N/T_step");
  RuntimeCheck(H > 0 && HV > 0 && HV % H == 0, "verify_conv_mw: invalid H/HV");

  auto NT_ = SymbolicSize{"tokens"};
  auto Dim_ = SymbolicSize{"conv_dim"};
  auto IcwSlots_ = SymbolicSize{"inter_slots"};
  auto Steps_ = SymbolicSize{"inter_steps"};
  auto H0Slots_ = SymbolicSize{"h0_slots"};
  auto N_ = SymbolicSize{"num_reqs"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({NT_, Dim_})
      .with_strides({-1, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .verify(raw_qkv);
  TensorMatcher({H0Slots_, Dim_, 3})
      .with_strides({-1, -1, -1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .verify(conv_states);
  RuntimeCheck(
      (reinterpret_cast<uintptr_t>(conv_w.data_ptr()) & 7u) == 0,
      "verify_conv_mw: conv_w must be 8-byte aligned");
  TensorMatcher({Dim_, 4}).with_dtype<fp16_t>().with_device(device).verify(conv_w);
  if (conv_bias_opt.has_value()) {
    TensorMatcher({Dim_})
        .with_dtype<fp16_t>()
        .with_device(device)
        .verify(conv_bias_opt.value());
  }
  TensorMatcher({IcwSlots_, Steps_, Dim_, 3})
      .with_strides({-1, -1, -1, -1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .verify(inter_conv_window);

  auto verify_ab = [&](const tvm::ffi::TensorView& t, SymbolicSize& token_stride) {
    if (t.dim() == 2) {
      TensorMatcher({NT_, HV})
          .with_strides({token_stride, 1})
          .with_dtype<fp16_t>()
          .with_device(device)
          .verify(t);
    } else {
      RuntimeCheck(t.dim() == 3, "verify_conv_mw: a/b must be 2D or 3D");
      TensorMatcher({1, NT_, HV})
          .with_strides({-1, token_stride, 1})
          .with_dtype<fp16_t>()
          .with_device(device)
          .verify(t);
    }
  };
  auto AStride_ = SymbolicSize{"a_token_stride"};
  auto BStride_ = SymbolicSize{"b_token_stride"};
  verify_ab(a, AStride_);
  verify_ab(b, BStride_);

  auto alog_dtype = SymbolicDType{};
  auto dt_dtype = SymbolicDType{};
  auto idx_dtype = SymbolicDType{};
  TensorMatcher({HV}).with_dtype<fp32_t, fp16_t>(alog_dtype).with_device(device).verify(A_log);
  TensorMatcher({HV}).with_dtype<fp32_t, fp16_t>(dt_dtype).with_device(device).verify(dt_bias);
  TensorMatcher({H0Slots_, HV, 128, 128})
      .with_strides({-1, 16384, 128, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .verify(h0_source);
  TensorMatcher({N_}).with_dtype<int32_t, int64_t>(idx_dtype).with_device(device).verify(h0_indices);
  RuntimeCheck(N_.unwrap() == N, "verify_conv_mw: h0_indices length must equal N");
  TensorMatcher({N_}).with_dtype<int32_t, int64_t>(idx_dtype).with_device(device).verify(inter_indices);
  TensorMatcher({IcwSlots_, Steps_, HV, 128, 128})
      .with_strides({-1, -1, 16384, 128, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .verify(inter_ssm);
  TensorMatcher({1, NT_, HV, 128})
      .with_dtype<fp16_t>()
      .with_device(device)
      .verify(out);

  const int64_t tokens = NT_.unwrap();
  RuntimeCheck(tokens == N * T_step, "verify_conv_mw: token count mismatch");
  RuntimeCheck(Steps_.unwrap() >= T_step, "verify_conv_mw: inter buffer too short");
  RuntimeCheck(Dim_.unwrap() == (2 * H + HV) * 128, "verify_conv_mw: conv dim mismatch");

  const fp16_t* conv_bias_ptr =
      conv_bias_opt.has_value()
          ? static_cast<const fp16_t*>(conv_bias_opt.value().data_ptr())
          : nullptr;
  auto ptr_of = [](const tvm::ffi::TensorView& t) {
    return reinterpret_cast<uintptr_t>(t.data_ptr());
  };
  const bool u4_aligned =
      conv_states.stride(2) == 1 && conv_states.stride(1) == 3 &&
      inter_conv_window.stride(3) == 1 && inter_conv_window.stride(2) == 3 &&
      (ptr_of(raw_qkv) & 15u) == 0 && (raw_qkv.stride(0) & 7) == 0 &&
      (ptr_of(conv_states) & 15u) == 0 && (conv_states.stride(0) & 7) == 0 &&
      (ptr_of(inter_conv_window) & 15u) == 0 &&
      (inter_conv_window.stride(0) & 7) == 0 &&
      (inter_conv_window.stride(1) & 7) == 0;

  const details::ConvMWArgs args{
      .raw_qkv = static_cast<const fp16_t*>(raw_qkv.data_ptr()),
      .conv_states = static_cast<const fp16_t*>(conv_states.data_ptr()),
      .conv_w = static_cast<const fp16_t*>(conv_w.data_ptr()),
      .conv_bias = conv_bias_ptr,
      .inter_conv_window = static_cast<fp16_t*>(inter_conv_window.data_ptr()),
      .a = static_cast<const fp16_t*>(a.data_ptr()),
      .b = static_cast<const fp16_t*>(b.data_ptr()),
      .A_log = A_log.data_ptr(),
      .dt_bias = dt_bias.data_ptr(),
      .h0_source = static_cast<const fp16_t*>(h0_source.data_ptr()),
      .h0_indices = h0_indices.data_ptr(),
      .inter_ssm = static_cast<fp16_t*>(inter_ssm.data_ptr()),
      .inter_indices = inter_indices.data_ptr(),
      .out = static_cast<fp16_t*>(out.data_ptr()),
      .scale = static_cast<float>(scale),
      .softplus_beta = static_cast<float>(softplus_beta),
      .softplus_threshold = static_cast<float>(softplus_threshold),
      .stride_qkv = raw_qkv.stride(0),
      .stride_cs_slot = conv_states.stride(0),
      .stride_cs_dim = conv_states.stride(1),
      .stride_cs_win = conv_states.stride(2),
      .stride_icw_slot = inter_conv_window.stride(0),
      .stride_icw_step = inter_conv_window.stride(1),
      .stride_icw_dim = inter_conv_window.stride(2),
      .stride_icw_win = inter_conv_window.stride(3),
      .stride_a_t = a.stride(a.dim() - 2),
      .stride_b_t = b.stride(b.dim() - 2),
      .stride_h0_slot = h0_source.stride(0),
      .stride_is_slot = inter_ssm.stride(0),
      .stride_is_step = inter_ssm.stride(1),
      .N = static_cast<int>(N),
      .H = static_cast<int>(H),
      .HV = static_cast<int>(HV),
      .T_step = static_cast<int>(T_step),
      .use_silu = use_silu,
      .a_f32 = alog_dtype.is_type<fp32_t>(),
      .d_f32 = dt_dtype.is_type<fp32_t>(),
      .idx_i64 = idx_dtype.is_type<int64_t>(),
  };
  const DLDevice dev = device.unwrap();
  if (N <= 2) {
    if (replay_ssm) {
      details::launch_verify_conv_mw<2, 4, true>(args, dev, u4_aligned);
    } else {
      details::launch_verify_conv_mw<2, 4, false>(args, dev, u4_aligned);
    }
  } else {
    if (replay_ssm) {
      details::launch_verify_conv_mw<4, 4, true>(args, dev, u4_aligned);
    } else {
      details::launch_verify_conv_mw<4, 4, false>(args, dev, u4_aligned);
    }
  }
}

/**
 * \brief Replay compact GDN verify records into the accepted state and conv slots.
 */
void mamba_state_replay_commit_all(
    tvm::ffi::TensorView ssm_dst,
    tvm::ffi::TensorView ssm_src,
    tvm::ffi::TensorView conv_dst,
    tvm::ffi::TensorView conv_src,
    tvm::ffi::TensorView state_indices,
    tvm::ffi::TensorView step_or_commit,
    tvm::ffi::Optional<tvm::ffi::TensorView> track_indices_opt,
    tvm::ffi::Optional<tvm::ffi::TensorView> track_step_or_pre_opt,
    tvm::ffi::Optional<tvm::ffi::TensorView> src_indices_opt,
    int64_t mamba_track_interval,
    bool from_commit_lens) {
  using namespace host;
  RuntimeCheck(step_or_commit.dim() == 1, "replay commit: step tensor must be 1D");
  if (step_or_commit.size(0) == 0) return;

  auto L_ = SymbolicSize{"layers"};
  auto DstSlots_ = SymbolicSize{"dst_slots"};
  auto SrcSlots_ = SymbolicSize{"src_slots"};
  auto SrcSteps_ = SymbolicSize{"src_steps"};
  auto HV_ = SymbolicSize{"v_heads"};
  auto ConvDim_ = SymbolicSize{"conv_dim"};
  auto ConvWin_ = SymbolicSize{"conv_win"};
  auto R_ = SymbolicSize{"requests"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({L_, DstSlots_, HV_, 128, 128})
      .with_strides({-1, -1, 16384, 128, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(ssm_dst);
  TensorMatcher({L_, SrcSlots_, SrcSteps_, HV_, 128, 128})
      .with_strides({-1, -1, -1, 16384, 128, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(ssm_src);
  TensorMatcher({L_, DstSlots_, ConvDim_, ConvWin_})
      .with_strides({-1, -1, ConvWin_, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .verify(conv_dst);
  TensorMatcher({L_, SrcSlots_, SrcSteps_, ConvDim_, ConvWin_})
      .with_strides({-1, -1, -1, -1, -1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .verify(conv_src);

  auto state_dtype = SymbolicDType{};
  auto step_dtype = SymbolicDType{};
  TensorMatcher({R_}).with_dtype<int32_t, int64_t>(state_dtype).with_device(device).verify(state_indices);
  TensorMatcher({R_}).with_dtype<int32_t, int64_t>(step_dtype).with_device(device).verify(step_or_commit);

  const bool has_track = track_indices_opt.has_value();
  RuntimeCheck(
      has_track == track_step_or_pre_opt.has_value(),
      "replay commit: track indices and steps must be provided together");
  const void* t_idx_ptr = nullptr;
  const void* t_step_ptr = nullptr;
  bool t_idx_i64 = false;
  bool t_step_i64 = false;
  if (has_track) {
    auto t_idx_dtype = SymbolicDType{};
    auto t_step_dtype = SymbolicDType{};
    TensorMatcher({R_})
        .with_dtype<int32_t, int64_t>(t_idx_dtype)
        .with_device(device)
        .verify(track_indices_opt.value());
    TensorMatcher({R_})
        .with_dtype<int32_t, int64_t>(t_step_dtype)
        .with_device(device)
        .verify(track_step_or_pre_opt.value());
    t_idx_ptr = track_indices_opt.value().data_ptr();
    t_step_ptr = track_step_or_pre_opt.value().data_ptr();
    t_idx_i64 = t_idx_dtype.is_type<int64_t>();
    t_step_i64 = t_step_dtype.is_type<int64_t>();
  }
  const void* src_idx_ptr = nullptr;
  bool src_idx_i64 = false;
  if (src_indices_opt.has_value()) {
    auto src_idx_dtype = SymbolicDType{};
    TensorMatcher({R_})
        .with_dtype<int32_t, int64_t>(src_idx_dtype)
        .with_device(device)
        .verify(src_indices_opt.value());
    src_idx_ptr = src_indices_opt.value().data_ptr();
    src_idx_i64 = src_idx_dtype.is_type<int64_t>();
  }

  const int64_t num_layers = L_.unwrap();
  const int64_t dst_req = DstSlots_.unwrap();
  const int64_t src_req = SrcSlots_.unwrap();
  const int64_t src_steps = SrcSteps_.unwrap();
  const int64_t HV = HV_.unwrap();
  const int64_t conv_dim = ConvDim_.unwrap();
  const int64_t conv_win = ConvWin_.unwrap();
  const int64_t total_requests = R_.unwrap();
  RuntimeCheck(
      src_steps >= 1 && src_steps <= 4,
      "replay commit: source step count must be between 1 and 4");
  RuntimeCheck(conv_dim > 0 && conv_win > 0, "replay commit: empty conv state");
  if (num_layers == 0 || dst_req == 0 || src_req == 0) return;

  const int64_t conv_row_elems = conv_dim * conv_win;
  const int64_t conv_elems_per_cta = 1024;
  const int64_t conv_blks = (conv_row_elems + conv_elems_per_cta - 1) / conv_elems_per_cta;
  const details::ReplayCommitArgs args{
      .ssm_src = static_cast<const fp16_t*>(ssm_src.data_ptr()),
      .ssm_dst = static_cast<fp16_t*>(ssm_dst.data_ptr()),
      .conv_src = static_cast<const fp16_t*>(conv_src.data_ptr()),
      .conv_dst = static_cast<fp16_t*>(conv_dst.data_ptr()),
      .state_indices = state_indices.data_ptr(),
      .step_or_commit = step_or_commit.data_ptr(),
      .track_indices = t_idx_ptr,
      .track_step_or_pre = t_step_ptr,
      .src_indices = src_idx_ptr,
      .mamba_track_interval = mamba_track_interval,
      .HV = HV,
      .conv_row_elems = conv_row_elems,
      .conv_win = conv_win,
      .conv_elems_per_cta = conv_elems_per_cta,
      .ssm_src_l = ssm_src.stride(0),
      .ssm_src_r = ssm_src.stride(1),
      .ssm_src_s = ssm_src.stride(2),
      .ssm_src_h = ssm_src.stride(3),
      .ssm_dst_l = ssm_dst.stride(0),
      .ssm_dst_r = ssm_dst.stride(1),
      .ssm_dst_h = ssm_dst.stride(2),
      .conv_src_l = conv_src.stride(0),
      .conv_src_r = conv_src.stride(1),
      .conv_src_s = conv_src.stride(2),
      .conv_src_d = conv_src.stride(3),
      .conv_src_w = conv_src.stride(4),
      .conv_dst_l = conv_dst.stride(0),
      .conv_dst_r = conv_dst.stride(1),
      .src_req_size = src_req,
      .src_step_size = src_steps,
      .dst_req_size = dst_req,
      .state_i64 = state_dtype.is_type<int64_t>(),
      .step_i64 = step_dtype.is_type<int64_t>(),
      .track_idx_i64 = t_idx_i64,
      .track_step_i64 = t_step_i64,
      .src_idx_i64 = src_idx_i64,
      .from_commit_lens = from_commit_lens,
  };
  const DLDevice dev = device.unwrap();
  dim3 grid(
      static_cast<unsigned>(total_requests),
      static_cast<unsigned>(num_layers),
      static_cast<unsigned>(HV + conv_blks));
  host::LaunchKernel(grid, 256, dev)(details::sm70_gdn_replay_commit_kernel, args);
}

}  // namespace sglang::sm70_gdn_decode
