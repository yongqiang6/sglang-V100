// SPDX-License-Identifier: Apache-2.0
// Two-stream-per-rank (paired) FP16 HC mix partials for four-rank SM70 decode.
#include "../distributed/hc_pair.cuh"
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_fp16.h>

namespace sglang::sm70_hc_pair_sharded {

constexpr int kMaxRows = 8;
constexpr int kHidden = 2560;
constexpr int kLowrank = 320;
constexpr int kHalfRow = 2 * kHidden;

// Each rank owns two adjacent streams of the four HC streams: side 0 holds
// streams 0,1 and side 1 holds streams 2,3. The local weight is already sliced
// to [D, 2H] (down) or [2H, D] (up).
template <int M>
__global__ __launch_bounds__(kHalfRow / 8) void down_partial_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    half* __restrict__ out,
    int side) {
  constexpr int kRow = 4 * kHidden;
  constexpr int kThreads = kHalfRow / 8;
  constexpr int kWarps = kThreads / 32;
  static_assert(kHalfRow % (8 * 32) == 0, "2H must map to whole warps");
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int x_offset = side * kHalfRow + tid * 8;

  const uint4 wv =
      *reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * kHalfRow +
                                      tid * 8);
  const half* hw = reinterpret_cast<const half*>(&wv);
  float values[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const uint4 xv = *reinterpret_cast<const uint4*>(
        x + static_cast<size_t>(m) * kRow + x_offset);
    const half* hx = reinterpret_cast<const half*>(&xv);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += __half2float(hx[i]) * __half2float(hw[i]);
    values[m] = sum;
  }

  __shared__ float part[M][kWarps];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float sum = values[m];
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1)
      sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) part[m][warp] = sum;
  }
  __syncthreads();
  if (tid < M) {
    float sum = 0.f;
#pragma unroll
    for (int w_i = 0; w_i < kWarps; ++w_i) sum += part[tid][w_i];
    out[static_cast<size_t>(tid) * kLowrank + row] = __float2half_rn(sum);
  }
}

// blockIdx.y < 32 computes the eight gate splits for four branches; blockIdx.y
// 32 turns the pair-reduced down partial into silu(x / 4).
template <int H, int D, bool PairIPC>
__global__ __launch_bounds__(32) void post_kernel(
    const half* __restrict__ down_sum,
    const half* __restrict__ x_norm,
    const half* __restrict__ inject,
    half* __restrict__ down_silu,
    float* __restrict__ partials,
    hc_pair::Workspace* local,
    hc_pair::Workspace* peer) {
  constexpr int kRow = 4 * H;
  constexpr int kVecsPerRow = kRow / 8;
  constexpr int kVecsPerThread = kVecsPerRow / 256;
  static_assert(kVecsPerRow % 256 == 0, "gate split must divide the row");
  const int m = blockIdx.x;
  const int by = blockIdx.y;
  const int tid = threadIdx.x;
  if (by < 32) {
    const int split = by >> 2;
    const int branch = by & 3;
    const int ref_tid = split * 32 + tid;
    const half* x_row = x_norm + static_cast<size_t>(m) * kRow;
    const half* w_row = inject + static_cast<size_t>(branch) * kRow;
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < kVecsPerThread; ++j) {
      const int vec = ref_tid + j * 256;
      const uint4 xv = *reinterpret_cast<const uint4*>(x_row + vec * 8);
      const uint4 wv = *reinterpret_cast<const uint4*>(w_row + vec * 8);
      const half* hx = reinterpret_cast<const half*>(&xv);
      const half* hw = reinterpret_cast<const half*>(&wv);
#pragma unroll
      for (int i = 0; i < 8; ++i) sum += __half2float(hx[i]) * __half2float(hw[i]);
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1)
      sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (tid == 0) partials[(m * 8 + split) * 4 + branch] = sum;
    return;
  }
  if constexpr (PairIPC) {
    // All 32 lanes exchange this row, including the 8-vector tail.
    hc_pair::exchange<true>(down_sum, down_silu, local->post, peer->post,
                            m * (D / 8) + tid, (m + 1) * (D / 8), 32);
  } else {
    for (int d = tid; d < D; d += 32) {
      const float value =
          __half2float(down_sum[static_cast<size_t>(m) * D + d]) * 0.25f;
      down_silu[static_cast<size_t>(m) * D + d] =
          __float2half_rn(value / (1.f + __expf(-value)));
    }
  }
}

template <int H, int D, int M>
__global__ __launch_bounds__(256) void up_partial_kernel(
    const half* __restrict__ down_silu,
    const half* __restrict__ w_up,
    const half* __restrict__ x_norm,
    half* __restrict__ out,
    int side) {
  constexpr int kRow = 4 * H;
  constexpr int kVecs = D / 8;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int hidden = blockIdx.x * 8 + warp;
  if (hidden >= H) return;
  float acc0[M];
  float acc1[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    acc0[m] = 0.f;
    acc1[m] = 0.f;
  }
  const half* w_row0 = w_up + static_cast<size_t>(hidden) * D;
  const half* w_row1 = w_up + static_cast<size_t>(H + hidden) * D;
  for (int vec = lane; vec < kVecs; vec += 32) {
    const uint4 wv0 = *reinterpret_cast<const uint4*>(w_row0 + vec * 8);
    const uint4 wv1 = *reinterpret_cast<const uint4*>(w_row1 + vec * 8);
    const half* hw0 = reinterpret_cast<const half*>(&wv0);
    const half* hw1 = reinterpret_cast<const half*>(&wv1);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint4 dv = *reinterpret_cast<const uint4*>(
          down_silu + static_cast<size_t>(m) * D + vec * 8);
      const half* hd = reinterpret_cast<const half*>(&dv);
      float sum0 = 0.f;
      float sum1 = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float d = __half2float(hd[i]);
        sum0 += d * __half2float(hw0[i]);
        sum1 += d * __half2float(hw1[i]);
      }
      acc0[m] += sum0;
      acc1[m] += sum1;
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float sum0 = acc0[m];
    float sum1 = acc1[m];
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      sum0 += __shfl_down_sync(0xffffffffu, sum0, delta);
      sum1 += __shfl_down_sync(0xffffffffu, sum1, delta);
    }
    if (lane == 0) {
      const float logit0 = __half2float(__float2half_rn(sum0));
      const float logit1 = __half2float(__float2half_rn(sum1));
      const float gate0 = 1.f / (1.f + __expf(-logit0));
      const float gate1 = 1.f / (1.f + __expf(-logit1));
      const int stream_base = side * 2 * H + hidden;
      const float xv0 = __half2float(
          __ldg(x_norm + static_cast<size_t>(m) * kRow + stream_base));
      const float xv1 = __half2float(
          __ldg(x_norm + static_cast<size_t>(m) * kRow + stream_base + H));
      const float contrib = (gate0 * xv0 + gate1 * xv1) * 0.25f;
      out[static_cast<size_t>(m) * H + hidden] = __float2half_rn(contrib);
    }
  }
}

// Gather local and partner half weights into a full-weight scratch:
//   out_down [D, 4H], out_up [4H, D].
// side selects which two-stream half the local rank owns; the partner owns
// the other half.
template <int H, int D>
__global__ __launch_bounds__(256) void gather_weights_kernel(
    const __half* __restrict__ local_down,
    const __half* __restrict__ local_up,
    __half* __restrict__ out_down,
    __half* __restrict__ out_up,
    uint64_t peer_down_ptr,
    uint64_t peer_up_ptr,
    int side) {
  constexpr int kDownVecsRow = kHalfRow / 8;
  constexpr int kOutDownVecsRow = (4 * H) / 8;
  constexpr int kUpVecsRow = D / 8;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const uint4* ld = reinterpret_cast<const uint4*>(local_down);
  const uint4* pd = reinterpret_cast<const uint4*>(peer_down_ptr);
  uint4* od = reinterpret_cast<uint4*>(out_down);
  for (int i = tid; i < D * kDownVecsRow; i += stride) {
    const int row = i / kDownVecsRow;
    const int col = i - row * kDownVecsRow;
    const int base = row * kOutDownVecsRow + col;
    od[base + side * kDownVecsRow] = ld[i];
    od[base + (1 - side) * kDownVecsRow] = pd[i];
  }
  const uint4* lu = reinterpret_cast<const uint4*>(local_up);
  const uint4* pu = reinterpret_cast<const uint4*>(peer_up_ptr);
  uint4* ou = reinterpret_cast<uint4*>(out_up);
  for (int i = tid; i < kHalfRow * kUpVecsRow; i += stride) {
    const int row = i / kUpVecsRow;
    const int col = i - row * kUpVecsRow;
    ou[(side * kHalfRow + row) * kUpVecsRow + col] = lu[i];
    ou[((1 - side) * kHalfRow + row) * kUpVecsRow + col] = pu[i];
  }
}

template <int M>
void launch_down(
    const half* x,
    const half* w,
    half* out,
    int side,
    DLDevice device) {
  using namespace host;
  LaunchKernel(kLowrank, kHalfRow / 8, device)(
      down_partial_kernel<M>, x, w, out, side);
}

template <int M>
void launch_up(
    const half* down_silu,
    const half* w_up,
    const half* x_norm,
    half* out,
    int side,
    DLDevice device) {
  using namespace host;
  constexpr int kBlocks = kHidden / 8;
  LaunchKernel(kBlocks, 256, device)(
      up_partial_kernel<kHidden, kLowrank, M>,
      down_silu,
      w_up,
      x_norm,
      out,
      side);
}

void down_partial(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView out,
    int64_t side) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto rows = SymbolicSize{};
  TensorMatcher({rows, 4 * kHidden}).with_dtype<half>().with_device(dev).verify(x);
  TensorMatcher({kLowrank, kHalfRow})
      .with_dtype<half>()
      .with_device(dev)
      .verify(w);
  TensorMatcher({rows, kLowrank}).with_dtype<half>().with_device(dev).verify(out);
  const int64_t num_rows = rows.unwrap();
  RuntimeCheck(num_rows >= 1 && num_rows <= kMaxRows,
               "pair-sharded HC supports 1 to 8 rows in the row kernel");
  RuntimeCheck(side == 0 || side == 1, "pair-sharded HC side must be 0 or 1");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
      "pair-sharded HC down operands must be 16-byte aligned");
  switch (num_rows) {
    case 1: launch_down<1>(static_cast<const half*>(x.data_ptr()), static_cast<const half*>(w.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    case 2: launch_down<2>(static_cast<const half*>(x.data_ptr()), static_cast<const half*>(w.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    case 3: launch_down<3>(static_cast<const half*>(x.data_ptr()), static_cast<const half*>(w.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    case 4: launch_down<4>(static_cast<const half*>(x.data_ptr()), static_cast<const half*>(w.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    case 5: launch_down<5>(static_cast<const half*>(x.data_ptr()), static_cast<const half*>(w.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    case 6: launch_down<6>(static_cast<const half*>(x.data_ptr()), static_cast<const half*>(w.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    case 7: launch_down<7>(static_cast<const half*>(x.data_ptr()), static_cast<const half*>(w.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    case 8: launch_down<8>(static_cast<const half*>(x.data_ptr()), static_cast<const half*>(w.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    default: RuntimeCheck(false, "pair-sharded HC down supports 1 to 8 rows");
  }
}

template <bool PairIPC>
void post_impl(
    tvm::ffi::TensorView down_sum,
    tvm::ffi::TensorView x_norm,
    tvm::ffi::TensorView inject,
    tvm::ffi::TensorView down_silu,
    tvm::ffi::TensorView partials,
    uint64_t local, uint64_t peer) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto rows = SymbolicSize{};
  TensorMatcher({rows, kLowrank}).with_dtype<half>().with_device(dev).verify(down_sum);
  TensorMatcher({rows, 4 * kHidden}).with_dtype<half>().with_device(dev).verify(x_norm);
  TensorMatcher({4, 4 * kHidden}).with_dtype<half>().with_device(dev).verify(inject);
  TensorMatcher({rows, kLowrank}).with_dtype<half>().with_device(dev).verify(down_silu);
  TensorMatcher({rows, 8, 4}).with_dtype<float>().with_device(dev).verify(partials);
  const int64_t num_rows = rows.unwrap();
  RuntimeCheck(num_rows >= 1 && num_rows <= kMaxRows,
               "pair-sharded HC post supports 1 to 8 rows");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x_norm.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(inject.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(down_sum.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(down_silu.data_ptr()) % 16 == 0,
      "pair-sharded HC post operands must be 16-byte aligned");
  LaunchKernel(dim3(num_rows, 33), 32, dev.unwrap())(
      post_kernel<kHidden, kLowrank, PairIPC>,
      static_cast<const half*>(down_sum.data_ptr()),
      static_cast<const half*>(x_norm.data_ptr()),
      static_cast<const half*>(inject.data_ptr()),
      static_cast<half*>(down_silu.data_ptr()),
      static_cast<float*>(partials.data_ptr()),
      PairIPC ? hc_pair::checked_ptr(local) : nullptr,
      PairIPC ? hc_pair::checked_ptr(peer) : nullptr);
}

void post(tvm::ffi::TensorView down, tvm::ffi::TensorView x, tvm::ffi::TensorView inject,
          tvm::ffi::TensorView silu, tvm::ffi::TensorView partials) {
  post_impl<false>(down, x, inject, silu, partials, 0, 0);
}

void up_partial(
    tvm::ffi::TensorView down_silu,
    tvm::ffi::TensorView w_up,
    tvm::ffi::TensorView x_norm,
    tvm::ffi::TensorView out,
    int64_t side) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto rows = SymbolicSize{};
  TensorMatcher({rows, kLowrank}).with_dtype<half>().with_device(dev).verify(down_silu);
  TensorMatcher({kHalfRow, kLowrank})
      .with_dtype<half>()
      .with_device(dev)
      .verify(w_up);
  TensorMatcher({rows, 4 * kHidden}).with_dtype<half>().with_device(dev).verify(x_norm);
  TensorMatcher({rows, kHidden}).with_dtype<half>().with_device(dev).verify(out);
  const int64_t num_rows = rows.unwrap();
  RuntimeCheck(num_rows >= 1 && num_rows <= kMaxRows,
               "pair-sharded HC up supports 1 to 8 rows");
  RuntimeCheck(side == 0 || side == 1, "pair-sharded HC side must be 0 or 1");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(down_silu.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(w_up.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(x_norm.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
      "pair-sharded HC up operands must be 16-byte aligned");
  switch (num_rows) {
    case 1: launch_up<1>(static_cast<const half*>(down_silu.data_ptr()), static_cast<const half*>(w_up.data_ptr()), static_cast<const half*>(x_norm.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    case 2: launch_up<2>(static_cast<const half*>(down_silu.data_ptr()), static_cast<const half*>(w_up.data_ptr()), static_cast<const half*>(x_norm.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    case 3: launch_up<3>(static_cast<const half*>(down_silu.data_ptr()), static_cast<const half*>(w_up.data_ptr()), static_cast<const half*>(x_norm.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    case 4: launch_up<4>(static_cast<const half*>(down_silu.data_ptr()), static_cast<const half*>(w_up.data_ptr()), static_cast<const half*>(x_norm.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    case 5: launch_up<5>(static_cast<const half*>(down_silu.data_ptr()), static_cast<const half*>(w_up.data_ptr()), static_cast<const half*>(x_norm.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    case 6: launch_up<6>(static_cast<const half*>(down_silu.data_ptr()), static_cast<const half*>(w_up.data_ptr()), static_cast<const half*>(x_norm.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    case 7: launch_up<7>(static_cast<const half*>(down_silu.data_ptr()), static_cast<const half*>(w_up.data_ptr()), static_cast<const half*>(x_norm.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    case 8: launch_up<8>(static_cast<const half*>(down_silu.data_ptr()), static_cast<const half*>(w_up.data_ptr()), static_cast<const half*>(x_norm.data_ptr()), static_cast<half*>(out.data_ptr()), static_cast<int>(side), dev.unwrap()); break;
    default: RuntimeCheck(false, "pair-sharded HC up supports 1 to 8 rows");
  }
}

void gather_weights(
    tvm::ffi::TensorView local_down,
    tvm::ffi::TensorView local_up,
    tvm::ffi::TensorView out_down,
    tvm::ffi::TensorView out_up,
    uint64_t peer_down_ptr,
    uint64_t peer_up_ptr,
    int64_t side) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({kLowrank, kHalfRow})
      .with_dtype<half>()
      .with_device(dev)
      .verify(local_down);
  TensorMatcher({kHalfRow, kLowrank})
      .with_dtype<half>()
      .with_device(dev)
      .verify(local_up);
  TensorMatcher({kLowrank, 4 * kHidden})
      .with_dtype<half>()
      .with_device(dev)
      .verify(out_down);
  TensorMatcher({4 * kHidden, kLowrank})
      .with_dtype<half>()
      .with_device(dev)
      .verify(out_up);
  RuntimeCheck(side == 0 || side == 1, "pair-sharded HC side must be 0 or 1");
  RuntimeCheck(peer_down_ptr != 0 && peer_up_ptr != 0,
               "pair-sharded HC gather requires opened peer pointers");
  RuntimeCheck(peer_down_ptr % 16 == 0 && peer_up_ptr % 16 == 0,
               "pair-sharded HC peer pointers must be 16-byte aligned");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(local_down.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(local_up.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(out_down.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(out_up.data_ptr()) % 16 == 0,
      "pair-sharded HC gather operands must be 16-byte aligned");
  LaunchKernel(160, 256, dev.unwrap())(
      gather_weights_kernel<kHidden, kLowrank>,
      static_cast<const half*>(local_down.data_ptr()),
      static_cast<const half*>(local_up.data_ptr()),
      static_cast<half*>(out_down.data_ptr()),
      static_cast<half*>(out_up.data_ptr()),
      peer_down_ptr,
      peer_up_ptr,
      static_cast<int>(side));
}

}  // namespace sglang::sm70_hc_pair_sharded
