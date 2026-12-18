// SPDX-License-Identifier: Apache-2.0
// Stream-sharded HC mix partials for four-rank decode on a ring.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_fp16.h>

namespace sglang::sm70_hc_sharded {

constexpr int kMaxRows = 8;
constexpr int kHidden = 2560;
constexpr int kLowrank = 320;

// Each rank owns one of the four streams. The down projection accumulates its
// slice over H columns and rounds the partial to FP16 for the ring all-reduce.
template <int H, int D, int M>
__global__ __launch_bounds__(H / 8) void down_partial_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    half* __restrict__ out,
    int rank) {
  constexpr int kRow = 4 * H;
  constexpr int kWarps = (H / 8) / 32;
  static_assert(H % (8 * 32) == 0, "H must map to whole warps");
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int offset = rank * H + tid * 8;

  const uint4 wv =
      *reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * kRow + offset);
  const half* hw = reinterpret_cast<const half*>(&wv);
  float values[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const uint4 xv = *reinterpret_cast<const uint4*>(
        x + static_cast<size_t>(m) * kRow + offset);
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
    out[static_cast<size_t>(tid) * D + row] = __float2half_rn(sum);
  }
}

// blockIdx.y < 32 computes the eight gate splits for four branches; blockIdx.y
// 32 turns the ring-reduced down partial into silu(x / 4).
template <int H, int D>
__global__ __launch_bounds__(32) void post_kernel(
    const half* __restrict__ down_sum,
    const half* __restrict__ x_norm,
    const half* __restrict__ inject,
    half* __restrict__ down_silu,
    float* __restrict__ partials) {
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
  for (int d = tid; d < D; d += 32) {
    const float value =
        __half2float(down_sum[static_cast<size_t>(m) * D + d]) * 0.25f;
    down_silu[static_cast<size_t>(m) * D + d] =
        __float2half_rn(value / (1.f + __expf(-value)));
  }
}

// Each rank computes its stream's up projection from the replicated low-rank
// activation, scales by the normalized stream and 1/4, then the ring sums the
// four streams.
template <int H, int D, int M>
__global__ __launch_bounds__(256) void up_partial_kernel(
    const half* __restrict__ down_silu,
    const half* __restrict__ w_up,
    const half* __restrict__ x_norm,
    half* __restrict__ out,
    int rank) {
  constexpr int kRow = 4 * H;
  constexpr int kVecs = D / 8;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int hidden = blockIdx.x * 8 + warp;
  if (hidden >= H) return;
  const half* w_row = w_up + static_cast<size_t>(rank * H + hidden) * D;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
  for (int vec = lane; vec < kVecs; vec += 32) {
    const uint4 wv = *reinterpret_cast<const uint4*>(w_row + vec * 8);
    const half* hw = reinterpret_cast<const half*>(&wv);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint4 dv = *reinterpret_cast<const uint4*>(
          down_silu + static_cast<size_t>(m) * D + vec * 8);
      const half* hd = reinterpret_cast<const half*>(&dv);
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) sum += __half2float(hd[i]) * __half2float(hw[i]);
      acc[m] += sum;
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float sum = acc[m];
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1)
      sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) {
      const float logit = __half2float(__float2half_rn(sum));
      const float gate = 1.f / (1.f + __expf(-logit));
      const float xv = __half2float(__ldg(
          x_norm + static_cast<size_t>(m) * kRow + rank * H + hidden));
      out[static_cast<size_t>(m) * H + hidden] =
          __float2half_rn(gate * xv * 0.25f);
    }
  }
}

template <int H, int D>
void launch_down(
    int rows,
    const half* x,
    const half* w,
    half* out,
    int rank,
    DLDevice device) {
  using namespace host;
  switch (rows) {
    case 1: LaunchKernel(D, H / 8, device)(down_partial_kernel<H, D, 1>, x, w, out, rank); break;
    case 2: LaunchKernel(D, H / 8, device)(down_partial_kernel<H, D, 2>, x, w, out, rank); break;
    case 3: LaunchKernel(D, H / 8, device)(down_partial_kernel<H, D, 3>, x, w, out, rank); break;
    case 4: LaunchKernel(D, H / 8, device)(down_partial_kernel<H, D, 4>, x, w, out, rank); break;
    case 5: LaunchKernel(D, H / 8, device)(down_partial_kernel<H, D, 5>, x, w, out, rank); break;
    case 6: LaunchKernel(D, H / 8, device)(down_partial_kernel<H, D, 6>, x, w, out, rank); break;
    case 7: LaunchKernel(D, H / 8, device)(down_partial_kernel<H, D, 7>, x, w, out, rank); break;
    case 8: LaunchKernel(D, H / 8, device)(down_partial_kernel<H, D, 8>, x, w, out, rank); break;
    default: RuntimeCheck(false, "sharded HC down supports 1 to 8 rows");
  }
}

template <int H, int D>
void launch_up(
    int rows,
    const half* down_silu,
    const half* w_up,
    const half* x_norm,
    half* out,
    int rank,
    DLDevice device) {
  using namespace host;
  constexpr int kBlocks = H / 8;
  switch (rows) {
    case 1: LaunchKernel(kBlocks, 256, device)(up_partial_kernel<H, D, 1>, down_silu, w_up, x_norm, out, rank); break;
    case 2: LaunchKernel(kBlocks, 256, device)(up_partial_kernel<H, D, 2>, down_silu, w_up, x_norm, out, rank); break;
    case 3: LaunchKernel(kBlocks, 256, device)(up_partial_kernel<H, D, 3>, down_silu, w_up, x_norm, out, rank); break;
    case 4: LaunchKernel(kBlocks, 256, device)(up_partial_kernel<H, D, 4>, down_silu, w_up, x_norm, out, rank); break;
    case 5: LaunchKernel(kBlocks, 256, device)(up_partial_kernel<H, D, 5>, down_silu, w_up, x_norm, out, rank); break;
    case 6: LaunchKernel(kBlocks, 256, device)(up_partial_kernel<H, D, 6>, down_silu, w_up, x_norm, out, rank); break;
    case 7: LaunchKernel(kBlocks, 256, device)(up_partial_kernel<H, D, 7>, down_silu, w_up, x_norm, out, rank); break;
    case 8: LaunchKernel(kBlocks, 256, device)(up_partial_kernel<H, D, 8>, down_silu, w_up, x_norm, out, rank); break;
    default: RuntimeCheck(false, "sharded HC up supports 1 to 8 rows");
  }
}

void down_partial(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView out,
    int64_t rank) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto rows = SymbolicSize{};
  TensorMatcher({rows, 4 * kHidden}).with_dtype<half>().with_device(dev).verify(x);
  TensorMatcher({kLowrank, 4 * kHidden})
      .with_dtype<half>()
      .with_device(dev)
      .verify(w);
  TensorMatcher({rows, kLowrank}).with_dtype<half>().with_device(dev).verify(out);
  const int64_t num_rows = rows.unwrap();
  RuntimeCheck(num_rows >= 1 && num_rows <= kMaxRows, "sharded HC supports 1 to 8 rows");
  RuntimeCheck(rank >= 0 && rank < 4, "sharded HC rank must be in [0, 4)");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
      "sharded HC down operands must be 16-byte aligned");
  launch_down<kHidden, kLowrank>(
      static_cast<int>(num_rows),
      static_cast<const half*>(x.data_ptr()),
      static_cast<const half*>(w.data_ptr()),
      static_cast<half*>(out.data_ptr()),
      static_cast<int>(rank),
      dev.unwrap());
}

void post(
    tvm::ffi::TensorView down_sum,
    tvm::ffi::TensorView x_norm,
    tvm::ffi::TensorView inject,
    tvm::ffi::TensorView down_silu,
    tvm::ffi::TensorView partials) {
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
  RuntimeCheck(num_rows >= 1 && num_rows <= kMaxRows, "sharded HC supports 1 to 8 rows");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x_norm.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(inject.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(down_sum.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(down_silu.data_ptr()) % 16 == 0,
      "sharded HC post operands must be 16-byte aligned");
  LaunchKernel(dim3(num_rows, 33), 32, dev.unwrap())(
      post_kernel<kHidden, kLowrank>,
      static_cast<const half*>(down_sum.data_ptr()),
      static_cast<const half*>(x_norm.data_ptr()),
      static_cast<const half*>(inject.data_ptr()),
      static_cast<half*>(down_silu.data_ptr()),
      static_cast<float*>(partials.data_ptr()));
}

void up_partial(
    tvm::ffi::TensorView down_silu,
    tvm::ffi::TensorView w_up,
    tvm::ffi::TensorView x_norm,
    tvm::ffi::TensorView out,
    int64_t rank) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto rows = SymbolicSize{};
  TensorMatcher({rows, kLowrank}).with_dtype<half>().with_device(dev).verify(down_silu);
  TensorMatcher({4 * kHidden, kLowrank})
      .with_dtype<half>()
      .with_device(dev)
      .verify(w_up);
  TensorMatcher({rows, 4 * kHidden}).with_dtype<half>().with_device(dev).verify(x_norm);
  TensorMatcher({rows, kHidden}).with_dtype<half>().with_device(dev).verify(out);
  const int64_t num_rows = rows.unwrap();
  RuntimeCheck(num_rows >= 1 && num_rows <= kMaxRows, "sharded HC supports 1 to 8 rows");
  RuntimeCheck(rank >= 0 && rank < 4, "sharded HC rank must be in [0, 4)");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(down_silu.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(w_up.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(x_norm.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
      "sharded HC up operands must be 16-byte aligned");
  launch_up<kHidden, kLowrank>(
      static_cast<int>(num_rows),
      static_cast<const half*>(down_silu.data_ptr()),
      static_cast<const half*>(w_up.data_ptr()),
      static_cast<const half*>(x_norm.data_ptr()),
      static_cast<half*>(out.data_ptr()),
      static_cast<int>(rank),
      dev.unwrap());
}

}  // namespace sglang::sm70_hc_sharded
