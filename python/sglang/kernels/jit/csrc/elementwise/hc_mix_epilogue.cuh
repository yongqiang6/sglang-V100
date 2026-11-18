// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cuda_fp16.h>

namespace sglang {

namespace hc_mix_epilogue_detail {

constexpr int kBranches = 4;
constexpr int kHidden = 2560;
constexpr int kThreads = 64;
constexpr int kVec = 4;
constexpr int kVectorsPerBranch = kHidden / kVec;
static_assert(kHidden % (kThreads * kVec) == 0);

__global__ __launch_bounds__(kThreads) void hc_mix_epilogue_kernel(
    const half* __restrict__ logits, const half* __restrict__ input, half* __restrict__ output) {
  using Vec = device::AlignedVector<half, kVec>;
  const int column = blockIdx.x * kThreads + threadIdx.x;
  const int row = blockIdx.y;
  float sum[kVec] = {};
#pragma unroll
  for (int branch = 0; branch < kBranches; ++branch) {
    const int offset = (row * kBranches + branch) * kVectorsPerBranch + column;
    Vec gate, x;
    gate.load(logits, offset);
    x.load(input, offset);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float logit = __half2float(gate[i]);
      const half probability = __float2half_rn(1.f / (1.f + expf(-logit)));
      // Eager sigmoid and multiply both materialize FP16 results before mean.
      const half product = __hmul(probability, x[i]);
      sum[i] += __half2float(product);
    }
  }
  Vec result;
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    result[i] = __float2half_rn(sum[i] * (1.f / kBranches));
  }
  result.store(output, row * kVectorsPerBranch + column);
}

}  // namespace hc_mix_epilogue_detail

struct HcMixEpilogue {
  static void run(tvm::ffi::TensorView logits, tvm::ffi::TensorView input, tvm::ffi::TensorView output) {
    using namespace host;
    using namespace hc_mix_epilogue_detail;
    auto rows = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({rows, kBranches * kHidden})
        .with_dtype<half>()
        .with_device(device)
        .ensure_alignment(kVec * sizeof(half))
        .verify(logits)
        .verify(input);
    TensorMatcher({rows, kHidden})
        .with_dtype<half>()
        .with_device(device)
        .ensure_alignment(kVec * sizeof(half))
        .verify(output);
    RuntimeCheck(rows.unwrap() >= 1 && rows.unwrap() <= 64, "HC mix epilogue requires 1 to 64 rows");
    LaunchKernel(dim3(kVectorsPerBranch / kThreads, rows.unwrap()), kThreads, device.unwrap())(
        hc_mix_epilogue_kernel,
        static_cast<const half*>(logits.data_ptr()),
        static_cast<const half*>(input.data_ptr()),
        static_cast<half*>(output.data_ptr()));
  }
};

}  // namespace sglang
