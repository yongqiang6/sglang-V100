// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <sgl_kernel/distributed/ptx.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

namespace sglang::hc_pair {

// Each CTA always owns the same vectors and its own sequence. Two banks
// suffice: sending n+2 requires receiving n+1, which the peer can only
// publish after finishing its reads of n on the ordered execution stream.
template <int Elements, int Blocks>
struct alignas(128) Inbox {
  half data[2][Elements];
  struct alignas(128) State {
    uint32_t ready[2];
    uint32_t count;
  };
  State state[Blocks];
};

constexpr int kBlocks = 16;
constexpr int kThreads = 128;
struct Workspace {
  // post uses one warp per active row. Rows omitted by a smaller graph
  // keep their own counters. Never alias them with the strided exchange.
  Inbox<8 * 320, 8> post;
  Inbox<256 * 2560, kBlocks> reduce;
};

/// Bytes reserved at a 128-byte aligned offset in each rank's IPC allocation.
inline int64_t workspace_size() {
  return sizeof(Workspace);
}

inline Workspace* checked_ptr(uint64_t ptr) {
  CHECK_HOST(ptr && ptr % alignof(Workspace) == 0);
  return reinterpret_cast<Workspace*>(ptr);
}

template <bool Silu, int Elements, int Blocks>
SGL_DEVICE void exchange(
    const half* input, half* output, Inbox<Elements, Blocks>& local,
    Inbox<Elements, Blocks>& peer, int begin, int end, int stride) {
  using Vec = device::AlignedVector<half, 8>;
  auto& state = local.state[blockIdx.x];
  const uint32_t seq = state.count + 1u;
  const uint32_t bank = seq & 1u;
  for (int i = begin; i < end; i += stride) {
    Vec v;
    v.load(input, i);
    device::ptx::st_relaxed_16B(v, peer.data[bank], i);
  }
  // A single release after the CTA barrier publishes all its stores.
  // Poll only local memory. The partner never needs remote atomics.
  __syncthreads();
  if (threadIdx.x == 0) {
    auto* ready = &peer.state[blockIdx.x].ready[bank];
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ready), "r"(seq) : "memory");
    while (device::ptx::load_relaxed_sys(&state.ready[bank]) != seq) {}
    while (device::ptx::load_acquire_sys(&state.ready[bank]) != seq) {}
    state.count = seq;
  }
  __syncthreads();
  for (int i = begin; i < end; i += stride) {
    Vec own, other, result;
    own.load(input, i);
    device::ptx::ld_relaxed_16B(other, local.data[bank], i);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      // Preserve the packed Ring4 sum with the other pair's zero slot,
      // including signed zero and the FP16 rounding point before SiLU.
      const float sum = __half2float(own[j]) + __half2float(other[j]);
      const half reduced = __float2half_rn(__fadd_rn(sum, 0.f));
      if constexpr (Silu) {
        const float v = __half2float(reduced) * 0.25f;
        result[j] = __float2half_rn(v / (1.f + __expf(-v)));
      } else {
        result[j] = reduced;
      }
    }
    result.store(output, i);
  }
}

__global__ __launch_bounds__(kThreads) void hc_pair_reduce_kernel(
    const half* input, half* output, Workspace* local, Workspace* peer, int vecs) {
  exchange<false>(input, output, local->reduce, peer->reduce,
                  blockIdx.x * kThreads + threadIdx.x, vecs, kBlocks * kThreads);
}

/// Exchange FP16 partials with the first neighbor only.
inline void reduce(tvm::ffi::TensorView input, tvm::ffi::TensorView output,
                   uint64_t local, uint64_t peer) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto rows = SymbolicSize{};
  auto cols = SymbolicSize{};
  TensorMatcher({rows, cols}).with_dtype<half>().with_device(dev).ensure_alignment(16).verify(input).verify(output);
  CHECK_HOST(rows.unwrap() >= 1 && rows.unwrap() <= 256);
  CHECK_HOST(cols.unwrap() == 320 || cols.unwrap() == 2560);
  const int vecs = rows.unwrap() * cols.unwrap() / 8;
  LaunchKernel(kBlocks, kThreads, dev.unwrap())(
      hc_pair_reduce_kernel, static_cast<const half*>(input.data_ptr()),
      static_cast<half*>(output.data_ptr()), checked_ptr(local), checked_ptr(peer), vecs);
}

}  // namespace sglang::hc_pair
