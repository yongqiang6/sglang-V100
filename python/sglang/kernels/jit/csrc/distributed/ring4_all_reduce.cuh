// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/ptx.cuh>

#include <cstdint>
#include <type_traits>
#include <cuda_fp16.h>

namespace sglang {

/// Raw cudaMalloc workspace layout; mirrored by ring4_workspace_size in Python.
template <uint32_t kBlocks, bool kTagged = false>
struct Ring4Workspace {
  uint8_t* base;
  uint64_t capacity;

  SGL_DEVICE uint8_t* first(uint32_t sequence) const {
    return base + (sequence & 1u) * (kTagged ? 6 : 3) * capacity;
  }
  SGL_DEVICE uint8_t* second(uint32_t sequence) const {
    return first(sequence) + (kTagged ? 2 : 1) * capacity;
  }
  SGL_DEVICE uint8_t* scratch() const {
    return base + 6 * capacity;
  }
  SGL_DEVICE uint64_t metadata_offset() const {
    if constexpr (kTagged) {
      return (12 * capacity + 127) & ~uint64_t{127};
    } else {
      return 8 * capacity;
    }
  }
  SGL_DEVICE uint32_t* flag(uint32_t sequence, uint32_t round) const {
    const auto slot = (sequence & 1u) * 2 + round;
    return reinterpret_cast<uint32_t*>(base + metadata_offset() + (slot * kBlocks + blockIdx.x) * 128);
  }
  SGL_DEVICE auto counter() const {
    auto ptr = base + metadata_offset() + 4 * kBlocks * 128;
    if constexpr (kTagged) {
      return reinterpret_cast<uint64_t*>(ptr) + blockIdx.x;
    } else {
      return reinterpret_cast<uint32_t*>(ptr) + blockIdx.x;
    }
  }
  SGL_DEVICE uint64_t* cleanup_flag(uint32_t stage) const {
    static_assert(kTagged);
    // Keep cleanup handshakes separate from the dummy packets at offset 0.
    return reinterpret_cast<uint64_t*>(base + metadata_offset() + (stage * kBlocks + blockIdx.x) * 128 + 32);
  }
};

/// Publish the entire CTA's peer writes before its single-writer ready flag.
template <bool kOptimizeSync>
SGL_DEVICE void ring4_publish(uint32_t* flag, uint32_t sequence) {
  if constexpr (!kOptimizeSync) device::ptx::fence_release_sys();
  // The barrier must precede the leader's release: every producer's stores
  // happen before that release through the CTA barrier's transitive ordering.
  // The optimized path therefore needs no additional fence from each writer.
  __syncthreads();
  if (threadIdx.x == 0) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(flag), "r"(sequence) : "memory");
  }
}

/// Wait on a local, peer-written flag. No remote atomics or diagonal reads.
template <bool kOptimizeSync>
SGL_DEVICE void ring4_wait(const uint32_t* flag, uint32_t sequence) {
  if (threadIdx.x == 0) {
    if constexpr (kOptimizeSync) {
      // SM70 ld.acquire invalidates L1 on every poll. Poll relaxed first and
      // perform the matching acquire once the expected flag has arrived.
      while (device::ptx::load_relaxed_sys(flag) != sequence) {
      }
    }
    while (device::ptx::load_acquire_sys(flag) != sequence) {
    }
  }
  // Propagate the leader's acquire to every payload reader in this CTA.
  __syncthreads();
}

// Each full warp processes 32 adjacent half8 vectors of one 2560-wide
// row. Lanes 0..3 reproduce hc_combine_apply_kernel's eight-split sum.
struct Ring4HCOutput {
  half* output;
  const half* residual;
  const float* partials;

  SGL_DEVICE void store(const device::AlignedVector<half, 8>& y, uint32_t vi) const {
    constexpr uint32_t width = 2560 / 8;
    const uint32_t row = vi / width;
    const uint32_t lane = threadIdx.x % 32;
    float a = 0;
    if (lane < 4) {
      float total = 0;
#pragma unroll
      for (uint32_t s = 0; s < 8; ++s) total += partials[(row * 8 + s) * 4 + lane];
      a = 2.0f / (1.0f + device::math::exp(-total / 4));
    }
#pragma unroll
    for (uint32_t c = 0; c < 4; ++c) {
      const float gate = __shfl_sync(0xffffffff, a, c);
      const uint32_t index = vi + (row * 3 + c) * width;
      device::AlignedVector<half, 8> r;
      r.load(residual, index);
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j)
        r[j] = __float2half_rn(__half2float(r[j]) + gate * __half2float(y[j]));
      r.store(output, index);
    }
  }
};

template <typename Output>
SGL_DEVICE void ring4_store(device::AlignedVector<half, 8>& result, Output output, uint32_t vi) {
  if constexpr (std::is_same_v<Output, Ring4HCOutput>) {
    output.store(result, vi);
  } else {
    result.store(output, vi);
  }
}

/// Keep a bounded number of input vectors and FP32 partials in registers.
template <uint32_t kBlocks, uint32_t kRegisterTiles, bool kOptimizeSync, typename Output>
SGL_DEVICE void ring4_all_reduce_registers(
    const half* __restrict__ input,
    Output output,
    Ring4Workspace<kBlocks> local,
    Ring4Workspace<kBlocks> first_peer,
    Ring4Workspace<kBlocks> second_peer,
    uint32_t num_vecs,
    uint32_t sequence) {
  static_assert(kRegisterTiles >= 1 && kRegisterTiles <= 4);
  using HalfVec = device::AlignedVector<half, 8>;
  using FloatVec = device::AlignedVector<float, 4>;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = kBlocks * blockDim.x;
  HalfVec inputs[kRegisterTiles];
  FloatVec partials[kRegisterTiles][2];
#pragma unroll
  for (uint32_t tile = 0; tile < kRegisterTiles; ++tile) {
    const uint32_t vi = tid + tile * stride;
    if (vi < num_vecs) {
      inputs[tile].load(input, vi);
      device::ptx::st_relaxed_16B(inputs[tile], first_peer.first(sequence), vi);
    }
  }
  ring4_publish<kOptimizeSync>(first_peer.flag(sequence, 0), sequence);
  ring4_wait<kOptimizeSync>(local.flag(sequence, 0), sequence);

#pragma unroll
  for (uint32_t tile = 0; tile < kRegisterTiles; ++tile) {
    const uint32_t vi = tid + tile * stride;
    if (vi < num_vecs) {
      HalfVec received;
      device::ptx::ld_relaxed_16B(received, local.first(sequence), vi);
#pragma unroll
      for (uint32_t part = 0; part < 2; ++part) {
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t element = part * 4 + j;
          partials[tile][part][j] = __half2float(inputs[tile][element]) + __half2float(received[element]);
        }
        device::ptx::st_relaxed_16B(partials[tile][part], second_peer.second(sequence), 2 * vi + part);
      }
    }
  }
  ring4_publish<kOptimizeSync>(second_peer.flag(sequence, 1), sequence);
  ring4_wait<kOptimizeSync>(local.flag(sequence, 1), sequence);

#pragma unroll
  for (uint32_t tile = 0; tile < kRegisterTiles; ++tile) {
    const uint32_t vi = tid + tile * stride;
    if (vi < num_vecs) {
      HalfVec result;
#pragma unroll
      for (uint32_t part = 0; part < 2; ++part) {
        FloatVec received;
        device::ptx::ld_relaxed_16B(received, local.second(sequence), 2 * vi + part);
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          result[part * 4 + j] = __float2half_rn(partials[tile][part][j] + received[j]);
        }
      }
      ring4_store(result, output, vi);
    }
  }
}

/// Two matchings on the cycle: exchange inputs, then exchange FP32 pair sums.
template <uint32_t kBlocks, uint32_t kRegisterTiles, bool kOptimizeSync, typename Output>
SGL_DEVICE void ring4_all_reduce_impl(
    const half* __restrict__ input,
    Output output,
    Ring4Workspace<kBlocks> local,
    Ring4Workspace<kBlocks> first_peer,
    Ring4Workspace<kBlocks> second_peer,
    uint32_t num_vecs) {
  using HalfVec = device::AlignedVector<half, 8>;
  using FloatVec = device::AlignedVector<float, 4>;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = kBlocks * blockDim.x;
  // Geometry stays fixed across shapes, so the same CTA owns each inbox range.
  const uint32_t sequence = *local.counter() + 1u;

  if constexpr (kRegisterTiles > 0) {
    ring4_all_reduce_registers<kBlocks, kRegisterTiles, kOptimizeSync>(
        input, output, local, first_peer, second_peer, num_vecs, sequence);
  } else {
    for (uint32_t vi = tid; vi < num_vecs; vi += stride) {
      HalfVec value;
      value.load(input, vi);
      device::ptx::st_relaxed_16B(value, first_peer.first(sequence), vi);
    }
    ring4_publish<kOptimizeSync>(first_peer.flag(sequence, 0), sequence);
    ring4_wait<kOptimizeSync>(local.flag(sequence, 0), sequence);

    for (uint32_t vi = tid; vi < num_vecs; vi += stride) {
      HalfVec own, received;
      own.load(input, vi);
      device::ptx::ld_relaxed_16B(received, local.first(sequence), vi);
#pragma unroll
      for (uint32_t part = 0; part < 2; ++part) {
        FloatVec partial;
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t element = part * 4 + j;
          partial[j] = __half2float(own[element]) + __half2float(received[element]);
        }
        // Preserve the partial locally; a fast peer may reuse the first inbox
        // after we have published this round's contribution.
        device::ptx::st_relaxed_16B(partial, local.scratch(), 2 * vi + part);
        device::ptx::st_relaxed_16B(partial, second_peer.second(sequence), 2 * vi + part);
      }
    }
    ring4_publish<kOptimizeSync>(second_peer.flag(sequence, 1), sequence);
    ring4_wait<kOptimizeSync>(local.flag(sequence, 1), sequence);

    for (uint32_t vi = tid; vi < num_vecs; vi += stride) {
      HalfVec result;
#pragma unroll
      for (uint32_t part = 0; part < 2; ++part) {
        FloatVec own, received;
        device::ptx::ld_relaxed_16B(own, local.scratch(), 2 * vi + part);
        device::ptx::ld_relaxed_16B(received, local.second(sequence), 2 * vi + part);
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          result[part * 4 + j] = __float2half_rn(own[j] + received[j]);
        }
      }
      ring4_store(result, output, vi);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) *local.counter() = sequence;
}

template <uint32_t kBlocks, uint32_t kRegisterTiles, bool kOptimizeSync>
__global__ void __launch_bounds__(128) ring4_all_reduce_kernel(
    const half* __restrict__ input,
    half* __restrict__ output,
    Ring4Workspace<kBlocks> local,
    Ring4Workspace<kBlocks> first_peer,
    Ring4Workspace<kBlocks> second_peer,
    uint32_t num_vecs) {
  ring4_all_reduce_impl<kBlocks, kRegisterTiles, kOptimizeSync>(
      input, output, local, first_peer, second_peer, num_vecs);
}

}  // namespace sglang

#include "ring4_tagged_all_reduce.cuh"

namespace sglang {

// The same CTA owns a vector and its flags on all ranks, including tail
// CTAs. Reverse both matchings together without changing inbox ownership.
template <uint32_t kBlocks, uint32_t kRegisterTiles, bool kOptimizeSync, bool kTagged>
__global__ void __launch_bounds__(128) ring4_all_reduce_bidirectional_kernel(
    const half* __restrict__ input,
    half* __restrict__ output,
    Ring4Workspace<kBlocks, kTagged> local,
    Ring4Workspace<kBlocks, kTagged> first_peer,
    Ring4Workspace<kBlocks, kTagged> second_peer,
    uint32_t num_vecs) {
  if (blockIdx.x & 1u) {
    const auto tmp = first_peer;
    first_peer = second_peer;
    second_peer = tmp;
  }
  if constexpr (kTagged) {
    ring4_all_reduce_tagged_impl<kBlocks, kRegisterTiles>(
        input, output, local, first_peer, second_peer, num_vecs);
  } else {
    ring4_all_reduce_impl<kBlocks, kRegisterTiles, kOptimizeSync>(
        input, output, local, first_peer, second_peer, num_vecs);
  }
}

template <uint32_t kBlocks, uint32_t kRegisterTiles, bool kOptimizeSync, bool kBidirectional>
__global__ void __launch_bounds__(128) ring4_all_reduce_hc_kernel(
    const half* __restrict__ input,
    Ring4HCOutput output,
    Ring4Workspace<kBlocks> local,
    Ring4Workspace<kBlocks> first_peer,
    Ring4Workspace<kBlocks> second_peer,
    uint32_t num_vecs) {
  const bool reverse = kBidirectional && (blockIdx.x & 1u);
  ring4_all_reduce_impl<kBlocks, kRegisterTiles, kOptimizeSync>(
      input, output, local, reverse ? second_peer : first_peer, reverse ? first_peer : second_peer, num_vecs);
}

template <
    uint32_t kBlocks,
    uint32_t kRegisterTiles = 0,
    bool kOptimizeSync = true,
    bool kTagged = false,
    bool kBidirectional = false>
struct Ring4AllReduceKernel {
  static_assert(kBlocks >= 1 && kBlocks <= 16);
  static_assert(kRegisterTiles <= 4);

  /// Inputs/outputs are flattened views; workspace pointers remain graph-stable.
  static void
  run(tvm::ffi::TensorView input,
      tvm::ffi::TensorView output,
      uint64_t local_ptr,
      uint64_t first_peer_ptr,
      uint64_t second_peer_ptr,
      int64_t capacity) {
    using namespace host;
    auto elements = SymbolicSize{"elements"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({elements}).with_dtype<half>().with_device(device).ensure_alignment(16).verify(input).verify(output);
    launch(input, output, local_ptr, first_peer_ptr, second_peer_ptr, capacity,
           static_cast<half*>(output.data_ptr()), elements.unwrap(), device.unwrap());
  }

  static void run_hc(
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView output,
      uint64_t local_ptr,
      uint64_t first_peer_ptr,
      uint64_t second_peer_ptr,
      int64_t capacity,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView partials) {
    using namespace host;
    static_assert(!kTagged);
    auto rows = SymbolicSize{"rows"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({rows, 2560}).with_dtype<half>().with_device(dev).ensure_alignment(16).verify(input);
    TensorMatcher({rows, 10240}).with_dtype<half>().with_device(dev).ensure_alignment(16).verify(residual).verify(output);
    TensorMatcher({rows, 8, 4}).with_dtype<float>().with_device(dev).verify(partials);
    const auto dst = Ring4HCOutput{
        static_cast<half*>(output.data_ptr()),
        static_cast<const half*>(residual.data_ptr()),
        static_cast<const float*>(partials.data_ptr())};
    launch(input, output, local_ptr, first_peer_ptr, second_peer_ptr, capacity, dst, rows.unwrap() * 2560, dev.unwrap());
  }

  template <typename Output>
  static void launch(
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView output,
      uint64_t local_ptr,
      uint64_t first_peer_ptr,
      uint64_t second_peer_ptr,
      int64_t capacity,
      Output dst,
      int64_t elements,
      DLDevice device) {
    using namespace host;
    CHECK_HOST(capacity > 0 && capacity <= 16 * 1024 * 1024 && capacity % 16 == 0);
    CHECK_HOST(elements > 0 && elements * sizeof(half) <= static_cast<uint64_t>(capacity));
    CHECK_HOST(elements % 8 == 0);
    if constexpr (kRegisterTiles > 0) CHECK_HOST(elements / 8 <= kBlocks * 128 * kRegisterTiles);
    CHECK_HOST(local_ptr && first_peer_ptr && second_peer_ptr);
    CHECK_HOST(local_ptr % 16 == 0 && first_peer_ptr % 16 == 0 && second_peer_ptr % 16 == 0);
    CHECK_HOST(local_ptr != first_peer_ptr && local_ptr != second_peer_ptr && first_peer_ptr != second_peer_ptr);
    CHECK_HOST(input.data_ptr() != output.data_ptr());
    const auto cap = static_cast<uint64_t>(capacity);
    const auto local = Ring4Workspace<kBlocks, kTagged>{reinterpret_cast<uint8_t*>(local_ptr), cap};
    const auto first_peer = Ring4Workspace<kBlocks, kTagged>{reinterpret_cast<uint8_t*>(first_peer_ptr), cap};
    const auto second_peer = Ring4Workspace<kBlocks, kTagged>{reinterpret_cast<uint8_t*>(second_peer_ptr), cap};
    const auto kernel = [] {
      if constexpr (std::is_same_v<Output, Ring4HCOutput>) {
        return ring4_all_reduce_hc_kernel<kBlocks, kRegisterTiles, kOptimizeSync, kBidirectional>;
      } else if constexpr (kBidirectional) {
        return ring4_all_reduce_bidirectional_kernel<kBlocks, kRegisterTiles, kOptimizeSync, kTagged>;
      } else if constexpr (kTagged) {
        return ring4_all_reduce_tagged_kernel<kBlocks, kRegisterTiles>;
      } else {
        return ring4_all_reduce_kernel<kBlocks, kRegisterTiles, kOptimizeSync>;
      }
    }();
    LaunchKernel(kBlocks, 128, device)(
        kernel,
        static_cast<const half*>(input.data_ptr()),
        dst,
        local,
        first_peer,
        second_peer,
        static_cast<uint32_t>(elements / 8));
  }
};

}  // namespace sglang
