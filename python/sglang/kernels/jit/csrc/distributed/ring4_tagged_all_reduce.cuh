// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included by ring4_all_reduce.cuh after Ring4Workspace is defined.
namespace sglang {

/// Two scalar u64 packets, each containing payload:u32 and sequence:u32.
/// Both loads and stores use u64 elements: single-copy atomicity applies to
/// each aligned 64-bit element, not to the entire 128-bit vector transaction.
SGL_DEVICE void ring4_packet_store(void* base, uint32_t index, uint32_t x, uint32_t y, uint32_t tag) {
  auto ptr = static_cast<uint8_t*>(base) + static_cast<uint64_t>(index) * 16;
  const uint64_t a = static_cast<uint64_t>(tag) << 32 | x;
  const uint64_t b = static_cast<uint64_t>(tag) << 32 | y;
  asm volatile("st.relaxed.sys.global.v2.u64 [%0], {%1, %2};" : : "l"(ptr), "l"(a), "l"(b) : "memory");
}

/// Wait for both packets and use the payloads returned by those same loads.
SGL_DEVICE uint2 ring4_packet_load(const void* base, uint32_t index, uint32_t tag) {
  auto ptr = static_cast<const uint8_t*>(base) + static_cast<uint64_t>(index) * 16;
  uint64_t a, b;
  do {
    asm volatile("ld.relaxed.sys.global.v2.u64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(ptr) : "memory");
  } while (static_cast<uint32_t>(a >> 32) != tag || static_cast<uint32_t>(b >> 32) != tag);
  return {static_cast<uint32_t>(a), static_cast<uint32_t>(b)};
}

/// Rare wraparound barrier. The full u64 call number cannot alias an old
/// cleanup generation when the low u32 packet tag wraps.
template <uint32_t kBlocks>
SGL_DEVICE void ring4_packet_cleanup_barrier(
    Ring4Workspace<kBlocks, true> local, Ring4Workspace<kBlocks, true> peer, uint32_t stage, uint64_t sequence) {
  __syncthreads();
  if (threadIdx.x == 0) {
    auto send = peer.cleanup_flag(stage);
    auto recv = local.cleanup_flag(stage);
    asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(send), "l"(sequence) : "memory");
    uint64_t observed;
    do {
      asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(observed) : "l"(recv) : "memory");
    } while (observed != sequence);
  }
  __syncthreads();
}

/// Retire all packet tags once per 2^32 calls, including inactive tail data.
template <uint32_t kBlocks>
SGL_DEVICE void ring4_packet_cleanup(
    Ring4Workspace<kBlocks, true> local,
    Ring4Workspace<kBlocks, true> first_peer,
    Ring4Workspace<kBlocks, true> second_peer,
    uint64_t sequence) {
  // Both matchings ensure all four ranks have finished the previous call.
  ring4_packet_cleanup_barrier(local, first_peer, 0, sequence);
  ring4_packet_cleanup_barrier(local, second_peer, 1, sequence);
  // Keep the same logical-vector/CTA ownership as the payload kernels. A
  // flattened byte sweep would let a slow CTA erase a peer's new packets.
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (uint32_t vi = tid; vi < local.capacity / 16; vi += kBlocks * blockDim.x) {
#pragma unroll
    for (uint32_t epoch = 0; epoch < 2; ++epoch) {
#pragma unroll
      for (uint32_t p = 0; p < 2; ++p)
        ring4_packet_store(local.first(epoch), 2 * vi + p, 0, 0, 0);
#pragma unroll
      for (uint32_t p = 0; p < 4; ++p)
        ring4_packet_store(local.second(epoch), 4 * vi + p, 0, 0, 0);
    }
  }
  if (threadIdx.x == 0) {
#pragma unroll
    for (uint32_t epoch = 0; epoch < 2; ++epoch) {
#pragma unroll
      for (uint32_t round = 0; round < 2; ++round)
        ring4_packet_store(local.flag(epoch, round), 0, 0, 0, 0);
    }
  }
  // No producer may reuse a slot until all matching consumers cleared it.
  ring4_packet_cleanup_barrier(local, first_peer, 2, sequence);
  ring4_packet_cleanup_barrier(local, second_peer, 3, sequence);
}

/// Exchange independent vectors without CTA barriers or separate ready flags.
template <uint32_t kBlocks, uint32_t kTiles>
SGL_DEVICE void ring4_packet_tiles(
    const half* __restrict__ input,
    half* __restrict__ output,
    Ring4Workspace<kBlocks, true> local,
    Ring4Workspace<kBlocks, true> first_peer,
    Ring4Workspace<kBlocks, true> second_peer,
    uint32_t first_vec,
    uint32_t num_vecs,
    uint32_t epoch,
    uint32_t tag) {
  using HalfVec = device::AlignedVector<half, 8>;
  using Words = device::AlignedVector<uint32_t, 4>;
  using FloatVec = device::AlignedVector<float, 4>;
  HalfVec inputs[kTiles];
  FloatVec partials[kTiles][2];
#pragma unroll
  for (uint32_t tile = 0; tile < kTiles; ++tile) {
    const uint32_t vi = first_vec + tile * kBlocks * 128;
    if (vi < num_vecs) {
      inputs[tile].load(input, vi);
      const auto words = *reinterpret_cast<const Words*>(&inputs[tile]);
#pragma unroll
      for (uint32_t p = 0; p < 2; ++p)
        ring4_packet_store(first_peer.first(epoch), 2 * vi + p, words[2 * p], words[2 * p + 1], tag);
    }
  }
#pragma unroll
  for (uint32_t tile = 0; tile < kTiles; ++tile) {
    const uint32_t vi = first_vec + tile * kBlocks * 128;
    if (vi < num_vecs) {
      Words words;
#pragma unroll
      for (uint32_t p = 0; p < 2; ++p) {
        const auto pair = ring4_packet_load(local.first(epoch), 2 * vi + p, tag);
        words[2 * p] = pair.x;
        words[2 * p + 1] = pair.y;
      }
      const auto received = *reinterpret_cast<const HalfVec*>(&words);
#pragma unroll
      for (uint32_t part = 0; part < 2; ++part) {
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t element = part * 4 + j;
          partials[tile][part][j] = __half2float(inputs[tile][element]) + __half2float(received[element]);
        }
#pragma unroll
        for (uint32_t p = 0; p < 2; ++p)
          ring4_packet_store(
              second_peer.second(epoch),
              4 * vi + 2 * part + p,
              __float_as_uint(partials[tile][part][2 * p]),
              __float_as_uint(partials[tile][part][2 * p + 1]),
              tag);
      }
    }
  }
#pragma unroll
  for (uint32_t tile = 0; tile < kTiles; ++tile) {
    const uint32_t vi = first_vec + tile * kBlocks * 128;
    if (vi < num_vecs) {
      HalfVec result;
#pragma unroll
      for (uint32_t part = 0; part < 2; ++part) {
#pragma unroll
        for (uint32_t p = 0; p < 2; ++p) {
          const auto pair = ring4_packet_load(local.second(epoch), 4 * vi + 2 * part + p, tag);
          result[part * 4 + 2 * p] = __float2half_rn(partials[tile][part][2 * p] + __uint_as_float(pair.x));
          result[part * 4 + 2 * p + 1] = __float2half_rn(partials[tile][part][2 * p + 1] + __uint_as_float(pair.y));
        }
      }
      result.store(output, vi);
    }
  }
}

template <uint32_t kBlocks, uint32_t kRegisterTiles>
SGL_DEVICE void ring4_all_reduce_tagged_impl(
    const half* __restrict__ input,
    half* __restrict__ output,
    Ring4Workspace<kBlocks, true> local,
    Ring4Workspace<kBlocks, true> first_peer,
    Ring4Workspace<kBlocks, true> second_peer,
    uint32_t num_vecs) {
  const uint32_t low = static_cast<uint32_t>(*local.counter() + 1);
  const uint32_t epoch = low & 1u;
  // Zero is the initialization/cleanup marker, never a live packet tag.
  const uint32_t tag = low ? low : UINT32_MAX;
  if (low == 0) ring4_packet_cleanup(local, first_peer, second_peer, *local.counter() + 1);
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (blockIdx.x * blockDim.x >= num_vecs) {
    // Empty CTAs still participate in both matchings across shape changes.
    if (threadIdx.x == 0) {
      ring4_packet_store(first_peer.flag(epoch, 0), 0, 0, 0, tag);
      ring4_packet_load(local.flag(epoch, 0), 0, tag);
      ring4_packet_store(second_peer.flag(epoch, 1), 0, 0, 0, tag);
      ring4_packet_load(local.flag(epoch, 1), 0, tag);
    }
  } else if constexpr (kRegisterTiles > 0) {
    ring4_packet_tiles<kBlocks, kRegisterTiles>(
        input, output, local, first_peer, second_peer, tid, num_vecs, epoch, tag);
  } else {
    for (uint32_t vi = tid; vi < num_vecs; vi += kBlocks * 128)
      ring4_packet_tiles<kBlocks, 1>(input, output, local, first_peer, second_peer, vi, num_vecs, epoch, tag);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    // Reload only in the leader rather than keep the full u64 call number
    // live across every packet-poll loop (which otherwise spills on SM90).
    volatile uint64_t* counter = local.counter();
    *counter = *counter + 1;
  }
}

template <uint32_t kBlocks, uint32_t kRegisterTiles>
__global__ void __launch_bounds__(128) ring4_all_reduce_tagged_kernel(
    const half* __restrict__ input,
    half* __restrict__ output,
    Ring4Workspace<kBlocks, true> local,
    Ring4Workspace<kBlocks, true> first_peer,
    Ring4Workspace<kBlocks, true> second_peer,
    uint32_t num_vecs) {
  ring4_all_reduce_tagged_impl<kBlocks, kRegisterTiles>(
      input, output, local, first_peer, second_peer, num_vecs);
}

}  // namespace sglang
