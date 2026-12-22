// Build with nvcc -O3 -std=c++17 -arch=sm_70 bench_ring4_bandwidth.cu -o bench
// Usage: bench [--peak-only] ROUND1_GBps ROUND2_GBps [input_bytes ...]
// GB/s is decimal, per direction, per GPU. Use the slowest edge of each round.
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t err, const char* call) {
  if (err != cudaSuccess) {
    fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(err));
    exit(1);
  }
}
#define CUDA(call) check((call), #call)

constexpr int bytes = 32 << 20;
constexpr int repeats = 32;
constexpr int count = bytes / sizeof(int4);

__global__ void push(const int4* src, int4* peer) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x)
    peer[i] = src[i];
}

struct Device {
  int4 *src, *dst;
  cudaStream_t stream;
  cudaEvent_t start, stop;
  int blocks;
};

static double measure(Device* gpu, int mask) {
  // XOR 1 pairs 01/23 and XOR 3 pairs 03/12. Each destination has one writer.
  for (int i = 0; i < 4; ++i) {
    CUDA(cudaSetDevice(i));
    auto& d = gpu[i];
    CUDA(cudaMemsetAsync(d.dst, 0, bytes, d.stream));
    CUDA(cudaStreamSynchronize(d.stream));
  }
  std::array<double, 5> samples;
  for (auto& sample : samples) {
    // Interleave submissions. Warmup transfers let all four streams get busy
    // before the long measured burst. No cross-device clock comparison.
    for (int j = -4; j < repeats; ++j) {
      for (int i = 0; i < 4; ++i) {
        CUDA(cudaSetDevice(i));
        auto& d = gpu[i];
        if (j == 0) CUDA(cudaEventRecord(d.start, d.stream));
        push<<<d.blocks, 128, 0, d.stream>>>(d.src, gpu[i ^ mask].dst);
        CUDA(cudaGetLastError());
        if (j == repeats - 1) CUDA(cudaEventRecord(d.stop, d.stream));
      }
    }
    double slowest = INFINITY;
    for (int i = 0; i < 4; ++i) {
      CUDA(cudaSetDevice(i));
      auto& d = gpu[i];
      CUDA(cudaEventSynchronize(d.stop));
      float ms;
      CUDA(cudaEventElapsedTime(&ms, d.start, d.stop));
      double gbps = double(bytes) * repeats / (ms * 1e6);
      printf(" %d->%d=%.2f", i, i ^ mask, gbps);
      slowest = std::min(slowest, gbps);
    }
    printf(" slowest_GBps=%.2f\n", slowest);
    sample = slowest;
  }
  std::vector<unsigned char> data(bytes);
  for (int i = 0; i < 4; ++i) {
    CUDA(cudaSetDevice(i));
    CUDA(cudaMemcpy(data.data(), gpu[i].dst, bytes, cudaMemcpyDeviceToHost));
    for (int x : data) {
      if (x == (i ^ mask) + 1) continue;
      fprintf(stderr, "Peer write verification failed on device %d\n", i);
      exit(1);
    }
  }
  for (int i = 0; i < 3; ++i)
    for (int j = i + 1; j < 5; ++j)
      if (samples[j] < samples[i]) std::swap(samples[i], samples[j]);
  return samples[2];
}

static void report(const char* label, double first, double second, const std::vector<int>& sizes) {
  printf("%s round1_GBps=%.2f round2_GBps=%.2f\n", label, first, second);
  for (int n : sizes) {
    double a = n / (first * 1000), b = 2.0 * n / (second * 1000);
    printf("bytes=%d first_us=%.3f second_us=%.3f serial_payload_us=%.3f x2020_ms=%.3f\n",
           n, a, b, a + b, (a + b) * 2.02);
  }
}

int main(int argc, char** argv) {
  bool offline = argc > 1 && !strcmp(argv[1], "--peak-only");
  int pos = offline ? 2 : 1;
  if (argc < pos + 2) {
    fprintf(stderr, "Usage: %s [--peak-only] ROUND1_GBps ROUND2_GBps [input_bytes ...]\n", argv[0]);
    return 2;
  }
  auto number = [](const char* s) {
    char* end;
    double value = strtod(s, &end);
    if (*end || !std::isfinite(value) || value <= 0) {
      fprintf(stderr, "Expected a positive number, got %s\n", s);
      exit(2);
    }
    return value;
  };
  double first = number(argv[pos]);
  double second = number(argv[pos + 1]);
  std::vector<int> sizes;
  for (pos += 2; pos < argc; ++pos) {
    double n = number(argv[pos]);
    if (n <= 8192 || n > 32768 || fmod(n, 16) != 0) {
      fprintf(stderr, "Expected 16-byte aligned input in (8192, 32768]\n");
      return 2;
    }
    sizes.push_back(int(n));
  }
  if (sizes.empty()) sizes = {10240, 15360, 20480, 25600, 30720};
  report("PEAK", first, second, sizes);
  if (offline) return 0;

  Device gpu[4]{};
  int devices;
  CUDA(cudaGetDeviceCount(&devices));
  if (devices != 4) {
    fprintf(stderr, "Expose exactly four GPUs in NVLink cycle order via CUDA_VISIBLE_DEVICES\n");
    return 2;
  }
  for (int i = 0; i < 4; ++i) {
    CUDA(cudaSetDevice(i));
    auto& d = gpu[i];
    cudaDeviceProp prop;
    CUDA(cudaGetDeviceProperties(&prop, i));
    printf("rank=%d name=%s pci=%04x:%02x:%02x\n", i, prop.name, prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
    d.blocks = prop.multiProcessorCount * 8;
    for (int mask : {1, 3}) CUDA(cudaDeviceEnablePeerAccess(i ^ mask, 0));
    CUDA(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
    CUDA(cudaEventCreate(&d.start));
    CUDA(cudaEventCreate(&d.stop));
    CUDA(cudaMalloc(&d.src, bytes));
    CUDA(cudaMalloc(&d.dst, bytes));
    CUDA(cudaMemsetAsync(d.src, i + 1, bytes, d.stream));
    CUDA(cudaStreamSynchronize(d.stream));
  }
  double bw1 = measure(gpu, 1);
  double bw2 = measure(gpu, 3);
  report("BULK_MODEL", bw1, bw2, sizes);
  return 0;
}
