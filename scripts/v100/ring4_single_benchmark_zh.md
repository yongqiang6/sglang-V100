# 四卡 V100 单流 Ring4 AllReduce 测试记录

## 已知结果

本次单流 profiling 中，`sglang::ring4_all_reduce_kernel<4u, 4u, true>` 累计 **41.84 ms**，占 **10.7%**，共 **2020 次**，平均 **20.71 µs/次**。该均值比 40.52 ms 那次历史记录高 3.3%，比 33.11 ms 那次高 26.4%。原始 trace、每次消息大小和各 rank 的时间线尚未核对，暂时无法判断差异来自链路、同步还是模型负载。

| 数据来源 | 调用次数 | 累计耗时 | 平均耗时 |
|---|---:|---:|---:|
| 本次用户提供的 profiling | 2020 | 41.84 ms | 20.71 µs |
| [历史四 tile 记录](ring4_all_reduce.md#tagged-packets-an-opt-in-latency-experiment) | 2020 | 40.52 ms | 20.06 µs |
| [历史版本 3bc1df7 复测](ring4_all_reduce.md)，单流 MTP 接受率 50% | 2020 | 33.11 ms | 16.39 µs |

本地已用 CUDA 11.5 编译带宽基准并验证离线计算。当前环境没有 V100，以下硬件实测结果待填。

## 估算纯传输时间

[Ring4 寄存器实现](../../python/sglang/kernels/jit/csrc/distributed/ring4_all_reduce.cuh) 在默认逻辑 rank 顺序下分两轮交换数据。设每卡 FP16 输入为 S 字节。

| 轮次 | 同时双向传输的 rank 对 | 每卡发送量 | 单向带宽 |
|---|---|---:|---|
| 第一轮，FP16 输入 | 0 ↔ 1、2 ↔ 3 | S | B1 |
| 第二轮，FP32 部分和 | 0 ↔ 3、1 ↔ 2 | 2S | B2 |

每轮取最慢方向的带宽，单位为十进制 GB/s。按两轮串行、收发全双工估算，同轮接收不再加倍计时。

```text
T_us = S / (1000 × B1) + 2S / (1000 × B2)
T_2020_ms = T_us × 2020 / 1000
```

以 FP16 输入形状 `[4, 2560]` 为例，S = 20480 字节。下表假设 2020 次输入大小相同。

| B1 (GB/s) | B2 (GB/s) | 单次传输 (µs) | 2020 次累计 (ms) |
|---:|---:|---:|---:|
| 50 | 50 | 1.229 | 2.482 |
| 50 | 25 | 2.048 | 4.137 |
| 25 | 25 | 2.458 | 4.964 |

**20 KiB 和表中带宽都是示例。** 四 CTA、四 tile 分支只把输入范围限定在大于 8 KiB、至多 32 KiB。实际行数还受 MTP verify 和 CUDA Graph 补齐影响。模型忽略了小消息启动、信号同步、归约运算和 rank 到达偏差，各 CTA 的两轮通信也可能部分重叠。因此不能用 20.71 µs 减去表中数值推算可节省时间。

## 复测步骤

在仓库根目录执行。编译需要支持 SM70 的 CUDA 工具链，跑单流基准还需要配置好当前仓库的 SGLang、PyTorch 和 CUPTI。

### 1. 编译并验证离线计算

```bash
nvcc -O3 -std=c++17 -arch=sm_70 scripts/v100/bench_ring4_bandwidth.cu -o /tmp/bench_ring4_bw
/tmp/bench_ring4_bw --peak-only 50 25 20480
```

预期输出包括 `serial_payload_us=2.048 x2020_ms=4.137`。此模式无需 GPU。

### 2. 核对拓扑并测量链路

选择四张空闲卡，按 NVLink 环顺序填写 GPU 编号。用程序输出的 PCI 地址核对 rank 映射。以下示例对应物理环 0 → 1 → 5 → 4 → 0。

```bash
set -o pipefail
git rev-parse HEAD
nvidia-smi topo -m | tee ring4-topo.log
nvidia-smi nvlink -s | tee ring4-links.log
export CUDA_VISIBLE_DEVICES=0,1,5,4
/tmp/bench_ring4_bw 50 25 20480 | tee bandwidth.log
```

[带宽基准](bench_ring4_bandwidth.cu) 的前两个参数为 B1、B2，请根据各轮最慢 GPU 对的单向峰值调整。第三个参数起为输入字节数，省略后覆盖 10、15、20、25、30 KiB。

- `PEAK` 使用传入的峰值计算。程序不会自动识别 NVLink 速率。
- `BULK_MODEL` 使用实测带宽计算。四卡并发向对端写入 32 MiB，每组预热 4 次、计时 32 次。每轮取五组最慢方向带宽的中位数，并检查接收内容。输入字节参数仅影响估算表。
- 若某一方向持续偏慢，先通过 PCI 地址检查配对、NVLink 状态及其他 GPU 负载。P2P 可用本身不能证明数据经过 NVLink。

### 3. 测量实际 Ring4 小消息延迟

沿用上一步的 GPU 顺序，在同一终端执行。若输入大小未知，可去掉 `20480` 扫描全部五种大小。

```bash
bash scripts/v100/bench_ring4_single.sh 20480 2>&1 | tee ring4-single.log
grep -E 'TIMING|KERNEL|PASS' ring4-single.log
```

[启动脚本](bench_ring4_single.sh) 调用[正确性和计时脚本](check_custom_all_reduce.py)，每卡使用一个 CUDA stream，固定四 CTA、寄存器缓存和优化同步，关闭 tagged packets。首个大小会在最后重测，按 shape 编号区分。

| 输出 | 测量方法 | 用途 |
|---|---|---|
| `TIMING` | 关闭 profiler，CUDA Event 测 40 次图重放，每图 101 次归约 | 看各 rank 平均耗时和最慢 rank，包含图间空隙 |
| `KERNEL` | 另开 profiler，20 次图重放 × 101 次归约 | 逐 rank 对比目标 kernel 的均值、P50、P95、最大值 |
| `PASS` | 检查 eager、预热、图捕获与重放结果 | 核对四个 rank 均通过 |

每个 shape、每个 rank 单独检查 2020 次命中，不能将四卡累计时间相加后与单卡对比。101 × 20 仅匹配样本数。原始 trace 和各 rank 日志保存在 `/tmp/v100-custom-ar/`。

## 实测记录与判断

复测时记录提交号、GPU 顺序、CUDA/PyTorch 版本及模型的实际输入大小。每个 shape 和 rank 各填一行。

| 输入字节 | shape 编号 | rank | B1/B2 实测 GB/s | BULK_MODEL µs | TIMING µs | KERNEL 均值/P50/P95/最大值 µs | 正确性 |
|---:|---:|---:|---|---:|---:|---|---|
| 20480 | 0 | 0 | 待测 | 待测 | 待测 | 待测 | 待测 |

如果链路表现稳定且独立 kernel 明显快于模型内的 20.71 µs，优先对齐各 rank 同一次归约的起止时间，检查最晚到达 rank 的前驱算子。如果独立 kernel 也接近 20.71 µs，可进一步测量小消息同步开销，并对照带 profiler 和关闭 profiler 的计时。复核 **10.7%** 还需要相同模型、采样窗口及统计分母的完整推理 profile。
