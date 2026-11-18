# 四卡 NVLink 环两轮 AllReduce：补丁原理解读

对应提交：`a3dab23f76` — `[V100] Add neighbor-only two-round all-reduce for four-GPU rings`。

这个补丁新增了一个面向四卡 NVLink 环的小消息 AllReduce 后端：先在相邻两卡之间交换输入，得到两卡部分和；再换一组邻居交换部分和，使四张卡都得到完整结果。两轮通信在一个 CUDA kernel 内完成。

核心取舍是：**用更多有效载荷和本地缓冲区读写，换取更少的跨卡通信阶段。** 实际收益需要在目标机器上测量。

## 1. 目标拓扑与 rank 映射

目标物理拓扑为：

```text
GPU 0 ─── GPU 1
  │         │
GPU 4 ─── GPU 5
```

四条环边是 `0↔1`、`1↔5`、`5↔4`、`4↔0`，不要求对角卡 `0↔5`、`1↔4` 直接互联。

设置：

```bash
export CUDA_VISIBLE_DEVICES=0,1,5,4
```

后，默认 group rank 与物理 GPU 的对应关系如下。

| group rank | 物理 GPU | 第一轮邻居 | 第二轮邻居 |
| --- | --- | --- | --- |
| 0 | GPU 0 | GPU 1 | GPU 4 |
| 1 | GPU 1 | GPU 0 | GPU 5 |
| 2 | GPU 5 | GPU 4 | GPU 1 |
| 3 | GPU 4 | GPU 5 | GPU 0 |

`SGLANG_RING4_ORDER=0,1,2,3` 表示 **group rank 的环顺序**，不是物理 GPU 编号。它在上述设备映射下对应物理环 `0→1→5→4→0`。

配对逻辑见 [ring4_utils.py](../../python/sglang/srt/distributed/device_communicators/ring4_utils.py)：

```python
position = order.index(rank)
first_peer = order[position ^ 1]
second_peer = order[position ^ 3]
```

异或作用于 rank 在环上的位置。对于四个位置，`^1` 和 `^3` 分别构成两组相邻边；`^2` 才对应对角位置。

## 2. 为什么两轮就能得到四卡之和

假设物理 GPU 0、1、5、4 上的输入向量分别为 `a、b、c、d`，目标是每卡都得到：

```text
a + b + c + d
```

两轮的数据变化如下。

| 阶段 | GPU 0 | GPU 1 | GPU 5 | GPU 4 |
| --- | --- | --- | --- | --- |
| 初始 | a | b | c | d |
| 第一轮：0↔1、5↔4 | a+b | a+b | c+d | c+d |
| 第二轮：0↔4、1↔5 | 完整和 | 完整和 | 完整和 | 完整和 |

第一轮中，GPU 0 与 GPU 1 双向交换各自输入，两边分别得到 `a+b`；GPU 5 与 GPU 4 同样得到 `c+d`。

第二轮改用另外两条环边，让持有 `a+b` 的 GPU 与持有 `c+d` 的 GPU 交换部分和。每卡完成一次本地加法，就得到了完整结果，因此不需要追加 AllGather。

## 3. 为什么第二轮使用 FP32

实际计算过程为：

```text
p = FP32(a) + FP32(b)
q = FP32(c) + FP32(d)
output = FP16(p + q)
```

部分和在存储和第二轮传输时保持 FP32，只在最终输出时转换回 FP16。

例如，四卡同一个元素的输入为：

```text
60000, 60000, -60000, -60000
```

如果第一轮部分和存成 FP16，可能得到 `+Inf` 与 `-Inf`，最终相加成为 NaN。FP32 部分和可以保留 `120000` 与 `-120000`，最终得到 0。

这不意味着结果与 NCCL 逐位一致：不同的浮点求和顺序可能带来不同舍入。因此，性能测试之外还要验证模型输出和 MTP 接受长度。

FP32 也增加了第二轮的通信量：第一轮发送 `S` 字节的 FP16 输入，第二轮发送 `2S` 字节的 FP32 部分和，每卡总计发送 `3S` 字节有效载荷。

## 4. 一个 CUDA kernel 内的执行过程

CUDA 实现见 [ring4_all_reduce.cuh](../../python/sglang/kernels/jit/csrc/distributed/ring4_all_reduce.cuh)，Python 调用入口见 [kernel wrapper](../../python/sglang/kernels/ops/communication/ring4_all_reduce.py)。

服务中的默认配置为：

```text
4 个 CTA × 每 CTA 128 个线程 = 512 个线程
```

每个线程一次处理 8 个 FP16，即 16 字节。第二轮对应的 8 个 FP32 为 32 字节，拆成两次 16 字节访问。

`SGLANG_RING4_NUM_BLOCKS` 可以在启动前调整 CTA 数，默认 4；1–16 选择固定配置，同一工作区区域的 CTA 数跨消息大小和 graph 保持固定。0 启用第 17 节的自动模式，用独立区域分别处理 4 CTA 和 16 CTA。减少 CTA 会减少标志发布和等待，但也会降低数据处理的并行度，需要实测取舍。

一个 CTA 的逻辑执行顺序如下：

```text
sequence = 本 CTA 的 counter + 1
epoch = sequence & 1

1. 将本地 FP16 输入片段写入第一轮邻居的 inbox
2. 发布第一轮 ready 标志
3. 等待自己的第一轮 inbox ready

4. 读取邻居输入，计算 FP32 部分和
5. 将部分和保存在寄存器或本地 scratch
6. 同时将部分和写入第二轮邻居的 inbox
7. 发布第二轮 ready 标志
8. 等待自己的第二轮 inbox ready

9. 读取本地部分和与收到的部分和，相加并转成 FP16 输出
10. 更新本 CTA 的 counter
```

各 CTA 处理不同的向量片段，每个 CTA 只等待邻居上对应 CTA 的数据，不需要在 kernel 内执行全 GPU barrier。

CTA 数和线程数跨消息大小保持固定，确保每段 inbox 始终由相同的 CTA 负责，使用相同的标志和计数器。

后续优化增加了寄存器缓存：默认 4 个 CTA 时，8 KiB 以内每线程最多缓存一个 16 字节输入向量及其 FP32 部分和；8–32 KiB 时最多缓存四个向量；更大的消息继续走 scratch 循环。这样，小消息减少了一次输入重读和 FP32 scratch 的写入、读出，每卡每次调用减少 `5S` 字节逻辑本地内存访问，但 NVLink 有效载荷仍为 `3S`。SM70 编译结果分别使用 31、56 个寄存器/线程，无 spill。`SGLANG_RING4_USE_REGISTER_CACHE=0` 可关闭这项优化。

所有分支共享同一份 workspace、sequence 和固定的 CTA 分片，因此不同大小的 graph 可以在寄存器路径和 scratch 路径之间切换。寄存器缓存没有额外减少工作区分配量。

**两轮通信不等于两次 kernel launch。** 这个实现只有一次 launch。标准 NCCL Ring 同样可以在一个 kernel 内执行多轮通信，因此优化目标是减少跨卡依赖阶段，而不是将六次 launch 合并成一次。[NCCL Ring 源码](https://github.com/NVIDIA/nccl/blob/master/src/device/all_reduce.h)

## 5. 只映射邻卡，如何完成初始化

运行时资源管理见 [Ring4AllReduce](../../python/sglang/srt/distributed/device_communicators/ring4_all_reduce.py)。

初始化先检查：

- 恰好四个 rank，位于同一节点，GPU 为 CUDA SM70 或以上。
- 四卡对环顺序、消息上限和 CTA 数量的配置一致。
- 每个 rank 与自己的两张邻卡都有 NVLink/P2P 能力。

随后预编译 JIT 模块，并为每张卡分配固定工作区、导出 CUDA IPC handle。JIT 编译和 IPC 初始化的错误会通过 CPU 组交换，避免某个 rank 已经失败，其他 rank 却继续启用这条路径。

四卡使用 Gloo 交换 IPC handle 元数据，但每张卡只对两张邻卡执行 IPC open。

**元数据全收集不等于 GPU 内存全互联访问。** Gloo 交换属于 CPU 控制面；实际传入 kernel 的工作区指针只有：

```text
local_workspace
first_peer_workspace
second_peer_workspace
```

例如，GPU 0 只持有本地、GPU 1 和 GPU 4 的工作区指针，没有 GPU 5 的指针。

## 6. 工作区布局与空间成本

令最大输入字节数为 `C`，CTA 数量为 `N`，工作区布局为：

```text
[0, C)          epoch 0 第一轮 FP16 inbox
[C, 3C)         epoch 0 第二轮 FP32 inbox

[3C, 4C)        epoch 1 第一轮 FP16 inbox
[4C, 6C)        epoch 1 第二轮 FP32 inbox

[6C, 8C)        本地 FP32 scratch

后续区域          ready flags 与本地 counters
```

两个 epoch 的 inbox 占 `6C`，本地 scratch 占 `2C`，主体合计 `8C`。

ready 标志按 epoch、轮次、CTA 分开，共有 `2×2×N` 个。每个标志使用一个 128 字节隔离槽，发布时只写一个 32 位序号。每个 CTA 另有一个 32 位本地 counter。

完整分配公式为：

```text
workspace_bytes = 8C + (4 × 128 + 4) × N
```

默认 `C=128 KiB`、`N=4` 时，每卡分配：

```text
1,050,640 字节，约 1.002 MiB
```

提高消息上限也会按比例增加工作区。例如把 `C` 提高到 16 MiB，工作区主体就会达到每卡 128 MiB。

## 7. 双缓冲、sequence 和 scratch 分别解决什么问题

### 7.1 双缓冲避免下一次调用覆盖旧消息

四卡不会始终同步推进。例如，GPU 0 和 GPU 4 可能已完成第二轮交换，而 GPU 1、GPU 5 虽然发出了第一轮输入，却还没读完自己收到的数据。

这时 GPU 0 可以开始下一次 AllReduce，并再次给 GPU 1 写输入。如果始终使用同一个 inbox，GPU 1 尚未读取的旧消息就可能被覆盖。

补丁通过：

```cpp
epoch = sequence & 1u;
```

让连续两次调用交替使用不同 inbox。ready 标志存储完整 sequence，接收方等待的是“本次消息准备好”，而不是一个一直为真的布尔标志。

重用同一 epoch 需要再推进两次调用；两组配对形成的依赖保证对应旧消息已被消费。这是协议正确性的一部分，不是仅靠分配两份内存就能自动获得的保证。

### 7.2 sequence 不需要每次由 CPU 重置

sequence 由 GPU 上的 CTA counter 推导：

```cpp
const uint32_t sequence = *local.counter() + 1u;
```

每次调用完成后，由该 CTA 的线程 0 更新 counter。counter 是本地、单写者状态，因此不需要远端 atomic。

工作区只在初始化时清零，正常调用依靠 sequence 区分消息，不需要每次清空 inbox。

### 7.3 scratch 保留本次调用自己的部分和

当前 rank 发出第二轮部分和后，其他 rank 可能继续推进并复用第一轮 inbox。因此，最终计算不能重新依赖第一轮收到的数据。

代码在发出第二轮消息时，同时把自己的 FP32 部分和保存到本地 scratch。最终读取的是：

```text
本地 scratch 中的部分和 + 第二轮收到的部分和
```

## 8. 跨 GPU 的内存可见性

payload 和 ready 标志位于不同地址，必须保证接收方不会“先看到 ready，再读到尚未准备好的数据”。

开启默认的 `SGLANG_RING4_OPT_SYNC=1` 时，发送方的顺序为：

```text
各线程写 payload
    ↓
CTA 内 __syncthreads()
    ↓
线程 0 用 st.release.sys 发布 sequence
```

接收方的顺序为：

```text
线程 0 用 ld.relaxed.sys 轮询 sequence
    ↓
观察到目标 sequence 后，用 ld.acquire.sys 确认
    ↓
CTA 内 __syncthreads()
    ↓
各线程读取 payload
```

CTA barrier 把所有生产线程的写入传递到线程 0；线程 0 再用系统作用域的 release 发布 ready。顺序为 `各线程写入 → CTA barrier → 线程 0 release → 接收方 acquire → CTA barrier → 各线程读取`，通过 PTX causality 的传递性建立可见性。因此可以去掉发布前所有线程额外执行的 fence。接收端先 relaxed 轮询，再 acquire，避免在 SM70 上每次失败轮询都触发 L1 invalidate。[PTX release/acquire 与传递性说明](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#release-and-acquire-patterns)

设置 `SGLANG_RING4_OPT_SYNC=0` 可恢复之前的同步方式：每个写线程执行 `fence.acq_rel.sys`，CTA barrier 后线程 0 发布 release；接收方在循环中直接执行 acquire。将它与寄存器缓存同时关闭，即可与此次优化前的路径做 A/B 对比。

**V100 指令兼容性修正：**初版调用的独立指令 `fence.release.sys` 要求 SM90+，不能用于 SM70 的 V100。CUDA 12.8 的 ptxas 接受这段代码，却生成了 NVIDIA `nvdisasm` 无法反汇编的两条指令，对应两轮发布点；实机首次 eager 执行报告 `illegal instruction`。共享 helper 已改为 SM70+ 支持的 `fence.acq_rel.sys`，以更强的 acquire-release 语义满足这里的 release 需求。`st.release.sys` 和 `ld.acquire.sys` 属于不同指令，在 SM70 上支持，保留原样。[PTX fence 架构要求](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar)

这里的 fence 是内存顺序操作，不是 CPU 同步；归约执行期间没有 Gloo 控制消息参与。

同步标志与数据完全分开，所以全零、NaN、Inf 都是普通 payload，不会被当成“数据未到达”的标记。协议也不使用远端 atomic。

## 9. CUDA Graph 为什么可以直接复用

这个实现对 CUDA Graph 的要求比较简单：

- 工作区与邻居 IPC 映射在初始化时固定下来。
- 其他 GPU 只访问工作区，不直接访问本 rank 的模型输入 tensor。
- sequence 在 GPU kernel 执行时读取和更新，没有被 Python 固定进 graph。

例如，Graph A 含三次归约，Graph B 含两次归约：

```text
Graph A replay：sequence 推进三次
Graph B replay：接着推进两次
Graph A replay：继续推进三次
```

调用次数为奇数也不会要求 CPU 重置 epoch。不同 shape 的 graph 可以沿用同一工作区，只要调用保持有序。

运行时 `capture()` 因此只保留一个 `yield`：它遵循 SGLang 的接口，不额外注册 graph-input 指针。实际 graph 记录仍由外层 CUDA Graph 框架完成。

**共享同一个 communicator 的调用必须在 GPU 上有序执行。** 同一 stream 顺序调用可以；不同 stream 之间有明确依赖也可以；独立并发调用不能直接共用这份工作区。

## 10. SGLang 分发和资源释放

### 10.1 服务中的选择条件

打开 `SGLANG_ENABLE_RING4_ALL_REDUCE` 后，[custom all-reduce 分发入口](../../python/sglang/srt/distributed/device_communicators/custom_all_reduce.py) 对四 rank 组选用 Ring4。

每次调用还需满足：

- 输入位于 communicator 对应设备。
- dtype 为 FP16，tensor 连续。
- 输入非空，大小不超过配置上限。
- 输入字节数和起始地址均为 16 字节对齐。

未通过的张量继续走现有分发，通常是 NCCL。AllGather 保持原有路径。

对于 `[rows, 2560]` 的 FP16 归约张量：

| 行数 | 输入大小 | 默认 128 KiB 上限内 |
| --- | --- | --- |
| 1 | 5 KiB | 是 |
| 4 | 20 KiB | 是 |
| 16 | 80 KiB | 是 |
| 32 | 160 KiB | 否 |

128 KiB 是初始实验上限，还不是实测得到的最优切换点。

### 10.2 正常退出时的资源顺序

正常关闭顺序为：

```text
等待本 GPU 工作完成
    ↓
四卡 barrier
    ↓
各卡关闭邻居 IPC 映射
    ↓
再次 barrier
    ↓
各卡释放自己的工作区
```

第二次 barrier 确保所有 importer 已解除映射，exporter 才释放内存。因此 [GroupCoordinator](../../python/sglang/srt/distributed/parallel_state.py) 会在销毁进程组之前调用此 communicator 的 `close()`。

析构函数不发起 collective，避免其他 rank 已退出后再等待它们。

## 11. 与标准 Ring 的性能取舍

设每卡输入大小为 `S`，只统计发送的有效载荷：

| 算法 | 通信阶段 | 每卡发送有效载荷 |
| --- | --- | --- |
| 标准四卡 Ring | 6 轮 | `1.5S` |
| 当前 Ring4 | 2 轮 | `S + 2S = 3S` |

标准 Ring 的 reduce-scatter 与 all-gather 合计为 `2×(4−1)` 轮；每轮按四分之一输入大小计，有效载荷合计 `1.5S`。当前 Ring4 发送一次完整 FP16 输入和一次完整 FP32 部分和，所以为 `3S`。

**当前实现的有效载荷发送量是标准 Ring 的两倍。** 这里不包含 LL 协议字段、NVLink 包开销及其他实现细节，不能直接视为实际链路字节数比较。

忽略多 channel、分块流水等细节，可以用下面的模型理解设计：

```text
标准 Ring：6α + 1.5S / B + 其他开销
Ring4：    2α +   3S / B + 其他开销
```

`α` 表示通信阶段固定成本，`B` 表示有效带宽。消息小时，阶段数减少可能更重要；消息变大后，额外传输、本地 scratch 读写和 fence 成本会变得明显。

这个模型不能直接预测微秒数，也不能由 `6/2` 推出三倍加速。

## 12. 已做的验证与验证边界

截至该补丁提交，已完成：

- CUDA 12.8、SM70 内核及完整 FFI 绑定编译，包括项目固定的 `apache-tvm-ffi==0.1.11` 头文件。
- SM70 编译报告为 38 个寄存器、没有 spill。
- CPU 检查全部 24 种 rank 环顺序，验证通信只使用环边且四份输入均参与最终求和。
- 有限状态模型检查三次连续调用的 rank 交错，并找到单缓冲发生覆盖的反例。
- Python 静态检查、格式检查、测试注册检查和补丁空白检查。

已经编写但尚未在 GPU 上运行的[数值测试](../../test/registered/kernels/ops/communication/test_custom_all_reduce.py)覆盖：

- 不同消息大小与 CUDA Graph 之间反复切换。
- 奇数归约次数导致的 epoch 切换。
- 全零、NaN、Inf 和负数输入。
- FP16 中间溢出抵消场景。
- 随机输入与 FP32 NCCL 参考结果比较。
- 超出大小上限、错误 dtype、地址不对齐的回退资格检查。

CPU 模型验证消息流程，不能替代 GPU 内存可见性和实际驱动行为的验证。用户后续提供的 V100 模型 profile 见第 14 节；此次新增优化的 GPU 数值测试和性能测量仍未执行。

kernel 中的 `ring4_wait()` 没有设备端超时；测试脚本提供的阶段超时属于宿主侧诊断机制。各 rank 的调用顺序、shape 和配置仍必须一致。

## 13. 在目标机器上测试

### 13.1 独立正确性与延迟测试

从仓库根目录、在服务使用的 Python/CUDA 环境中运行：

```bash
CUDA_VISIBLE_DEVICES=0,1,5,4 \
torchrun --standalone --nproc-per-node=4 \
  scripts/v100/check_custom_all_reduce.py \
  --backend ring4 --layers 7 --benchmark-replays 200
```

同口径 NCCL 对照：

```bash
CUDA_VISIBLE_DEVICES=0,1,5,4 \
NCCL_P2P_LEVEL=NVL NCCL_ALGO=Ring NCCL_PROTO=LL \
torchrun --standalone --nproc-per-node=4 \
  scripts/v100/check_custom_all_reduce.py \
  --backend nccl --layers 7 --benchmark-replays 200
```

[诊断脚本](check_custom_all_reduce.py)分别记录 eager、warmup、graph 记录和 replay 阶段，日志位于 `/tmp/v100-custom-ar/`，默认每阶段超时 180 秒。首次 JIT 编译较慢时可增加 `--stage-timeout`。

`--layers 7` 表示每个 graph 含七次归约，不是加载模型的七层。

输出中的 `TIMING ... max_us` 是 CUDA Event 总时间除以归约次数后，四个 rank 中的最大值。它包含 graph 间空隙，并使用固定输入，是热 L2 微基准口径，不能直接等同于 profiler 中单个 kernel 的 duration。

需要输入轮换测量时，现有 [benchmark](../../test/registered/kernels/benchmark/communication/bench_custom_all_reduce.py)新增了 `ring4` 与 `nccl-fp16` 两列，使用 marker 框架。

### 13.2 服务中启用

保留原模型、TP4、MTP 和 CUDA Graph 参数，增加：

```bash
export CUDA_VISIBLE_DEVICES=0,1,5,4
export SGLANG_ENABLE_RING4_ALL_REDUCE=1
```

不要同时传 `--disable-custom-all-reduce`。新路径不要求设置 `SGLANG_CUSTOM_AR_ALLOW_PCIE=1`。启动日志应出现 `Ring4 enabled`。

| 环境变量 | 默认值 | 含义 |
| --- | --- | --- |
| `SGLANG_ENABLE_RING4_ALL_REDUCE` | `0` | 启用四 rank 组的 Ring4 后端 |
| `SGLANG_RING4_ORDER` | `0,1,2,3` | group rank 的环顺序，不是物理 GPU 编号 |
| `SGLANG_RING4_MAX_BYTES` | `131072` | 输入上限；须为 16 字节正整数倍，最大 16 MiB |
| `SGLANG_RING4_NUM_BLOCKS` | `4` | 1–16 为固定 CTA 数；0 按消息大小在独立的 4/16 CTA 区域之间选择 |
| `SGLANG_RING4_USE_REGISTER_CACHE` | `1` | 小消息缓存输入和 FP32 部分和 |
| `SGLANG_RING4_OPT_SYNC` | `1` | 精简发布 fence，先 relaxed 轮询再 acquire |
| `SGLANG_RING4_USE_TAGGED_PACKETS` | `0` | 实验性包内序号协议，增加传输量以减少 CTA 同步 |

更多快速使用说明见 [ring4_all_reduce.md](ring4_all_reduce.md)。

## 14. 如何判断对原问题是否有效

原问题中，模型 profile 的 AllReduce 平均约为 39.3 μs，而 NVLink/CUDA Graph 下的 NCCL 微基准在 10 μs 以内。比较前应统一消息大小、配置和计时口径。

用户后续提供的模型 profile 中，2140 次 Ring4 累计 63.16 ms，平均约 29.51 μs；原 NCCL 累计 84.19 ms，平均约 39.34 μs，累计归约时间减少约 25%。GPU kernel time 总和从 462.2 ms 降到 425.5 ms，减少约 7.9%，但这个累计时间指标不能直接换算成单流 tok/s。寄存器缓存和同步优化的后续实机 profile 见第 15 节，tagged 实验结果见第 16 节。

CUDA 12.8 已验证 1/2/4/8/16 CTA、0/1/4 register tiles、两种同步模式在 SM70/80/90 上编译和反汇编通过（共 90 个变体），无 stack、spill、trap 或非法指令。GPU 测试已增加分支边界、不同 rank 延迟到达、不同 graph 切换，仍需在目标机器上执行。

如果模型中多出的时间主要来自 rank 到达偏差，换成 Ring4 后，这段等待仍会出现在 `ring4_wait()` 中。

因此，应同时比较单流 tok/s、TPOT、MTP 接受长度和归约本身的耗时。NCCL kernel 占比下降本身不能证明加速。

这个补丁也不能被视为先前 `Capturing batches` 挂起根因的已证实修复。它提供了一条只访问邻卡、可以独立验证的通信路径。

## 15. 后续实验：数据包内携带序号

用户再次提供的 profile 中，`ring4_all_reduce_kernel<4,4,true>` 的 2020 次调用累计 40.52 ms，平均约 20.06 μs；GPU kernel time 总和从 425.5 ms 降到 406.2 ms，减少约 4.5%。后续完整表补齐了 `ring4_all_reduce_kernel<4,1,true>` 的 120 次调用，累计 8.51 ms，平均约 70.92 μs。

| 分支 | 次数 | 累计时间 | 平均每次 |
| --- | --- | --- | --- |
| 四 tile | 2020 | 40.52 ms | 20.06 μs |
| 单 tile | 120 | 8.51 ms | 70.92 μs |
| 合计 | 2140 | 49.03 ms | 22.91 μs |

合计占当前累计 GPU kernel time 的 12.07%，相对上一版 63.16 ms 减少 22.4%，相对原始 NCCL 的 84.19 ms 减少 41.8%。单 tile 分支只占调用数的 5.6%，却占归约时间的 17.4%。默认四 CTA 下它最多处理 8 KiB；小消息反而更慢，提示调用位置与 rank 到达偏差需要进一步定位，不能由此认定链路带宽不足。Embedding 与 MTP 中有小消息归约候选，但汇总表不能确定这 120 次的具体调用位置。

即使把这 120 次全部降到每次 20 μs，该累计 kernel 指标也只减少约 6.1 ms（1.5%），不等同于端到端延迟下降同样比例。当前 HC up/down 合计 63.47 ms、MoE gate/down partial 合计 63.94 ms，也应作为后续整体性能优化的重点。

初次对照新协议时应保持四个 CTA。全局改成一个 CTA 会将寄存器上限从 32 KiB 降到 8 KiB，使当前四 tile 分支的所有消息退回 scratch；两个 CTA 的上限为 16 KiB。不能只为这 120 次小消息调整全局几何而忽略其余 2020 次。

新增开关 `SGLANG_RING4_USE_TAGGED_PACKETS=1` 选择另一种协议，默认关闭。两轮配对、邻卡访问和 FP32 部分和保持相同，但每个 64 位数据包采用：

```text
高 32 位：本次调用序号 tag
低 32 位：两个 FP16 输入元素，或一个 FP32 部分和
```

每次 `st.relaxed.sys.global.v2.u64` 写两个独立的包。接收方用同类型的 `ld.relaxed.sys.global.v2.u64` 读取，确认两个 tag 都匹配，再直接使用这次 load 返回的数据。这里依赖每个自然对齐的 64 位标量的 single-copy atomicity，而非整个 128 位向量原子性。因为数据和 tag 位于同一标量，不需要再用 acquire 去获取另一个地址的数据。[PTX 标量、向量与原子性说明](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#memory-operations-on-vector-data-types)。NCCL 的 [LL 协议](https://github.com/NVIDIA/nccl/blob/master/src/device/prims_ll.h)也采用数据与标志配对的思路；这里仍采用四卡环的两轮配对归约。

正常调用中，每个线程等待自己对应的数据包，两轮之间没有 CTA barrier；只保留末尾一次 CTA barrier，再更新 counter。空 CTA 的线程 0 在元数据区交换 dummy 包，继续参与两轮配对，保持不同大小 graph 切换时的进度约束。全零、NaN、Inf 的判断与序号无关。

代价是每卡 wire 数据从 `3S` 增为 `6S`：第一轮编码输入为 `2S`，第二轮编码 FP32 部分和为 `4S`。工作区没有 scratch，变为两组 `2C+4C` inbox：

```text
workspace_bytes = align_up(12C, 128) + (4 × 128 + 8) × N
```

默认约 1.5 MiB/卡（1,574,944 字节）。上限仍按原始 FP16 输入字节数计算。这项实验用额外传输量换取更少同步，是否更快需要按消息大小测试。

counter 改为 64 位。每当低 32 位 tag 回绕时，会执行一次额外清理：通过两轮邻居握手确认上一调用已完成，清空两组 inbox 和 dummy 包（含长期未使用的尾部），再通过两轮握手确认清理已完成。清理握手携带完整 64 位序号，使用与 dummy 包不同的地址。tag 0 专门表示空包；回绕调用在另一 epoch 中使用 `UINT32_MAX`，不破坏 epoch 交替。否则，先前大消息遗留的旧 tag 可能在很多次小消息后误匹配新调用。

清理与数据使用相同的逻辑向量到 CTA 的映射。不能简单按整片字节重新分块清理，否则某个慢 CTA 的清理可能覆盖另一个已完成清理 CTA 收到的新包。

在相同 CTA 数、cap、register-cache 设置下，先用开关 0 测基线，再重启所有 rank 用开关 1 测试。日志应显示 `tagged_packets=True`，profile 应出现 `ring4_all_reduce_tagged_kernel`。`SGLANG_RING4_OPT_SYNC` 只控制独立 flag 的旧协议。GPU 测试已编写，覆盖两种协议的 graph 切换、空 CTA、数值边界，以及两次模拟 tag 回绕；专门的 GPU 数值测试仍待执行。用户提供的性能测试结果见第 16 节。

本地完成了 SM70/80/90 上 15 个 tagged 变体与 6 个旧协议变体的编译、反汇编（共 63 个），均无 stack、spill 或非法指令；SM70 的 6 个旧分支指令序列与前版一致。完整 TVM-FFI 导出也已编译。独立向量的抽象并发模型在大/小/大和大/dummy/大两种调用序列中，各枚举 15,676 个状态未发现覆盖或死锁；负对照能检出单缓冲覆盖与跳过空 CTA 握手导致的覆盖。这些检查不能替代 GPU 执行验证。

## 16. Tagged 的实机结果：当前负载整体退化

用户在同样四 CTA 配置下测得：

| 分支 | 次数 | 独立 flag 协议 | Tagged 协议 | 单次均值变化 |
| --- | --- | --- | --- | --- |
| 四 tile | 2020 | 40.52 ms | 59.50 ms | 20.06 → 29.46 μs |
| 单 tile | 120 | 8.51 ms | 6.71 ms | 70.92 → 55.92 μs |
| 归约合计 | 2140 | 49.03 ms | 66.21 ms | 22.91 → 30.94 μs |

单 tile 分支改善 21.2%，但占主要调用数的四 tile 分支退化 46.8%。归约总时间增加 17.18 ms（35.0%），GPU kernel time 总和从 406.2 ms 增至 424.2 ms（4.4%），其他主要计算 kernel 的时间接近原值。因此当前负载应设 `SGLANG_RING4_USE_TAGGED_PACKETS=0`，保留寄存器缓存、优化同步及四 CTA，然后重启所有 rank。代码默认仍关闭 tagged，无需回退前一个提交。

这一大小相关的结果与包内标记增加传输量、轮询指令的代价超过同步收益相符，但仅凭聚合表不能断言带宽瓶颈或精确切换点。仍应结合按消息大小的微基准和各 rank 时间线判断。

若只让单 tile 走 tagged，把两次测试的分支时间直接组合，算术结果是 47.23 ms，比原基线少 1.8 ms，约为原累计 kernel time 的 0.44%。这只是跨两次运行的假设估算，不能当作混合协议的实测收益。两种协议的工作区布局和 counter 宽度不同，真实混合实现必须分开保存工作区与计数状态，不能在同一工作区上直接按大小切换布尔值。

## 17. 单流与四并发之间自动选择 CTA 数

四并发加 MTP、同样使用 FP16 MoE partial 时，固定 4 CTA 的 Ring4 累计 177.30 ms，固定 16 CTA 后降到 60.70 ms，减少 65.8%；GPU kernel time 总和从 828.7 ms 降到 716.8 ms，减少 13.5%。主要分支从 `<4,0,true>` 变为 `<16,4,true>`，重新进入寄存器缓存路径。

用户随后补充了同样使用 FP16 partial、固定 4 CTA 的单流结果，修正后的对照为：

| 单流配置 | Ring4 合计 | GPU kernel time 总和 | 扣除 Ring4 后 |
| --- | --- | --- | --- |
| 明确重测 `3bc1df7`，MTP 50%，130 tok/s | 36.61 ms / 2140 次 | 397.6 ms | 360.99 ms |
| 较早的 4 CTA、FP32 partial | 49.03 ms / 2140 次 | 406.2 ms | 357.17 ms |
| 新的 4 CTA、FP16 partial | 186.89 ms / 2138 次 | 530.3 ms | 343.41 ms |
| 新的 16 CTA、FP16 partial | 182.10 ms / 2139 次 | 526.9 ms | 344.80 ms |
| 新的 4 CTA、恢复 FP32 partial | 196.00 ms / 2140 次 | 552.5 ms | 356.50 ms |

新的 4/16 CTA 单流结果接近，因此撤回此前“固定 16 CTA 导致这次单流退化”的归因。随后恢复 FP32 partial，Ring4 仍未恢复：与较早 FP32 参考相比，归约增加 146.97 ms，其他 kernel 总和只相差 -0.67 ms，几乎完全一致。因此当前数据也不支持把 FP16 partial 开关视为这次归约退化的唯一原因。

新 FP32 的 gate/up partial 加归约合计 40.42 ms，FP16 为 28.50 ms，局部减少 11.92 ms。这个 kernel 级收益尚不能替代不启用 profiler 的端到端吞吐或四 rank 验证。归约内部包含等待其他 rank 的时间，其他卡的前序计算变慢、到达时间差、profiling 影响或协议/传输变化，都可能表现为 Ring4 时间增加；单个 rank 的汇总表不能区分它们。

下一步固定 4 CTA，先记录不启用 profiler 的实际 tok/s，再在 GPU 空闲时用已有脚本分别测 Ring4 与 NCCL，统一消息大小和 CUDA-event 计时口径。若独立 probe 快、模型中慢，再对照同一次运行的四 rank 时序和 kernel 模板；独立 probe 快也不能单独排除模型计算与通信的相互影响。

用户随后补充：实际输出 tok/s 没有感知到明显下降。这个观察还不是严格的吞吐对照，但说明目前尚未确认真实的单流服务回归，只确认了 profiling 中 Ring4 kernel 区间变长。profiling 期间的跨 rank 到达差或额外开销是候选原因，尚未由四 rank 时序证明。

因此先不继续根据这张汇总表调整 kernel。固定请求、上下文、MTP 和 graph 配置，在不启用 profiler 的条件下分别复测单流和四并发，记录输出 tok/s、TPOT 和 MTP 接受长度。若量化测试确认实际速度下降，再继续上面的独立 probe 与四 rank 时序排查。

下面的自动模式仍是基于寄存器容量的实验，动机来自四并发 profile 中大消息归约时间下降，不能视为已修复单流 profile 计时增长。其端到端收益及小消息选择 4 CTA 的效果，均需在其他条件一致、不启用 profiler 的运行中确认。

### 按已知快提交进一步隔离

用户明确重测 `3bc1df7926102ea12d201ac4be1e3a834dc3a399`：单流 MTP 50%，报告输出 130 tok/s；四 tile 为 33.11 ms / 2020 次，平均 16.39 μs；单 tile 为 3.50 ms / 120 次，平均 29.17 μs。合计 36.61 ms。后续 FP32 profile 的 196.00 ms 约为这个归约区间的 5.35 倍，但新版本相同条件下的实际 tok/s 仍待提供，不能把该倍数直接当作吞吐回归。

此提交之后只有两次本地提交：`9b828c644a` 加 tagged，`72ec0320c3` 加 FP16 MoE partial。源码检查后，又在 CUDA 12.8、SM70 下分别按单个 JIT 实例重编译了旧/新普通分支。`(blocks, tiles)=(4,1),(4,4),(16,1),(16,4)` 四组的 ELF `.text` 机器码字节（包括调度控制）以及 kernel 的 `.nv.info` 元数据均完全一致；寄存器分别为 31/56，均无 stack/spill。普通分支的工作区布局、默认开关和 JIT 编译参数也保持原逻辑。验证产物位于开发机 `/tmp/ring4-baseline-3bc-compare/`，这个结论仅覆盖本地工具链，不能证明用户机器加载的实际模块及运行状态一致。

用户报告中间提交 `9b828c644a` 关闭 tagged 后与 `3bc1df7` 的结果一致。接下来对照 `72ec0320c3` 和两次运行的条件。该提交即使关闭 FP16 partial，也会加载新版 CUDA 扩展，Python 仍分配 FP32 中间缓冲。本地用 CUDA 12.8 分别编译两版 SM70 device 代码，FP32 路径涉及的八个 kernel 指令段逐字节一致，覆盖 gate/up、down、归约和两种 router kernel。这个静态检查只覆盖 device 代码，扩展加载与 graph replay 仍需在实机验证。

实机对照用干净的 `72ec0320c3`，固定 4 CTA，关闭 tagged 与 FP16 partial。核对实际导入的 SGLang 路径和启动配置，预热后用相同请求先测不开 profiler 的 tok/s，再按相同方式采集 profile。基线列出了 260 次 `fast_topk`，后续汇总没有列出该行，可能与汇总截断、工作负载或分发差异有关。

固定 4 CTA 的寄存器容量是 `4 × 128 × 16 × 4 = 32768` 字节，固定 16 CTA 则是 131072 字节。新的 `SGLANG_RING4_NUM_BLOCKS=0` 模式按实际输入字节数选择：

| 输入消息 | CTA 数 | 原生 kernel 分支 |
| --- | --- | --- |
| ≤ 8 KiB | 4 | `<4,1,true>` |
| > 8 KiB 且 ≤ 32 KiB | 4 | `<4,4,true>` |
| > 32 KiB 且 ≤ 默认 128 KiB 上限 | 16 | `<16,4,true>` |

这里假设寄存器缓存和优化同步均开启、tagged 关闭。对 FP16 `[M,2560]`，每行 5120 字节，6 行仍用 4 CTA，7 行起用 16 CTA；16 行是 80 KiB，20 行是 100 KiB。M 来自实际张量，包含 MTP 验证行和 graph padding。1–16 的显式配置仍是固定 CTA，默认值仍为 4，只有设为 0 才启用自动选择。

不能仅在原来的共享 workspace 上更改 launch grid：数据由 `vi = blockIdx × 128 + threadIdx + tile × blocks × 128` 分配给 CTA，而 metadata 中各轮 flag 的步长也取决于 blocks。慢 rank 尚未消费旧数据时，另一种 geometry 的写入和 counter 会破坏这个对应关系。

自动模式因此为 4 CTA 与 16 CTA 各保留独立的 payload banks、flags 和 counters。两个区域放在同一个 cudaMalloc 分配内，起点按 128 字节对齐；每个 rank 仍只打开两个邻居的 IPC 映射。4 CTA 区域容量最多 32 KiB，16 CTA 区域覆盖配置的完整上限。默认上限下，普通协议每 rank 约占 1.26 MiB。每次调用给本地和两个 peer 指针加同一个区域偏移，并把对应区域的 capacity、blocks 传给已有 kernel。

每个区域内部的 geometry 始终固定，自己的 counter 只统计进入该区域的调用；不同 graph 或同一 graph 中交替出现大小消息，也不会重置 counter 或共享数据区。所有模板和区域在初始化时创建，capture/replay 路径无需重新编译或注册输入。该设计要求各 rank 的 collective 顺序和消息大小一致，调用仍须在 GPU 上有序，不能把它当成独立并发 collective 的支持。

测试配置：

```bash
export SGLANG_RING4_NUM_BLOCKS=0
export SGLANG_RING4_USE_REGISTER_CACHE=1
export SGLANG_RING4_OPT_SYNC=1
export SGLANG_RING4_USE_TAGGED_PACKETS=0
```

重启全部 rank。日志应显示 `blocks=0` 和 `regions=[(32768, 4), (131072, 16)]`。用相同请求分别复测单流和四并发，检查归约分支、总 tok/s、单请求延迟和 MTP 接受长度。CPU 边界/布局检查与新增 GPU graph 切换测试见英文使用文档；自动模式的 GPU 数值与性能仍需实机验证。
