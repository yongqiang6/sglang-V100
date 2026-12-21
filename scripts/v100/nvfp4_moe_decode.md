# V100 NVFP4 MoE：四并发与 MTP 的调优

`sm70_nvfp4_moe::gate_up_partial_kernel` 是针对 Qwen3.8 Flash Next TP4 的小批量专家计算：512 个专家、top-10、hidden=2560、每卡 intermediate=160。它按每个 `(token, expert)` 路由独立读取 FP4 权重，解码后执行 half2 FMA。现有路径支持 1–64 行，但最初解决的是 1–4 行时 Marlin 张量核 tile 的空算问题。

这里的批量是本次 MoE 输入的 token 行数，不是请求数。四并发加 MTP 时，例如每请求同时验证 4 个 token，就是 16 行；具体还取决于验证长度与 CUDA Graph padding。历史 KV 上下文长度不会直接进入这个 kernel 的矩阵尺寸。

## 为什么并发增大后成本上升

Gate/up 固定拆成 40 份 split-K，每份处理 64 个 K 元素。每个 token 有 10 条路由，因此每次调用启动 `250 × M` 个 CTA，M=16 时是 4000 个。它没有按相同专家合并多 token 来复用解码后的权重。

原始 gate/up partial 缓冲是 `[40, M×10, 320]` FP32：

| token 行数 | 原 FP32 缓冲 | 紧凑 FP16 缓冲 |
| --- | --- | --- |
| 4 | 1.95 MiB | 0.98 MiB |
| 16 | 7.81 MiB | 3.91 MiB |
| 20 | 9.77 MiB | 4.88 MiB |
| 32 | 15.63 MiB | 7.81 MiB |
| 64 | 31.25 MiB | 15.63 MiB |

除写入外，后续 `gate_up_reduce_silu_kernel` 还要读出全部 partial。这个中间流量随 M 线性增长。

## 实验一：原值紧凑存储

新增开关，默认关闭：

```bash
export SGLANG_V100_NVFP4_MOE_HALF_PARTIALS=1
```

每份 partial 本来就在 half2 accumulator 中。旧路径先把它转成 FP32 存储；新路径将四个 half2 的原始位直接用一次 16 字节向量 store 写入，归约时再精确转回 FP32。40 份结果的相加顺序、global scale、SiLU 和 down 路径保持原有计算方式。

这减少了一半 gate/up partial 的存储和读写，没有增加一次 FP16 量化。FP16→FP32 转换从 producer 移到 reducer，所以应看 `gate_up_partial` 与 `gate_up_reduce_silu` 的合计及完整 MoE 时间，不能只看第一个 kernel 是否下降。实际性能仍需 V100 测量。

FP16 缓冲必须连续且起始地址按 16 字节对齐；Python wrapper 的 `torch.empty` 满足要求，原生接口也会检查这个条件。

SM70 静态编译检查中，直接向量写出的版本最初被编译器分配了 152 个寄存器/线程。紧凑分支现设置 occupancy 目标，常用 aligned-scales gate/up 分支使用 61 个寄存器，原 FP32 分支为 64，均无 spill。归约分支由 105 变为 108 个寄存器，仍无 spill。这些是代码生成检查，不能替代实际延迟测量。

## 实验二：大批量回到 Marlin

源码已有控制原生 decode 路径输入行数上限的开关：

```bash
export SGLANG_V100_NVFP4_MOE_DECODE_MAX_TOKENS=7
```

超过 7 行的调用会回到现有 Marlin 路径，较小的 draft/decode 调用继续使用原生 kernel。这个上限也影响原生 top-10 router 的选择，因此这个实验要比较整个服务的吞吐和延迟。不能单凭 gate/up 的占比断定哪条路径更快。

保持 Ring4 的最佳已测配置（`SGLANG_RING4_USE_TAGGED_PACKETS=0`），依次比较三组：

| 方案 | DECODE_MAX_TOKENS | HALF_PARTIALS |
| --- | --- | --- |
| 现有基线 | 64 | 0 |
| 紧凑 partial | 64 | 1 |
| 较大批量用 Marlin | 7 | 0 |

每次只改相应变量并重启全部 rank，使用相同请求、并发、MTP 和上下文配置。更新源码后，Torch 扩展会在新进程中按源码变化重新编译。

## 验证与微基准

GPU 数值测试使用同一份 Marlin 布局数据比较 FP32 和 FP16 partial，检查 partial 值、激活、down partial、最终输出，以及 CUDA Graph 切换、非对齐 scales 和无效路由：

```bash
CUDA_VISIBLE_DEVICES=0 \
python test/registered/kernels/ops/moe/test_sm70_nvfp4_moe_decode.py
```

微基准比较单卡 TP4 专家分片的完整四个 kernel。每次单次 MoE graph replay 前刷新至少五倍 L2，刷新放在计时区间外，避免只访问少量专家时误测热缓存；scratch 分配也不计入：

```bash
CUDA_VISIBLE_DEVICES=0 \
python test/registered/kernels/benchmark/moe/bench_sm70_nvfp4_moe_decode.py
```

测试数据是合成的，路由分布与模型实际权重不同。微基准用于判断缓冲存储的开销，服务侧仍需检查实际 token 行数、完整 MoE 时间、单请求延迟、总 tok/s 和 MTP 接受长度。

本地验证：完整 C++/CUDA 源在 CUDA 12.8、SM70 下编译通过；反汇编确认紧凑分支用一次 128 位 store，原 FP32 分支为八次标量 store。两个 FP32 gate/up 变体及 FP32 归约的指令序列与修改前一致。常用紧凑分支为 61 个寄存器、零 spill。另检查了 Python 分配到原生调用边界的 14 组形状/开关组合，以及全部 63,488 个有限 FP16 位型经 FP32 再返回 FP16 均不丢失。这里没有 GPU，数值测试和实机性能测量尚未执行。

## 单流 profile 计时变化：不能只看 gate/up kernel

用户补充的单流 FP16 partial profile 中，固定 4 CTA 的 Ring4 合计 186.89 ms，GPU kernel time 总和 530.3 ms；固定 16 CTA 则为 182.10 ms 和 526.9 ms。两个 CTA 设置接近，不能把这次单流回归归因于固定 16 CTA。

随后用户在固定 4 CTA 下关闭 FP16 partial，kernel 模板已回到 `<true, float>`，得到 Ring4 合计 196.00 ms、GPU kernel time 总和 552.5 ms；归约仍未恢复。扣除 Ring4 后为 356.50 ms，与较早 FP32 partial、4 CTA 的 357.17 ms 接近，差异几乎都集中在归约区间。当前结果不支持把 FP16 partial 开关视为归约退化的唯一原因。

新 FP32 的 gate/up partial 与归约合计 40.42 ms，新 FP16 合计 28.50 ms，局部减少 11.92 ms，约 29.5%。但尚缺其他三个 rank 的同次 profile，以及不启用 profiler 的吞吐对照，不能用局部收益证明完整分布式执行受益。

下一步可先保持这一诊断基准，避免同时改变其他变量：

```bash
export SGLANG_RING4_NUM_BLOCKS=4
export SGLANG_V100_NVFP4_MOE_HALF_PARTIALS=0
```

用户随后确认，实际输出 tok/s 没有感知到明显下降。目前只能确认 profile 中归约区间变长，尚未确认真实的单流吞吐回归；也尚未证明是 profiler 额外开销导致。先保留稳定配置，使用同一请求、上下文、MTP 和 graph 配置，重复测量不启用 profiler 的输出 tok/s、TPOT 和 MTP 接受长度。若量化结果确认实际变慢，再运行 Ring4/NCCL probe 和四 rank 时序排查。不要仅凭 kernel 累计时间继续切换 MoE token 上限或 CTA 自动模式。

## TP4 Gate/up 同专家配对实验

在进程启动和 CUDA Graph 捕获前设置 `SGLANG_V100_NVFP4_MOE_PAIRED_GATE=1`。
默认关闭。TP4 对齐的 fused 路径在 5–64 行时用一个 CTA 对所有路由做计数排序，
同专家每两条路由共享权重读取和反量化，奇数尾项单独计算。每条路由按原位置写回，
down 仍按原顺序求和。1–4 行、非对齐输入和 HALF_PARTIALS 路径保持原实现。
规划缓冲占用 `4 * (5 * M * 10 + 1)` 字节。关闭开关并重新捕获即可回退。

从仓库根目录运行以下命令。第一条可在 SM70+ 验证图回放，第二条仅在 V100 上计时。

```bash
PYTHONPATH=python python3 scripts/v100/bench_paired_gate.py --iterations 0
PYTHONPATH=python python3 scripts/v100/bench_paired_gate.py --rows 4 8 16 24 32 48 64 --iterations 100
```

每轮交替 A/B 顺序，计时前清刷 L2。输出为完整 MoE 图回放中位耗时（微秒），
包含规划和 down。speedup 大于 1 表示配对方案更快。4 行为相同路径的噪声对照。
unique 按专家编号循环分配，超过 512 条路由后会重复。random 使用随机 top-10，
shared 让所有行共享同一组专家并插入无效路由。pairs 是成功配对的组数。
这些是合成分布。实际启用前需按真实 verify 行数和专家重复率复测，并核对接受长度与 cycle。
