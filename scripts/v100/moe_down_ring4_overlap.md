# P1.2 在 Qwen4 TP4 verify 中重叠 MoE Down 和 Ring4

## 现象与限制

用户提供的四卡 V100 profile 汇总显示，c1 至 c6 的周期从 17.76 ms 增至
32.28 ms，verify 从 14.24 ms 增至 27.31 ms。每个 verify 约 98 次 Ring4，
累计 1.60–3.54 ms，观测到的计算通信交集为零。c6 的 MoE Down 约为
7.70 − 5.04 = 2.66 ms。这里未重读原始 trace，无法确认跨卡到达偏斜、
各次归约所属层或通信中实际等待对端的比例。

Qwen4 的 GDN 和 QSA 层共用 `Qwen4ExpLayerExtensionMixin._run_ffn_stage`。
TP4 各卡只算出部分输出。Attention 的结果需完成求和和残差处理才能用于路由，
FFN 的结果需完成求和才能用于下一层。48 层各两次归约与 98 次的量级相符，
具体归属还需用 trace 确认。Ring4 在调用流上发射 kernel，使用两轮邻居交换。
复用同一 IPC 工作区的调用必须有序。仅更换 stream 不能消除同一行的数据依赖。

## 两块流水线

仅在适用的 TP4 FP16 NVFP4 target verify 路径尝试。按实际 token 行数切分，
包括图填充行。保留整批 Router、TopK、共享专家投影和 Gate/up，避免损失
P0 的跨行权重复用。Down 对每行独立，按连续行分 A、B 两块。

```text
主流    Gate/up → Down A ┬→ Down B → 合并共享专家 B ─┬→ Ring4 B → FFN 边界
通信流                  └→ 合并共享专家 A → Ring4 A ─┘
```

每块都沿用原来的 gated shared expert 加法顺序和 Ring4 归约顺序。
A 读取主流已完成的结果，主流在 B 归约之前等待 A，所有跨流临时量活到汇合。
两次 Ring4 不并发。最终由 FFN 边界按已归约输出处理残差。
只覆盖 FFN 侧的部分通信。若两块均分，c6 单靠 Down B 掩盖通信的时间上限
粗估为 2.66 / 2 = 1.33 ms，实际还受 A 的通信时间限制。拆分增加一次
Ring4 启动与同步，且可能降低 SM 利用率，净收益可能为负。

## 验收

1. 固定同一 TP4 权重、路由和输入，对照整批与分块的 FP16 输出位模式。
   检查奇偶行、无效路由、共享专家、P0 开关和重复图回放。
2. 四卡对齐同一层同一迭代，检查 A 归约与 B Down 是否真正重叠，
   核对每个 rank 的归约序列、尾部等待和前驱完成时间。分别统计
   `down_fused_kernel` 与 `ring4_all_reduce_kernel` 的区间交集和 FFN 总时长。
3. 关闭 profiler，固定接受策略、请求、预热和缓存，交替跑 c1/c2/c4/c6。
   对照 cycle、实际接受长度、TPOT、总吞吐及尾延迟。若输出有差异、
   周期没有超出基线波动的改善或发生卡间等待回归，关闭开关并重新捕获图。

## 启用与复测

在所有 TP 进程启动前统一设置，重启后重新捕获 CUDA Graph。

```bash
export SGLANG_ENABLE_RING4_ALL_REDUCE=1
export SGLANG_V100_MOE_DOWN_RING4_OVERLAP=1
```

开关默认关闭。仅 Qwen4 target verify、SM70、TP4 无 EP/DP、标准 Marlin
NVFP4 专家、FP16 对齐输入、单次 TP 求和语义和有效 Ring4 通信器可命中。
实际行数 M 至少为 16，且不超过现有 decode 行数上限（最多 64）。
16 是实验起点，每半块至少 8 行、80 个 Down CTA，尚未在 V100 调优。
仍要求整批满足 Ring4 字节限制，默认 128 KiB 时最多 25 行。
例如 32 行需在基线和实验组都设置 `SGLANG_RING4_MAX_BYTES=163840` 或更大。
P0 的 `SGLANG_V100_NVFP4_MOE_PAIRED_GATE` 独立控制，A/B 时保持相同。
不满足条件时沿用原 FFN。使用 `SGLANG_V100_MOE_DOWN_RING4_OVERLAP=0` 回退。

`qwen4_ring4.py` 在路由完成后把共享专家投影放到通信流，和主流整批 Gate/up
及 Down A 并行。两者完成后按上图执行。两块直接写入输出视图，省去拼接。
每个命中的 FFN 将一次整批归约拆为两次。若 48 层全部命中且原先均走 Ring4，
每个 verify 的 Ring4 调用数预计比基线增加 48。该计数只能辅助检查分发。

单卡检查用本地复制替代归约，不测通信时间。四卡检查需选择有环形 NVLink
的设备，按进程 rank 顺序设置可见卡或调整 `SGLANG_RING4_ORDER`。

```bash
PYTHONPATH=python python3 scripts/v100/check_moe_down_ring4.py --local-copy --rows 16 17 24 25 32 64
PYTHONPATH=python torchrun --standalone --nproc-per-node=4 scripts/v100/check_moe_down_ring4.py --rows 16 17 24 --iterations 100
```

四卡脚本轮换对比整批、双流、双流加方案 C 三种 CUDA Graph，检查改变路由与门控权重后的
逐位一致性，并对每轮四卡最大耗时取中位数。测量包含 Gate/up、Down、共享专家
门控加法和归约。共享投影用预生成张量代替，流水线另含侧流复制以检查跨流依赖。
微基准使用热缓存，不能代替模型端到端测试。

## 方案 C 共享专家乘加融合

在 P1.2 的两个开关基础上设置 `SGLANG_V100_MOE_DOWN_FUSE_SHARED=1`，然后
重新捕获图。默认值为 0。仅在有连续 FP16 共享专家输出的双流分块路径启用。
关闭这个开关仍可保留 P1.2。P0 配对与此开关独立。

通信流在共享专家投影之后，沿用 Triton 的归约布局，一次计算整批每行的 FP32
sigmoid 标量。主流在 Down A 之前等到投影和标量都就绪。两个 Down kernel
各自按输出列读取共享专家值，先把路由结果舍入为 FP16，再用 FP32 FMA 计算
门控乘加并写回 FP16，保留原有舍入点。Ring4 的两次调用顺序不变。

相对 P1.2，每层从两次分块门控加法变为一次整批标量计算，净少一次 kernel
启动。省掉一次路由输出的写回和重读，逻辑流量为 M × 2560 × 4 字节，
另有 FP32 标量读写。主流等待共享专家的时点提前，需对照实际 FFN 总耗时。
基准的 `speedup_vs_split` 是未融合分块耗时除以融合分块耗时，大于 1 表示加速。
