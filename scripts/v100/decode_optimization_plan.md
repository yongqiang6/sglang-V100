# V100 TP4 单流与四并发调优计划

目标是在 Qwen3.8 Flash Next 开启 MTP 时，提高单流输出速度和四并发总吞吐，同时观察四并发的单请求延迟。TP4 使用物理 GPU 环 `0→1→5→4→0`。

| 工作负载 | 已有数据 | 优先看哪里 |
| --- | --- | --- |
| 单流 | `3bc1df7` 在 MTP 接受率约 50% 时报告 130 tok/s。GPU kernel 合计 397.6 ms，其中 HC up/down 合计 63.36 ms | MTP 每轮开销、4 行 HC 投影 |
| 四并发 | 报告约 280–300 tok/s。一份 60 次 graph launch 的 profile 中，GPU kernel 合计 716.8 ms，原生 MoE 四个 kernel 合计 187.99 ms，Ring4 合计 60.70 ms | 较大 verify 批次的 MoE 分发、HC GEMM 后处理 |

吞吐和 profile 是各自记录的指标。比较性能时，固定提交、请求、上下文、CUDA Graph 配置和并发数，每轮只切换一个选项。预热后记录不开 profiler 的输出 tok/s、TPOT 和 MTP 平均接受长度。四并发同时记录总 tok/s 和单请求 P95 TPOT。另采一轮相同口径的 profile 用于定位。

## 先用现有开关做对照

1. 单流和四并发分别比较 MTP 深度。如果当前是 topk=1、3 steps、每请求 4 行 verify，可以对照 `--speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3`。两组记录每轮接受长度和耗时。
2. 单流比较 `SGLANG_SM70_HC_MIX_GEMM_MIN_ROWS=8` 与 `4`。4 行 verify 将从专用 row kernel 切到两个 GEMM。计入 inject gate 和后处理，比较完整 HC 时间。
3. 四并发如果实际 verify 为 16 行，比较 `SGLANG_V100_NVFP4_MOE_DECODE_MAX_TOKENS=64` 与 `7`。后者将这批 verify 交给 Marlin，4 行 draft 仍可走原生 MoE。该开关同时影响原生 top-10 router 的选择。

## 本轮实现

给 V100 的 FP16 HC GEMM 路径加一个可选后处理算子。输入是 up GEMM 输出和归一化后的 HC 输入，形状均为 `[M, 4 × 2560]`。同一个 CUDA kernel 依次做 sigmoid、逐元素乘法和四路均值，输出 `[M, 2560]`。保持 sigmoid 输出和乘积的 FP16 舍入点，用 FP32 累加四路乘积，再把均值舍入为 FP16。

通过 `SGLANG_SM70_HC_MIX_FUSED_EPILOGUE=1` 对照已有 GEMM 后处理，默认关闭。四并发先用默认 HC 分发阈值 `8` 测。单流若想测试 4 行 verify 的 GEMM 后处理，将 `SGLANG_SM70_HC_MIX_GEMM_MIN_ROWS` 固定为 `4`，只对照融合开关。profile 中可按 `hc_mix_epilogue_kernel` 确认选中了融合路径。

在仓库根目录运行以下命令，分别执行数值测试和后处理微基准。

```bash
python test/registered/kernels/ops/elementwise/test_hc_mix_epilogue.py
python test/registered/kernels/benchmark/elementwise/bench_hc_mix_epilogue.py
```

数值测试覆盖两次 FP16 舍入、4/16 行以及 CUDA Graph replay。微基准轮换输入，用于比较后处理开销。实际吞吐用完整 decode 的数据判断。

MoE 的下一个候选是 down partial 存储。16 行时 FP32 中间缓冲占 7.81 MiB/层/卡。可以保存乘路由权重前的 half2 值，并在 FP32 归约中保留原来的乘法舍入和求和顺序。等 Marlin 对照有结果后再决定是否实现。
