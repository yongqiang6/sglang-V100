# 四卡 V100 上的 SGLang CPU / GPU 联合诊断

## 直接交给内部模型的任务

> 请按本文分析我提供的 profile 目录、启动配置和基准日志。默认只做本地离线分析。先列出输入和缺失项，再实际解析数据，生成 report.md、每步统计 steps.csv 和可复跑的命令或脚本。回答哪个环节推迟了下一步或下一批 token，哪张卡最先出现延迟，优先验证什么。每条结论给出文件、rank、step、时间区间和事件名，区分实测、推断和未知。按目标指标的潜在收益、证据强度和成本排序，最多给三项实验，证据不足时优先列补采项。不要沿用历史报告的数字或假定所有开关已生效。只在另获授权后启动服务、修改代码或跑在线实验。

若未指定目标，分别报告首 token 延迟（TTFT）、稳态输出延迟和总输出吞吐的影响。没有客户端数据时只给服务端可观测部分。以下命令从仓库根目录执行。

## 1. 判断手里的数据能回答什么

- 建立清单，每个 run 列出 trace 格式、主机、进程、global rank、TP/EP/DP 分组、逻辑 device、物理 GPU 编号、时间单位和覆盖范围。用启动日志、CUDA_VISIBLE_DEVICES 和采集时的 `nvidia-smi topo -m` 核对连接。不同进程的 device 0 可能对应不同卡。四张卡不一定在同一个通信组。
- 记录采集版本、模型、量化和实际计算 dtype、KV dtype、后端、graph、并发、活跃 batch、上下文、输入输出长度、缓存命中、采样和投机参数。只摘录相关环境变量，脱敏请求和凭据。
- 检查 CPU 线程、CUDA Runtime/Driver、GPU kernel、memcpy/memset、stream、关联 ID、阶段标记及丢事件警告。只有汇总表时只能排热点。缺 rank 时仍做单卡分析，无法确认全组拖尾。只有 worker trace 时无法归因前端排队或分词。
- Torch Chrome JSON 走下方命令。Nsight Systems 的 .nsys-rep 用本机 `nsys stats --help-reports` 选择可用的 CUDA API、kernel、内存和 OS runtime 报表，再用时间线或 SQLite 导出核对事件依赖。先确认各表单位。独立的 CPU 采样和 GPU 文件若无共同时间锚点，只能分别分析。
- 跨文件先检查时钟来源、起点偏移和漂移，用多个共享标记校验。不能把每个 rank 的首个 kernel 或 collective 开始点强行对齐，这会抹掉真实偏斜。时钟误差接近目标差值时只比较本地时长和事件顺序。

## 2. 切出可比窗口

1. 分开 prefill、decode、混合 batch。去掉初始化、JIT、graph capture、首尾残步、导出和无请求区间。保留稳态里的慢步，另标记请求进出、抢占、KV 回收和 graph miss。按 batch、上下文、实际 rows 和 graph 路径分桶。
2. 用 scheduler 标记、NVTX、ProfilerStep、graph replay 序列和日志匹配逻辑 step。CPU 提交可能领先 GPU 多步。用相邻两次同阶段 GPU 起始事件切出稳态周期，最后一步缺右边界就舍弃。另保留 CPU 提交区间和输出就绪点。重叠流水下周期只表示产出节奏，跨界工作按关联 ID 追溯。
3. 同步组按同一逻辑迭代匹配，时间已校准时以共同起点到最后一个必需 rank 完成为组延迟。独立 DP 副本分别统计。禁止把四卡时长相加当延迟。
4. 每桶列样本数、中位数、慢步及波动。少量步只列范围和原始慢步，尾延迟需重复长样本。prefill 报实际未缓存输入 tokens/s。decode 报 ms/step、实际输出 tokens/step。投机解码分 draft、verify、接受处理和输出，分母只计最终提交的输出 token，全组去重。批次周期除以全批输出数表示单位产出成本，单请求 TPOT 用客户端首末 token 间隔除以后续 token 数，另报流式输出间隔分布。

## 3. 先找热点，再算真实时间覆盖

对每个 rank 的独立文件分别跑。第一条用于热点、可重叠操作和融合候选，第二条用于指定窗口内跨 stream 去重。示例数字替换成文件中原始 ts 的微秒坐标和 args.device 值。

```bash
TRACE=/path/to/rank0.trace.json.gz
python3 .agents/skills/llm-torch-profiler-analysis/scripts/analyze_llm_torch_profile.py \
  --framework sglang --input "$TRACE" > rank0-triage.txt
python3 scripts/v100/profile_window.py "$TRACE" 0 120000 128000 > rank0-window.json
```

第一条的整文件占比只用于筛选，混合文件需按窗口重新统计。第二条用 Python 标准库整文件读入，适合单进程单 rank 文件。先核实类别为 kernel、gpu_memcpy、gpu_memset 且 ph=X。合并文件先按进程和设备拆分，其他类别需映射，大文件可用流式解析逐事件传给 summarize。缺失类别会高估空隙。批量处理时每个文件只加载一次，再逐窗口调用函数。

- 对每卡每步，将所有 GPU 区间裁到窗口 W，归并重叠区间得到 U。未覆盖时间为 |W| − |U|。输出的最大空隙含边界，回看相邻步确认。kernel_sum_us 可超过窗口长度。活动覆盖率不能代表 SM 利用率。
- 标出计算 C、通信 K、拷贝 M，各自取区间并集。报告 |C∩K| 和 |K−(C∪M)|。后者表示时间线上单独出现的通信，仍需验证下游依赖。自定义融合通信单列，避免双计。CPU 嵌套算子用每线程 self time，线程间等待与运行分开。
- 例（虚构）某步 8 ms，计算 6 ms，通信 3 ms，重叠 2 ms，无拷贝。覆盖 7 ms，空隙 1 ms，单独通信 1 ms。先查这两个 1 ms 是否挡住后续工作。直接把 3 ms 当作通信可节省时间会夸大机会。

## 4. 从输出向前追依赖

每桶选一个典型步和几个慢步。由输出就绪或下一步首个必需 kernel 向前追，检查同 stream 顺序、event wait、跨卡依赖和 CPU 提交。用进程、correlation ID、flow 或 External id 关联 API、算子与 GPU 工作。graph replay 可能一次发出整串 kernel，必要时另采带栈的映射样本，正式时长仍用原路径。没有关联证据时标注候选。

| 观察 | 如何排除误判 | 优先验证的单变量实验 |
|---|---|---|
| GPU 出现长空隙 | 看下一项工作的 launch 是否也晚。若早已提交，查 stream wait、前序拷贝、其他进程和缺失事件。若晚提交，追 scheduler、采样、Python、锁和线程调度。仅 CPU span 长不能证明占满 CPU | 固定 batch 对照调度开销，或提高现有 graph 桶命中率，验证提交间隔和 GPU 空隙同步缩短 |
| CPU 长时间卡在 synchronize、item 或 D2H | 如果 GPU 仍在执行必需计算，CPU 正等待结果。找同步返回后才发出的独立工作，核对是否确实可提前 | 延后一次非必要读回，或复用 pinned buffer 做异步拷贝，验证消费前依赖和结果 |
| 某卡 collective 最长 | 按组、序号、类型、字节数配对，比较四卡前驱完成、通信开始与结束。早到卡可能在等晚到卡，kernel 开始只是到达代理 | 先消除晚到卡前驱偏差。到达接近且通信仍长时，再对同尺寸、同拓扑测 NCCL / CustomAR / Ring4 |
| MoE 后反复同一 rank 晚到 | 对照每卡路由 token、活跃专家、padding、dispatch/combine 和专家计算。也检查 CPU 晚发、频率和其他进程 | 固定输入对照专家分布或调整分组 GEMM 配置，观察最慢 rank 和全组周期 |
| 小 kernel 密集或 GEMM 突然变慢 | 逐 shape 查 M/N/K、dtype、graph padding、实际调用和 fallback。区分 launch 空隙与连续 GPU 执行 | 分别试相邻算子融合、现有 SM70 小矩阵路径或调整一个 batch 桶 |
| 长上下文退化 | 固定 batch 扫上下文长度，分离 attention、KV 读取、索引、prefill 插入和缓存淘汰 | 对照一个 attention 后端或一个分块参数，同时检查 TTFT 与 decode 尾延迟 |

四卡例（虚构）同一 collective 四卡开始于 100、101、102、160 µs，结束均约 190 µs。先查最后一张卡在 100–160 µs 的前驱。若该卡 MoE 多花约 60 µs 且反复出现，再查路由。仅凭最早一张卡通信耗时 90 µs 无法断言链路慢。

### 在本分支定位实现

```bash
rg -n 'run_batch|process_batch_result|get_next_batch' python/sglang/srt/managers
rg -n 'ring4|custom_all_reduce' python/sglang/srt/distributed
rg -n -i 'sm70|w8a16|nvfp4' python/sglang/srt/layers | head -80
```

以采集 commit 的分发条件、运行日志和实际 kernel 交叉确认，报告文件、行号、函数和命中条件。Ring4 先读 [四卡通信说明](ring4_all_reduce.md)，核对物理连接、消息大小、dtype 及正确性。MoE 可查 [NVFP4 路径](nvfp4_moe_decode.md)。量化文件名不能证明执行精度。仅有时间线时，带宽瓶颈、计算瓶颈和低占用均为假设。取代表 shape 单独复测，用支持该卡的计数器核对 DRAM 吞吐、计算管线和占用，与同机同精度可达值对比。估算字节量需注明缓存、权重重用和反量化假设。

## 5. 输出报告并设计验证

交付以下内容，缺失值填 NA 并说明原因。

1. **结论**。一句话写清目标、最主要的可验证限制、证据和置信度。另列能推翻判断的观察。
2. **steps.csv**。每行一个 run、阶段、桶、step、rank，包含源文件、起止时间、batch、上下文、输出数、GPU 覆盖、空隙、通信、计算通信重叠、拷贝、最长空隙位置和前后事件。统一用 µs，组级输出数单独去重。
3. **热点与慢步差分**。按 rank 和阶段列 kernel 家族、调用数、累计时间、单次中位数、shape、源码位置。对比慢步和典型步，列实际增加的关键路径时间。附三张工具表或说明不可用原因。
4. **实验清单**。每项列证据 → 假设 → 唯一改动 → 预期变化 → 证伪条件 → 正确性风险和回退方式。若周期 T 中有独占关键路径 t，局部提速 s 倍，理想节省为 t×(1−1/s)，理想加速比为 T/[T−t×(1−1/s)]。标明假设，重叠候选不可相加，无法界定 t 时不报收益数字。
5. **验收**。用同一模型、请求回放、负载、缓存状态和预热条件，关闭 profiler 交替重复 A/B，报告各轮吞吐、TTFT、TPOT、尾延迟、显存、错误和输出质量。投机模式同时记录接受长度和真实产出。收益超过基线波动且满足原有质量及延迟约束后，再短采一次确认目标事件确实缩短。未执行的实验标记为待验证。

补采只针对缺口。CPU 原因不清时加短时栈和线程调度数据，跨卡关系不清时同步采全组并记录共同标记，缺吞吐时补无 profiler 的客户端结果。不要用带栈采样的绝对时延替代基准。
