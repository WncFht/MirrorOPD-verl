# 离线 checkpoint 评测性能

当前基线先读 [2026-12-07:8×H800 FP8 KV 与 38.7× CPU 判分](#2026-12-07h800-离线评测与-387-cpu-判分优化)，包括 BF16 正式结果的边界。下面 2026-11-28 三域实验是历史诊断，其默认预算不替代 12 月五域建议；旧计时仍按原负载解释。

本专题分析导出 checkpoint 的生成与判分效率。优化保留 MATH500×4、AMC23×16、AIME24×16，每个 checkpoint 共 3120 条回答；math 回答上限 24576、temperature=1、top_p=0.95、seed=42 及原重复检测和判分协议保持不变。性能验证使用独立输出目录，正式 accuracy 队列保持暂停。

## 八卡评测池与写盘回放（2026-12-15）

全套 Math5 与 OOD3 共 10,283 条回答。评测池为每个检查点保留一个追加写入流。每条结果刷新后再确认，不重复打开共享文件。重试以检查点和样本槽位为单位。中断恢复时校验模型和采样身份，若末行残缺则先备份再修复。写入完成后关闭文件并校验覆盖率，再发布正式产物。跨检查点执行时，CPU 提前准备下一模型的输入，已完成的回答交给独立进程评分。空闲卡无需等待其他卡结束长回答。

对同一批 RKL 3e-6 u160 的 65,443,279 个生成 token，用八个 CPU 进程重放原始回答。下表中的时间只涵盖进程间传输、写盘和最终发布，未计入生成、模型导入与判分。

| 实现                       | 通信与写盘 s | 发布 s | 逐条回答与指标核对 |
| -------------------------- | -----------: | -----: | ------------------ |
| 原实现                     |       328.35 |   8.06 | 一致               |
| 持续打开文件               |        22.47 |   5.79 | 一致               |
| 增加进度记录和完整性检查后 |        25.75 |   5.93 | 一致               |

最终版本的通信与写盘耗时约为原来的 7.8%。线上 GPU 解码和写盘会重叠，端到端收益要用相同模型与解码配置的实测墙钟衡量。复算见[评测池回放](../../../../benchmarks/evaluation/README.md)。

### 全套评测的八卡实测

FKL 1e-5 u80 在 8×H800 上生成 10,283 条回答，共 81,288,102 个 token。第一批请求发出至生成结果发布用时 3,474.6 秒，包含最后一张卡上的长回答。各卡解码流累计耗时除以八为 2,841.3 秒。解码流中的结果处理、通信和写盘占各进程累计时间约 0.31%。排队和模型加载在上述生成区间之外。

FKL 1e-4 u80 在上一模型发布前约 975 秒就已开始生成。这个时间是两个模型的生成重叠区间。上一个模型仍占用部分 GPU，因而不能将 975 秒全数计为节约时间。旧版池已经支持跨模型切换，本轮把多个检查点合并进同一个池，额外将输入准备移至后台。实测没有同机同检查点的新旧 GPU 对跑。CPU 回放数据见[原版](data/pool-20261215/replay-rkl3e6-original.json)与[最终版](data/pool-20261215/replay-rkl3e6-final.json)。

## 执行路径与低利用率来源

离线生成现在使用主线 [OfflineCheckpointEngine](../../../../../../verl/trainer/evaluation/offline.py)，[公共执行器](../../../../../../verl/trainer/evaluation/standalone.py)负责生成、判分和 JSONL 恢复；[配置执行入口](../../../../launchers/offline_evaluation.py)绑定题目清单和 checkpoint 内容身份。训练内的 [NativeGenerator](../../../../../../verl/trainer/evaluation/generation.py) 管理 Ray rollout server 和 Parquet 发布；这里已有导出 HF 模型与冻结的 prompt token IDs，无需额外启动训练服务。两个入口复用原生 vLLM worker 的词表支持；采样参数来自同一个 `GenerationProtocol`。

旧 checkpoint accuracy worker 使用 BF16、eager、prefix cache、max_model_len=32768、128 序列、8192 batched tokens、显存比例 0.88，每卡另有六个 grader。2026-11-28 在同一主机观察到 GPU 利用率约 0%–47%，生成与判分仍推进；reuse8-160 最初 100 条完成回答平均 703 tokens，后来 100 条平均 6149 tokens。这说明完成条数的吞吐受长尾影响，但不能单独解释 GPU 空闲。

旧 worker 每个 `engine.step()` 后原子写共享盘 `progress.json`。40 次小 JSON 写入的中位耗时为共享盘 36.68 ms、本地盘 0.048 ms，p95 为 50.13／0.112 ms；[原始记录](data/progress-io-audit.json)来自仓库 `runs/evaluation-progress-io-audit-20261128.json`。该测试没有 fsync，也未模拟完整 decode，因此只证明同步写入存在延迟，不能量化其训练耗时占比。当前进度至多每五秒写一次，响应和分数继续逐条 flush。旧 `host_processing_seconds` 不含 progress 写入；当前 `consumer_seconds` 计量完成回答的宿主消费，两者不作为同一指标跨版本比较。`engine_step_seconds` 包含整个同步调用，不能当作 GPU busy time。

历史低利用率包含三个原因：

- 强制 eager 使模型逐算子经过 Python／CPU 调度；CUDA Graph 可以减少这一段开销。
- CPU 判分队列达到 192 个 future 时，旧路径等待判分，GPU 生成也随之停顿。当前独立生成阶段只写回答；旧 `all` 路径也使用回答文件作为持久 backlog，生成时不等待满载 grader。
- 长数学回答的尾部只剩少数请求。跨数据集滚动 admission 能延后进入尾部，但最后一条长回答仍须完整生成；不能靠降低回答上限改善同一协议的耗时。

[Checkpoint 队列](../../../../launchers/checkpoint_accuracy.py) 在生成进程退出后补充下一模型，同时把完整回答交给无 CUDA 可见性的 CPU 判分进程。默认最多两个 checkpoint 同时判分，各六个 grader。最终 CPU 阶段仍在同一八卡 reservation 内，因此最后一批生成完成到判分结束的资源等待尚未消除。CPU 与 GPU 阶段分别记录，避免把判分等待误认作 decode 性能。

## GPU 对照条件

主机为 bsud-quicksilver-glrm-7，GPU 为 H800，vLLM 0.28.0、Torch 2.13.0+cu130、Transformers 5.12.1；模型使用既有 `unweighted-update480/model`，TP1、BF16、max_model_len=32768、GPU memory fraction=0.88、prefix cache 开启。运行根为仓库 `runs/eval-infra-profile-20261128/`。三组依次通过同级 `gpu_queue` 执行，每组只使用其 reservation 中的一张卡，其余卡由 guardian 持有。

| 条件     | max_num_seqs | batched tokens | admission window | 模型执行   |
| -------- | -----------: | -------------: | ---------------: | ---------- |
| eager128 |          128 |           8192 |              256 | eager      |
| graph128 |          128 |           8192 |              256 | CUDA Graph |
| graph256 |          256 |          16384 |              512 | CUDA Graph |

固定工作量为 256 条请求各生成 256 tokens，重复两轮，单独计算首轮和预热后吞吐。仅此测速部分使用 `ignore_eos` 与 `min_tokens`，不产生 accuracy 样本。独立第三轮采集 5 个 decode step 的引擎子进程 GPU trace；trace 开销不计入吞吐。三组只测主线 transport，均不包含旧逐 decode 写盘、旧 Python logits processor 和 CPU grader，因此它们衡量 Graph 对干净 eager 路径的收益，不能当作旧完整 worker 的端到端速度比。随后测 8 条 MATH、12 条 AMC、12 条 AIME 的自然生成，沿用原协议与 sample0 seed。

32 条自然请求不足以验证 128／256 并发下的显存压力。另在 `runs/eval-infra-saturation-20261128/` 从完整 slot 集合按 seed42 打乱，取前 512 条原协议请求，对比 graph128／graph256，观察滚动生成、KV cache 和抢占。性能测试不计算正式 benchmark accuracy。

## 吞吐与热点

同预算开启 Graph 后，固定工作量吞吐提升 **3.03×**；再增加并发预算后为 eager 基线的 **4.23×**。自然 32 题总耗时缩短约 **2.84×**。每组只测一次引擎启动和两轮固定工作量，未估计运行间置信区间。

| 条件                           | 引擎启动（秒） | 固定首轮 tokens/s | 固定预热后 tokens/s | 自然生成（秒） | 自然输出 tokens |
| ------------------------------ | -------------: | ----------------: | ------------------: | -------------: | --------------: |
| [eager128](data/eager128.json) |          78.05 |             8,246 |               8,779 |         375.63 |         219,852 |
| [graph128](data/graph128.json) |          66.41 |            23,784 |              26,640 |         132.56 |         222,052 |
| [graph256](data/graph256.json) |          67.62 |            31,600 |              37,114 |         132.25 |         222,052 |

![固定吞吐、自然生成与启动耗时](figures/throughput.png)

两组 Graph 的自然回答长度与停止结果一致；eager 总 token 数少约 1%，说明相同协议和 seed 不保证跨执行形状逐 token 一致。自然计时既展示 wall time，也保留工作量，不能把它当作准确率等价验收。三组都保留一条到 24576 上限的回答。32 题没有触及 128／256 的并发差异，因此这部分改善主要来自 Graph。

引擎子进程的五个 decode step 定位到 CPU launch 间隙：

| 条件     | kernel 累计（ms） | kernel 首尾跨度（ms） | 区间并集／跨度 | 逐 kernel CPU launch 次数 | Graph launch 次数 |
| -------- | ----------------: | --------------------: | -------------: | ------------------------: | ----------------: |
| eager128 |             19.26 |                115.00 |          16.7% |                     1,955 |                 0 |
| graph128 |             19.64 |                 23.27 |          84.4% |                       125 |                 5 |
| graph256 |             27.48 |                 31.09 |          88.4% |                       125 |                 5 |

![GPU kernel 分类与调度间隙](figures/hotspots.png)

Graph128 的 GEMM 与 attention 分别占 kernel 累计时间 42.1% 与 31.5%，sampling 占 9.4%；Graph256 的 attention 占 38.6%、GEMM 占 34.4%、sampling 占 11.9%。逐算子调度消除后，热点转到已有原生计算 kernel。这里没有改写 attention／GEMM，也没有用降低精度、回答上限或采样数换速度。Graph 不启用 Inductor 编译，图捕获约两秒，128 条配置占额外显存约 0.13 GiB；启动总耗时还包含权重读取和 warmup，不能将表中的启动差异全部归因于 Graph。

结果由 [scripts/analyze.py](scripts/analyze.py) 从未 profile 的计时和单独 trace 生成；[scripts/benchmark.py](scripts/benchmark.py) 是本专题的 GPU 复算入口。

引擎 trace 的 kernel 累计时间可能有重叠；图中 busy time 使用 kernel 时间区间的并集，分母是首个 kernel 到最后一个 kernel 的跨度。这衡量 trace 中 GPU 有 kernel 执行的时间比例，不代表 SM occupancy。父进程 trace 主要包含 IPC 与等待，不能据其 CPU 汇总判断实际 GPU kernel 热点。Profiler 也会放大逐算子 Python 路径的成本，因此 trace 跨度比不能当作实际加速比；性能比只使用未 profile 的轮次。

## 长请求池与默认预算

512 条请求全部完成，slot 集合相同；每组都保留一次原协议的 repetition 停止。受执行形状影响，总 token 数略有变化，不能只看 wall time。128／256 同期各用一张卡，64 在后续单卡任务中测量；共享 CPU／启动 I/O 条件有差异，每组仅一次，不把约 1% 的差别解释成可靠优胜。

| 并发 | 完整生成（秒） | 输出 tokens | 平均 tokens/s | KV 采样峰值 | ≥99% 的十秒样本折算 | 到长度上限条数 |
| ---- | -------------: | ----------: | ------------: | ----------: | ------------------: | -------------: |
| 64   |         621.28 |   2,239,440 |         3,605 |       73.0% |                0 秒 |              5 |
| 128  |         589.88 |   2,243,797 |         3,804 |      100.0% |              210 秒 |              4 |
| 256  |         584.26 |   2,236,871 |         3,829 |      100.0% |              280 秒 |              2 |

![完整请求池完成进度与 KV 压力](figures/saturation.png)

[逐组数据与汇总](data/saturation/summary.json)保留全部 512 条 completion 时间、长度和停止类型。图中 KV 横轴从各自第一条统计样本开始；≥99% 时间仅按十秒采样点折算，不是连续 trace 积分。128／256 的日志未给出累计抢占数，不能把没有告警理解为零；64 的引擎快照记录 `vllm:num_preemptions=0`。

当前默认选择 **128 序列、8192 batched tokens、256 admission window、Graph、显存比例 0.88**。在这批长数学题中，64 比 128 慢约 5%，256 对 128 的改善不到 1%，而满 KV 的采样区间更长。固定短回答的 37k tokens/s 不适合作为本协议的生产吞吐估计。活跃集合会偏向驻留更久的长回答，不能用完成回答的平均长度直接推算并发；容量估计方法见[既有按长度估计](../validation-resources.md#estimated)，其历史数值不移用于本次运行。

该默认只由这个 checkpoint 的结果支持，不保证更大模型或另一长度分布最优。预算均可显式覆盖，实际执行记录保留各次设置；原始实验配置不回写。

## 长上下文的 kernel 热点

[scripts/long_context.py](scripts/long_context.py)进一步固定 48 条请求、每条 256 个强制输出 tokens、64 序列上限，只把构造输入长度从 256 改成 12288。输入经过专用性能填充／裁切，结果不进入 accuracy。每种长度两轮未 profile 计时，再单独采集五个 decode step；模型、BF16 KV、采样参数与引擎保持相同。

| 输入长度 | 预热后输出 tokens/s | 五步 attention 累计（ms） | 五步 GEMM 累计（ms） | attention／kernel 总时间 | kernel 区间并集／跨度 |
| -------- | ------------------: | ------------------------: | -------------------: | -----------------------: | --------------------: |
| 256      |              12,654 |                      5.00 |                 7.76 |                    30.4% |                 86.0% |
| 12288    |               1,902 |                    108.03 |                 7.77 |                    88.8% |                 99.1% |

![相同请求数下的上下文长度热点](figures/long-context.png)

[原始计时与 kernel 分类](data/long-context.json)显示，两种输入都是五次 Graph launch；GEMM 成本几乎相同，attention 随 KV 长度增加约 21.6 倍。12K 条件的 kernel 首尾跨度为 122.77 ms，区间并集约 121.68 ms，GPU 执行空隙已很小。这轮 trace 直接定位到长上下文 attention 成本；下面再用独立硬件计数器验证具体 kernel 的瓶颈。该合成对照解释长度成本，不代替完整自然回答的逐 kernel 比例。

[Nsight Compute 硬件计数器](data/deep/hardware.json)进一步采样同一 12K、48 请求形状的一个 FA3 decode kernel：耗时 768.8 μs，DRAM 吞吐为持续峰值的 **93.90%**，SM 吞吐为 **20.77%**，活跃 warp 占用为 **12.50%**。grid=132、每 block 256 threads，约一波 CTA；这为该 kernel 的显存带宽瓶颈提供直接证据，低 SM 占用不代表没有有效执行。Nsight Compute 2024.3.2 使用 node 级 Graph profiling，共九次 kernel replay，未锁 GPU 时钟；该结果只描述这个代表性 kernel，不能代表完整自然生成的平均带宽或 occupancy。硬件计时与普通吞吐轮次分开。

## 完整请求池与 CPU 的进一步 profile

[scripts/deep_profile.py](scripts/deep_profile.py)在相同模型上对比 FlashAttention 3、FlashInfer 与 Inductor 编译，并保留三轮预热后的短／长上下文计时、独立五步 kernel trace 和相同 512 条自然 slot。FA3 与编译路径同期各占一张卡，单次自然运行；启动含共享盘导入、权重和编译，不将其差异全归于编译。

| 路径                  | 启动（秒） | 自然生成（秒） | 自然输出 tokens | 自然 tokens/s | 启动＋自然生成（秒） |
| --------------------- | ---------: | -------------: | --------------: | ------------: | -------------------: |
| FA3、compile=0        |      84.56 |         576.74 |       2,233,130 |         3,872 |               661.30 |
| FA3、compile=3        |     132.81 |         530.64 |       2,217,729 |         4,179 |               663.44 |
| FlashInfer、compile=0 |     146.13 |         608.65 |       2,241,652 |         3,683 |               754.79 |

编译使短上下文 norm 的五步累计时间从 1.34 ms 降到 0.61 ms，预热吞吐约提升 7%；12K attention 仍约 108 ms，预热吞吐基本相同。自然生成吞吐约提升 7.9%，但这次首次启动与自然生成相加没有缩短，默认编译模式保留 0。不同执行路径的自然输出数相差约 0.7%，不是逐 token 一致的精度验收；完整 3120 条能否摊薄编译成本尚未验证。自然阶段此前有合成预热，表中的相加不是一轮冷启动完整 worker 计时。

FA3 最后 10% 请求占 184.97 秒，编译路径占 148.34 秒。完成率到 90% 后仍有大量长回答需要继续生成；尾部不能用短回答稳态吞吐估算。分析使用实际 completion 时间，既不降低回答上限，也不删除长回答。

![后端的固定工作量与完整请求池对照](figures/backends.png)

FlashInfer 在修复 JIT 工具链并预构建 kernel 后，512 条全部完成；自然吞吐比 FA3 低约 4.9%，短／12K 上下文的预热吞吐也分别低约 6.9%／3.7%。本次不切换后端，保留 vLLM 自动选择的 FA3。FlashInfer 在后续单卡任务中运行，存在运行间噪声；该负结果只适用于本模型和形状。启动计时使用已预构建的 JIT 缓存，不含最初工具链修复和编译成本。精选原始数据见 [三组汇总](data/deep/summary.json)。

CPU [计时记录](data/deep/cpu.json)使用 [scripts/cpu_profile.py](scripts/cpu_profile.py)从原有 977 条已生成回答中按 seed42 抽 512 条，覆盖 2,137,053 个输出 tokens，六个 grader、每批 64 条，单独 profile；源结果不修改。该集合只包含已经完成的回答，不代表全部 3120 条的长度分布。三次都逐条对照原有主分数、canonical 分数、答案和状态，512 条全部一致。

| canonical 回退进程                     | CPU 阶段（秒） | 主 verifier 累计（秒） | canonical 累计（秒） |
| -------------------------------------- | -------------: | ---------------------: | -------------------: |
| spawn                                  |          52.90 |                  13.04 |                55.68 |
| 再启动 forkserver                      |          54.67 |                  11.97 |                64.36 |
| CPU grader 中预先 fork 一个回退 worker |          25.98 |                  11.69 |                 8.44 |

![固定回答的 CPU 判分对照](figures/grading.png)

累计函数时间跨六个进程相加，不能与 wall time 直接作占比。两条 canonical 回退在 spawn 下分别耗时约 24 秒，嵌套 forkserver 仍需启动新服务，未得到加速。最终只在 CUDA 已隐藏、未初始化 CUDA、单 Python 线程的 forkserver grader 中提前创建一个 CPU 回退进程；GPU 生成及组合 `all` 路径保持 spawn。`grading.math_start_method=spawn` 可用于对照，数学解析、30 秒回退超时与评分规则保持原样。真实 worker 的独立 40 条判分 canary 也完成，阶段耗时 24.05 秒。所有 CPU profile 含分析开销，约 2.04× 只适用于这批固定回答的测量。

## 恢复、覆盖与复算

正式结果保留原来的 `inputs.json`、`responses.jsonl`、`scores.jsonl`、`metrics.json`。运行预算记录到 `runtime.json` 和 `runtime-history.jsonl`，不进入采样身份；新回答的 `runtime_id` 关联实际预算，history 同时记录恢复前已有回答数。旧回答不补造执行身份。恢复逐条检查 slot、seed、协议与 token 长度；汇总还要求分数 slot 与保存回答一一对应，且回答身份一致。CPU `score` 阶段拒绝不完整的生成产物。具体阶段和环境变量见研究包接口（`../../../../research/studies/reuse_budget/README.md`）。

CPU 判分的 Linux `score` 配置使用 forkserver，并在独立服务器预加载依赖；`all`／GPU 生成路径保持 spawn，绝不 fork 已初始化的 GPU 引擎。判分启动方式由 `evaluation.json` 的 `grading` 显式声明。40 条相同回答的判分阶段从 spawn 的 57.62 秒降到 forkserver 的 23.56 秒，约 **2.45×**；逐 slot 的主分数、canonical 分数、答案、状态及聚合 metrics 全部一致。两次实际判分函数累计分别约 3.54 秒和 3.37 秒，说明这批 canary 的主要 CPU 成本是进程／依赖启动；这不是 3120 条完整判分的同比加速估计。计时包含 grader pool 生命周期，不包含上层 CLI 的导入和输入校验。

真实 worker 的独立 canary 位于 `runs/eval-infra-canary-20261128/`：两条 MATH 各四个样本、一条 AMC 与一条 AIME 各十六个样本，共 40 条。[执行与恢复证据](data/evidence.json)记录实际完成 40 条回答和 40 条分数，生成引擎启动 65.60 秒、引擎 step 累计 10.45 秒、保存回答的 consumer 累计 0.068 秒。完成后在隐藏 CUDA 的环境重新调用 `all`，正常返回，回答和分数文件的 SHA256 保持不变，未加载生成引擎。它验证原协议生成、独立 CPU 判分与恢复，不替代 3120 条正式覆盖或模型精度比较。

[回收收据](data/evidence.json)记录七个有界 GPU 任务的计算均退出 0，全部验证 guardian 回收。Graph128 在回收阶段发生 guardian 重启，因此队列收据为 `interrupted`，14.11 秒后完成回收验证；其计算 JSON 与 trace 已完整写出。其余六项收据为 `complete`。计算产物与队列终态分别核验，不能把这条 `interrupted` 收据当作正常完成信号。

本轮进一步 profile 的 [执行证据](data/deep/evidence.json)另记九次 GPU 尝试：包括工具链失败、一次未捕获到 kernel 的无效采样，以及最终成功的硬件采样和 FlashInfer 对照。所有任务均已终止并验证 guardian 回收；最终任务计算退出 0，6.02 秒完成回收，八张卡均由 guardian 持有。正式 accuracy 队列保持暂停。

GPU 复算使用已分配的单张 GPU，从仓库根独立运行以下 benchmark。启动前显式设置 `CUDA_VISIBLE_DEVICES` 为已分配设备；输出为 console／本地 JSON，不上传 SwanLab。运行目录须另取新名，不覆盖文中证据。

```bash
export LD_LIBRARY_PATH="$PWD/.venv-vllm028/cuda-compat/usr/local/cuda-13.0/compat:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export VLLM_PLUGINS= VLLM_WORKER_MULTIPROC_METHOD=spawn
.venv-vllm028/bin/python examples/mirroropd/docs/infra/performance/checkpoint-evaluation/scripts/benchmark.py \
  --root runs/eval-infra-repeat --variant graph256
```

原始 trace／引擎日志先用 [scripts/extract.py](scripts/extract.py) 显式提取成标准 JSON，再由绘图脚本读取。提取参数为 `--source <原始JSON> --output <标准JSON>`，可显式指定 `--trace <trace.gz>`、`--engine-log <引擎日志>` 或 `--refresh-case-traces`；输入缺失就失败，不根据本机旧路径是否存在改变绘图结果。原始记录与提取后的标准记录分别保存。

精选 JSON 也支持独立重绘，不需要模型、GPU 或原始 trace：

```bash
eval_report_dir=examples/mirroropd/docs/infra/performance/checkpoint-evaluation
.venv-tim/bin/python "$eval_report_dir/scripts/analyze.py" \
  --root "$eval_report_dir/data" --output "$eval_report_dir" \
  --saturation-root "$eval_report_dir/data/saturation" --long-context-root "$eval_report_dir/data" \
  --deep-root "$eval_report_dir/data/deep"
```

CPU 判分复算只读取已有回答，输出另取新目录：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv-vllm028/bin/python examples/mirroropd/docs/infra/performance/checkpoint-evaluation/scripts/cpu_profile.py \
  --config /absolute/evaluation.json \
  --output runs/eval-cpu-repeat --nested-fork
```

FlashInfer 后端需要完整、版本匹配的 JIT 工具链。本次系统 nvcc 12.6 无法编译 XQA；环境内 nvcc 13.2、CRT 13.3 与 runtime 13.0 也不匹配。验证使用独立目录，固定 `nvidia-cuda-nvcc==13.0.88`、`nvidia-cuda-crt==13.0.88`、`nvidia-nvvm==13.0.88`、`nvidia-cuda-runtime==13.0.96`、`nvidia-curand==10.4.0.35`。pip wheel 的 `lib/` 目录补上 `lib64 -> lib` 和 `lib/libcudart.so -> libcudart.so.13`，不覆盖现有环境中的包。该依赖配置仅用于本报告的 vLLM 0.28／H800 验证，不是跨 CUDA 版本的通用安装方案。

依赖准备好后，先用 CPU-only 的 `--prebuild` 构建本模型所需的 BF16、head_dim=128、GQA=2、page=16 kernel，再通过队列运行 `scripts/deep_profile.py --case flashinfer --natural 512`，GPU 任务显式传同一个 `CUDA_HOME`。预编译不需要 GPU reservation；它不推断其他模型形状。

```bash
CUDA_VISIBLE_DEVICES='' FLASHINFER_CUDA_ARCH_LIST=9.0a \
  CUDA_HOME="$PWD/.venv-vllm028/cuda-toolkit-13.0/nvidia/cu13" \
  .venv-vllm028/bin/python examples/mirroropd/docs/infra/performance/checkpoint-evaluation/scripts/deep_profile.py \
  --root runs/eval-prebuild-repeat --prebuild
```

硬件计数器在已有 reservation 内用 `ncu --target-processes all --profile-from-start off --graph-profiling node --clock-control none --kernel-name-base demangled --kernel-name 'regex:.*FlashAttnFwdSm90.*' --launch-count 1` 启动同一脚本的 `--case fa3 --hardware`。实际采集的指标与单位见 [hardware.json](data/deep/hardware.json)。必须检查是否生成有效 ncu report；工具返回零但提示 `No kernels were profiled` 不能算采样成功。

这里只测一个已导出的 Qwen checkpoint；模型大小、回答长度分布、缓存状态与多卡同时加载都影响结果。固定短回答的吞吐提升不能直接解释为整个 checkpoint 队列同比提速。正式评测继续前应沿用完整协议，记录预热、生成、判分、导出各自耗时与有效覆盖。

当前执行入口与结果格式见[评测包合同](../../../../../../verl/trainer/evaluation/README.md)。[重构判分验收](data/refactor-verification.json)和[单一配置格式验收](data/schema-verification.json)记录同一组 40 条回答的逐项一致性与文件身份；原始日志保留在运行目录。这些验收验证恢复和评分，不是新的 GPU 吞吐对照。

## 2026-12-07：H800 离线评测与 38.7× CPU 判分优化

本轮在同一 `rprox-bhatt-u80` checkpoint、固定题目和采样协议上完成单 H800 配对切片与 8×H800 全量验收。全量 6,390 条回答的生成、合并和 CPU 判分从旧路径约 **173.5 分钟**缩短到 **21.25 分钟（8.16×）**。独立复判已有 BF16 回答的 CPU 优化达到 **38.70×**；这是另一组固定回答的判分对照，不能与生成加速直接相乘。以下新增结果适用于本轮五域协议，前文 2026-11-28 的三域设置和结论保留为历史记录。

### 单 H800：六配置配对切片

每组均完成 1,860 条回答和 1,860 个唯一 slot：五域各取按 `(dataset, id)` 排序的前 30 题，MATH-500×4、AMC23×16、AIME24×16、AIME25×16、LCBv5×10。权重保持 BF16；`fp8` 仅量化 KV cache，未做 KV scale 校准。沿用 temperature=1、top_p=0.95、seed=42、回答上限 24,576 与重复检测，TP=1、max_model_len=32,768、CUDA Graph 开启。

`088/094` 表示显存比例 0.88/0.94；`grouped` 为 `grouped_lpt`。128 序列使用 8,192 batched tokens／256 request window，`s256` 使用 256 序列、16,384 batched tokens／512 request window；除 `c3` 的 compilation mode=3 外均为 0。`bf16_grouped_094` 为 128 序列。前两组同时改变 admission 顺序和显存预算，不能把其差异单独归因于排序。

下表 wall 是生成阶段墙钟（含启动、保存回答），engine step 是同步 `engine.step()` 累计时间；step tok/s 与 E2E tok/s 分别以这两种时间为分母，均不含 CPU 判分。加速比为 `bf16_shuffled_088` 的生成 wall 除以本组 wall。五域 Avg@k 使用各域 `eval/accuracy/*/avg_at_n` 主分数，不混入 canonical 或 sample0 指标。

| 配置                      | wall（s） | engine step（s） | step tok/s | E2E tok/s | wall 加速 | 平均 tokens |
| ------------------------- | --------: | ---------------: | ---------: | --------: | --------: | ----------: |
| `bf16_shuffled_088`       |  2,467.95 |         2,236.05 |    5,055.3 |   4,580.3 |     1.00× |     6,077.4 |
| `bf16_grouped_094`        |  2,404.98 |         2,175.60 |    5,190.6 |   4,695.6 |     1.03× |     6,071.4 |
| `bf16_grouped_094_s256`   |  2,397.74 |         2,167.04 |    5,172.9 |   4,675.2 |     1.03× |     6,026.8 |
| `fp8_grouped_094_s128`    |  1,618.33 |         1,392.69 |    8,052.9 |   6,930.1 |     1.52× |     6,029.7 |
| `fp8_grouped_094_s256`    |  1,544.66 |         1,317.82 |    8,527.5 |   7,275.2 |     1.60× |     6,041.8 |
| `fp8_grouped_094_s256_c3` |  1,586.80 |         1,290.66 |    8,689.1 |   7,067.4 |     1.56× |     6,029.4 |

| 配置                      | MATH-500 Avg@4 | AMC23 Avg@16 | AIME24 Avg@16 | AIME25 Avg@16 | LCBv5 Avg@10 | CPU score wall（s） |
| ------------------------- | -------------: | -----------: | ------------: | ------------: | -----------: | ------------------: |
| `bf16_shuffled_088`       |         78.33% |       70.62% |        32.71% |        26.25% |       15.00% |              171.55 |
| `bf16_grouped_094`        |         78.33% |       71.25% |        34.38% |        26.04% |       15.00% |              169.69 |
| `bf16_grouped_094_s256`   |         79.17% |       71.88% |        32.29% |        25.83% |       15.00% |              138.23 |
| `fp8_grouped_094_s128`    |         81.67% |       71.04% |        30.21% |        21.04% |       17.33% |              134.33 |
| `fp8_grouped_094_s256`    |         83.33% |       71.04% |        32.92% |        25.00% |       18.33% |              104.62 |
| `fp8_grouped_094_s256_c3` |         81.67% |       75.83% |        34.58% |        22.92% |       18.00% |              119.43 |

`fp8_grouped_094_s256` 的生成 wall 最短，为基线的 1.60×；`c3` 虽提高 step 吞吐，额外启动成本使 wall 增至 1,586.80 秒，本轮不推荐。BF16 提高并发到 256 后 wall 改善有限。配对指输入题目、slot 和 seed 相同，不意味着不同执行形状逐 token 一致；小切片分数的上下波动不构成等价证明。

来源为仓库 `runs/infra-bench-20261207/offline-slice/` 下六组同名 `*-generate.json` 与 `*-score.json`；表中分别读取生成摘要和判分 metrics，配置定义见 [benchmark_offline_gpu.py](../../../../benchmarks/evaluation/benchmark_offline_gpu.py)。

### 全量 6,390 条：生成、合并与判分端到端

全量覆盖 MATH-500 的 500×4、AMC23 的 40×16、AIME24/25 各 30×16、LCBv5 的 279×10。新路径为八个独立 TP1 引擎做数据并行（DP）分片，全部成功后合并，再启动隐藏 CUDA 的 32-worker 暖模板 CPU 判分；不是 TP8，也不把评分塞进生成循环。

| 路径                                                               |            生成与合并 |           CPU 判分 |                总耗时 | 端到端加速 |
| ------------------------------------------------------------------ | --------------------: | -----------------: | --------------------: | ---------: |
| 旧：1×H800 BF16 KV + 旧 6-worker CPU grader                        |              91.4 min |           82.1 min |             173.5 min |      1.00× |
| 新：8×H800 DP `fp8_grouped_094_s256` + 32-worker 暖模板 CPU grader | 1,058.9 s = 17.65 min | 约 216 s = 3.6 min | 1,275.0 s = 21.25 min |      8.16× |

旧计时 JSON 的原值为生成 5,485.503838 秒、判分 4,927.868189 秒；表中沿用 91.4＋82.1＝173.5 分钟的阶段展示值，8.16× 按该展示值与 21.25 分钟计算。新 `benchmark-all.json` 的 `wall_seconds=1275.02`、`makespan_seconds=1058.9479826912284`；两者之差 216.072 秒是评分子进程及其启动、校验等外围成本，不能当作内部 grader 函数时间。内部 `grading-timing.json` 为 174.045 秒。分片内部生成 makespan 为 900.529 秒，其口径不含父进程完整分片启动和合并开销，不能替代端到端表中的 1,058.9 秒。

全量完成 6,390 个唯一 slot，输出 28,581,696 tokens。以上是墙钟加速，使用的 GPU 数从一张增加到八张，不代表 GPU 时成本下降 8.16×。计时来源为 `runs/infra-bench-20261207/offline-full-8gpu/fp8_grouped_094_s256/benchmark-all.json`；旧基线来自 `runs/rprox-5outer-pilot-20261206-v4/multidomain/rprox-bhatt-u80/results/{generation-timing,grading-timing}.json`。

### 科学可比性与配置建议

下表比较新全量 FP8 与旧全量 BF16 的主分数；差值为 FP8 减 BF16，单位为百分点（pp）。两组使用同一 checkpoint 与评测协议，但执行形状和 grader 实现不同，因此不是只改变 KV dtype 的严格因果实验。

| 域／指标                             | 新 FP8 KV + 8-GPU DP | 旧 BF16 KV + 1 GPU |      差值 |
| ------------------------------------ | -------------------: | -----------------: | --------: |
| MATH-500 Avg@4（500 题，2,000 回答） |               86.35% |             86.30% |  +0.05 pp |
| AMC23 Avg@16（40 题，640 回答）      |               69.53% |             69.69% |  −0.16 pp |
| LCBv5 Avg@10（279 题，2,790 回答）   |               16.95% |             17.24% |  −0.29 pp |
| AIME24 Avg@16（30 题，480 回答）     |               31.46% |             33.33% | −1.875 pp |
| AIME25 Avg@16（30 题，480 回答）     |               23.75% |             26.04% | −2.292 pp |
| 全部回答的加权平均 tokens            |                4,473 |              4,504 |  约 −0.7% |

较大回答集上的 MATH-500、AMC23、LCBv5 均在 **±0.3 个百分点**内，平均长度也接近；这支持将未校准 FP8 KV 用于快速开发和筛选。AIME24/25 每域仅 30 道题、回答更长，本次分别下降约 **1.87／2.29 个百分点**。若粗略把每域 480 条回答当作独立 Bernoulli 样本，下降约为 1 SE 的量级；同题多次采样相关，这不是按题配对的显著性检验，也不能据此排除量化影响。

| 用途                   | 推荐配置                                                    | 依据与边界                                                             |
| ---------------------- | ----------------------------------------------------------- | ---------------------------------------------------------------------- |
| 快速开发／筛选循环     | FP8 KV + `grouped_lpt` + 8-GPU DP + 32-worker CPU 判分      | 全量实测 21.25 分钟、8.16×；保留 AIME 波动风险                         |
| 论文 canonical AIME 表 | **BF16 KV + `grouped_lpt` + 8-GPU DP + 32-worker CPU 判分** | 消除 KV 量化风险；端到端仍预计约 6×，但本轮未实测此配置的八卡全量 wall |

BF16 的约 6× 是容量规划估计：将已测新路径的生成部分按单卡切片 BF16/FP8 wall 比例放大，再加约 216 秒评分外围阶段，不能作为另一条已完成的全量测速。这里的 canonical 指论文采用的正式结果配置；表中 accuracy 仍取主分数，不替换成 `canonical/*` verifier 指标。全量分数来源为上述新 `benchmark-all.json` 的 `metrics` 与旧 `rprox-bhatt-u80/results/metrics.json`。

### CPU 暖模板：38.70× 固定回答复判

暖模板持久会话复用 runner／NumPy 导入，通过两层 fork 分别隔离题目 helper 和 candidate；测试数据按文件并行预物化为 pickle fixture，在同题 candidate 间通过 CoW 共享。离线评分默认优先使用可写共享内存目录，避免共享盘临时文件与重复 JSON 解码；原始回答保留 token IDs。实现、隔离边界与完整验收见 [LCB 暖模板持久会话与全量真实数据验收](../../evaluation/lcb/2026-10-22-隔离判分器使用与验收.md#2026-12-07暖模板持久会话与全量真实数据验收)。

| 固定真实回答集（各 6,390 条） | 旧 CPU score（s） | 暖模板 CPU score（s） |   加速 | 验收                          |
| ----------------------------- | ----------------: | --------------------: | -----: | ----------------------------- |
| `rprox-bhatt-u80`             |          4,927.87 |                127.34 | 38.70× | 6,389/6,390 与原评分一致      |
| `initial-u0`                  |          1,934.73 |                 63.92 | 30.27× | 6,390/6,390 一致（100%）      |
| `full-fkl-u80`                |                 — |                151.94 |      — | fresh `0→6,390`，无旧评分配对 |

前两行沿用 LCB 验收文档的固定回答复判数据；`rprox-bhatt-u80` 的一条差异原因未在汇总中给出，不能宣称逐条完全等价。第三行直接核对 `runs/rprox-5outer-pilot-20261206-v4/multidomain/full-fkl-u80/results/grading-timing.json` 的 151.939678 秒。127.34 秒与新 FP8 回答集约 216 秒的端到端评分阶段来自不同回答集和计时口径，不互相替代。

### 可复算的解耦 CLI

在仓库根目录、已有 vLLM 0.28 环境和已分配的 H800 上运行。配置内的模型、题目清单和 Parquet 路径必须存在；迁移机器时先准备等价配置。输出另取新目录，冻结配置及历史产物不修改。以下命令展示复算方式，本次文档更新未执行 GPU 生成或重新判分。

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VLLM_PLUGINS= VLLM_WORKER_MULTIPROC_METHOD=spawn
export LD_LIBRARY_PATH="$PWD/.venv-vllm028/cuda-compat/usr/local/cuda-13.0/compat:/usr/local/nvidia/lib:/usr/local/nvidia/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
eval_config=runs/rprox-5outer-pilot-20261206-v4/multidomain/rprox-bhatt-u80/evaluation.json
eval_module=examples.mirroropd.benchmarks.evaluation.benchmark_offline_gpu

# 六配置配对切片：每次单独生成，再在 CPU 上判分。
for variant in bf16_shuffled_088 bf16_grouped_094 bf16_grouped_094_s256 \
  fp8_grouped_094_s128 fp8_grouped_094_s256 fp8_grouped_094_s256_c3; do
  eval_output="runs/eval-repeat-20261207/slice/$variant"
  CUDA_VISIBLE_DEVICES=0 .venv-vllm028/bin/python -m "$eval_module" \
    --config "$eval_config" --variant "$variant" --output "$eval_output" \
    --phase generate --gpus 0 --num-shards 1 --max-per-dataset 30
  CUDA_VISIBLE_DEVICES='' .venv-vllm028/bin/python -m "$eval_module" \
    --config "$eval_config" --variant "$variant" --output "$eval_output" \
    --phase score --max-per-dataset 30 --workers 32 --lcb-max-batch-size 5
done

# 全量快速筛选；论文 AIME 复算改用 bf16_grouped_094_s256，另取输出目录。
variant=fp8_grouped_094_s256
eval_output="runs/eval-repeat-20261207/full/$variant"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 .venv-vllm028/bin/python -m "$eval_module" \
  --config "$eval_config" --variant "$variant" --output "$eval_output" \
  --phase generate --gpus 0,1,2,3,4,5,6,7 --num-shards 8

# 生成命令已合并八个分片；此后评分不占 GPU，可移到 CPU 节点执行。
CUDA_VISIBLE_DEVICES='' .venv-vllm028/bin/python -m "$eval_module" \
  --config "$eval_config" --variant "$variant" --output "$eval_output" \
  --phase score --workers 32 --lcb-max-batch-size 5
```

生成和评分分别写入 `benchmark-generate.json`、`benchmark-score.json`，总墙钟需另行计量；它们的和不包含两条 CLI 之间的人工等待。若需直接复算原 `benchmark-all.json` 的计时范围，可将全量生成命令的 `--phase generate` 改为 `--phase all --workers 32 --lcb-max-batch-size 5`，此时内部仍先生成并合并，再启动独立隐藏 CUDA 的 CPU 评分子进程，无需重复运行最后一条 score 命令。完成后核对 `responses=unique_slots=6390`、评分覆盖、`complete.json` 与各域样本数；切片对应 1,860。恢复会复用已有产物，重新测速须使用新输出目录。
