# Signal 停止、partial rollout 与资源交接的实现调研

本页比较可直接影响 MirrorOPD 接口的公开源码。训练内部的问题是：生成请求如何等待评分、KV 如何续接、teacher 如何与 actor 分配显存和计算时间。HQ 不参与这些决策。Streaming 返回 token 不等于引擎停止计算，partial rollout 也不天然保留 KV 或随机数状态。当前公共统计接口见 [prefix 统计](../../infra/architecture/prefix-statistics.md)，在线资源方案与未完成验收见 [设计记录](../../../.agents/notes/proposed/architecture/2026-11-29-Signal停止与Chunk资源边界.md)。

## 来源与核验范围

2026-11-29 直接读取 GitHub commit API、源码、文档和相关测试。以下链接固定到当次 commit；上游实现会继续变化。实际执行仅验证本机 vLLM 0.28、Qwen3、单卡 H800；SGLang、AReaL、slime、KAT 的结论来自代码走读，没有在本机部署或复现它们的性能结果。

| 项目 / commit         | 阅读入口                                                                                                                                                                                                                                                                                                                                                                                                  | 实际提供的机制                                                                                     |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| vLLM `740a766278f8`   | [async RL](https://github.com/vllm-project/vllm/blob/740a766278f811ef56277e7fb49e080c48060f09/docs/training/async_rl.md)、[sleep](https://github.com/vllm-project/vllm/blob/740a766278f811ef56277e7fb49e080c48060f09/docs/features/sleep_mode.md)、[scheduler](https://github.com/vllm-project/vllm/blob/740a766278f811ef56277e7fb49e080c48060f09/vllm/v1/core/sched/scheduler.py)                        | pause 的 abort / wait / keep；KV 清理；权重版本；sleep / wake 与缓存重算                           |
| SGLang `0adbc2076732` | [scheduler](https://github.com/sgl-project/sglang/blob/0adbc2076732ed2c3dc7cdc476c431da26292b4d/python/sglang/srt/managers/scheduler.py)、[tokenizer manager](https://github.com/sgl-project/sglang/blob/0adbc2076732ed2c3dc7cdc476c431da26292b4d/python/sglang/srt/managers/tokenizer_manager.py)                                                                                                        | in_place / retract；drain overlap result；request abort；独立的内存释放                            |
| verl `22a8903ae6e6`   | [上游 server](https://github.com/volcengine/verl/blob/22a8903ae6e661adc19ea9f8af2b9397eb5773c9/verl/workers/rollout/vllm_rollout/vllm_async_server.py)；本地 [vLLMHttpServer](../../../../../verl/workers/rollout/vllm_rollout/vllm_async_server.py)                                                                                                                                                      | 关闭 admission、提交握手、drain、abort 和 replica 生命周期                                         |
| AReaL `9c83e31bdbe0`  | [异步协议](https://github.com/inclusionAI/AReaL/blob/9c83e31bdbe0f051446f41fa96dd1bdb523d25fc/docs/en/algorithms/async.md)、[SGLang adapter](https://github.com/inclusionAI/AReaL/blob/9c83e31bdbe0f051446f41fa96dd1bdb523d25fc/areal/engine/sglang_remote.py)、[offload 测试](https://github.com/inclusionAI/AReaL/blob/9c83e31bdbe0f051446f41fa96dd1bdb523d25fc/tests/test_sglang_pause_for_offload.py) | partial trajectory、版本延迟控制；先 abort 返回 partial，再 in_place pause 才进入安全 offload 窗口 |
| slime `e3b669fd1919`  | [调度](https://github.com/THUDM/slime/blob/e3b669fd1919b12e9c30749cbb11becfd6a271ce/docs/en/advanced/rollout-scheduling.md)、[streaming](https://github.com/THUDM/slime/blob/e3b669fd1919b12e9c30749cbb11becfd6a271ce/slime/rollout/sglang_streaming_rollout.py)、[accumulator](https://github.com/THUDM/slime/blob/e3b669fd1919b12e9c30749cbb11becfd6a271ce/slime/rollout/streaming_utils.py)            | partial buffer、逐 token behavior version；累计/增量 SSE 校验；终态元数据限制；有界预取与背压      |
| KAT `db5486626696`    | [官方 online rollout](https://github.com/xhran2010/KAT/blob/db5486626696bec49a51ed971cb9a27338f7c75f/distillation/online_rollout.py)、[停止规则](https://github.com/xhran2010/KAT/blob/db5486626696bec49a51ed971cb9a27338f7c75f/distillation/kl_truncation.py)                                                                                                                                            | chunk 生成 + 带 KV 的 teacher/student 增量评分；纯停止函数共用于线上和离线；缓存教师监督           |

## 按研究范式定位本文

2026-11-30 补读 Flash-OPD v1、KAT v1、ADWIN v1 与 STOPD v5 的公开全文，并重新核对 Sarathi-Serve、DistServe 摘要。下表区分作者实际目标、结论条件和我们还需完成的对照；“没有在所核对实现中看到”不等于证明整个领域没有该方法。HTML、正文抽取和访问记录保存在 `runs/prefix-critical-path-20261130/introduction-review/`；公开代码的固定 commit 仍以上表和下文为准。未复现论文作者的准确率或速度数字。

**控制监督范围。** 固定 horizon、训练进度控制和随机 horizon 的共同点，是先决定可计算的监督范围。固定截断实现简单，但移除深位置；ADWIN 通过延迟完整 probe 调整同步窗口；STOPD 通过随机保留和 IPW 修正 gradient sum。它们对“与完整训练一致”的定义不同，不能把节省 token、保持梯度和保持任务准确率混成同一个结论。

**控制轨迹停止。** Flash 与 KAT 都观察已生成 prefix，再决定是否续写，区别在所判别的对象：前者累计低相容事件，后者检测持续低 KL 的 agreement trap。两者已经说明局部信号要带历史；我们采用全词表正期望 excess，属于另一种代理成本，尚未证明它比相容性或 KL 更接近监督价值。

**控制执行成本。** PagedAttention/SGLang 管理 KV 的增长、共享与复用；Sarathi-Serve 管理 prefill/decode 混排；DistServe 管理阶段分离、资源比例和通信。这些机制与 OPD 评分、更新可以组合，但不是我们新增的机制。新增论证必须显示：已有机制组合后，teacher 监督留存、actor 更新和模型版本切换仍带来独立且可解决的瓶颈。

| 范式 / 代表工作                                                                                            | 已覆盖的内容                                                                   | 结论与边界                                                                            | 对本文的约束                                                                                                  |
| ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| 固定/进度 horizon：[ESR](https://arxiv.org/abs/2605.27028)、[TOPD/POPD](https://arxiv.org/abs/2605.31490)  | 固定短 prefix 或随训练扩长                                                     | 缩短训练范围；不自动保持完整目标                                                      | 等 token 固定长度必须保留；R 若不优于它，不能宣称更会选监督                                                   |
| 对齐审计：[ADWIN §3.2、§4、Limitations](https://arxiv.org/html/2605.28396v1)                               | 局部几何下的 prefix/full 方向质量、延迟完整 probe、staleness 控制              | 使用同步窗口，明确为减少异长 straggler；不保证所有情形下保持完整训练性能              | “观察长尾”“用完整 probe 审计”“梯度对齐选长度”均不是空白；普通 forward 也不能未经核验当作精确参数梯度 cosine   |
| 累计边界验证：[Flash §4、附录 B.2、C.2–C.3、F](https://arxiv.org/html/2610.06105v1)                        | 精确事件累计决定停止；近期事件率预测检查；缓存生成、验证结果复用和训练时间分解 | 停止定理保证所定义代理边界，不保证下游准确率；附录明确验证 prefix 重算且无持久验证 KV | 不能认领“预测与判断分离”；有 cache 的替代值得比较，但 KAT/serving 已提供相关机制，不能仅凭补 cache 就宣布创新 |
| 持续低 KL：[KAT §3–4、附录 B–C](https://arxiv.org/html/2606.09471v1)                                       | 退化 prefix 上的低 KL trap、梯度几何分析、动态阈值和增量评分                   | 以数学推理为主；多个超参数；低 KL 不等于有益一致                                      | 不能把低 R/低 KL 一律解释成健康，也不能把 teacher 过度自信的风险当作全新发现                                  |
| 随机截断修正：[STOPD §3.2、附录 A–B](https://arxiv.org/html/2610.21337v5)                                  | 条件 gradient-sum 无偏、归一化误差分解、同状态 optimizer 一步误差              | lagged 分母带来尺度差异，仍有截断方差；不保证同一 Adam 路径或最终准确率               | 不能把“用 IPW 保目标”当作新理论，也不能把无偏 sum 扩大为有限批 token-mean 完全无偏                            |
| 请求缓存：[PagedAttention](https://arxiv.org/abs/2309.06180)、[SGLang](https://arxiv.org/abs/2312.07104)   | 动态 KV 内存、页式/前缀复用                                                    | serving 执行；不直接判断监督价值                                                      | 请求独立 KV 与幸存者 cache 是已有基础能力                                                                     |
| 执行调度：[Sarathi-Serve](https://arxiv.org/abs/2403.02310)、[DistServe](https://arxiv.org/abs/2401.09670) | chunked prefill、stall-free 混排；阶段解耦和带宽感知放置                       | 以服务延迟、吞吐、goodput 为目标；不能直接搬用其硬件速度                              | “填 bubble”“分卡”太宽泛；要比较 OPD 特定的监督复用、reuse 和版本同步完整成本                                  |

**当前差异应如何表述。** 我们测量一个既有 serving 基础之上的 OPD 训练执行问题，并尝试在给定保留规则下优化完整周期。Flash 已做训练时间分解，ADWIN 已处理异长 straggler，KAT 已做 cache 增量评分，因此“首次研究截断成本/长尾/增量评分”均不成立。可能的研究推进是证明已有基础的组合仍不能有效处理某类 OPD 评分—更新耦合，并提出在相同保留语义、多个模型与真实训练中稳定有效的控制器；这仍是研究假设，当前证据不足以宣称最优或首创。

## 缓存与连续组批不是新的问题

[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)明确研究请求 KV 随生成动态增长/缩小、碎片与重复复制，以及页式管理和跨请求共享；[SGLang](https://arxiv.org/abs/2312.07104)以 RadixAttention 复用复杂程序执行中的 KV。2026-11-30 核对了两篇摘要，并结合上表固定版本的公开实现阅读。这些工作足以否定“按请求持有 KV、请求退出后保留幸存缓存”本身是我们的新意，本文不复现其吞吐数字。

目前本机停止诱发的评分重放来自 padded HF cohort 路径，尚不能代表原生 paged 后端或 Flash-OPD 的成本。应先加入原生后端和原始 Flash 对照：若更换正确的缓存管理即消除差距，就把它作为实现修复。论文问题需要进一步落到 OPD 的监督标签复用、模型交接、检查代价和达到同质量所需的完整墙钟，而不把通用 serving 优化重新命名。

## Flash-OPD：共享八卡，轮流生成与验证

核验官方仓库 `Onedean/Flash-OPD` 的 commit `aa3252e3351265c639b442d103a01acbe4c7406a`。其默认方案没有把八卡固定切成 rollout / teacher 两组：[资源映射](https://github.com/Onedean/Flash-OPD/blob/aa3252e3351265c639b442d103a01acbe4c7406a/verl/verl/trainer/main_ppo.py#L179)将 ActorRollout 和承担 teacher 的 RewardModel 放入同一个 `global_pool`；[配置](https://github.com/Onedean/Flash-OPD/blob/aa3252e3351265c639b442d103a01acbe4c7406a/verl/verl/trainer/config/reward_model/reward_model.yaml#L10)默认 `enable_resource_pool=False`。[公共启动器](https://github.com/Onedean/Flash-OPD/blob/aa3252e3351265c639b442d103a01acbe4c7406a/experiments_scripts/common.sh#L249)默认八卡、rollout TP=1，即八个单卡生成副本；FSDP student 和 teacher 共享这组卡。

每轮实际顺序是 **生成一段 → student log-prob forward → teacher forward → 判断停止 → 存活轨迹继续**。[验证函数](https://github.com/Onedean/Flash-OPD/blob/aa3252e3351265c639b442d103a01acbe4c7406a/verl/verl/trainer/ppo/ray_trainer.py#L468)依次调用两次 RPC，没有展示 teacher 与 decode 的并发流水线。因此某个模型等待另一个阶段，不能直接算作整张 GPU 的空闲。

[Flash 启动器](https://github.com/Onedean/Flash-OPD/blob/aa3252e3351265c639b442d103a01acbe4c7406a/experiments_scripts/flash-opd.sh#L75)默认 `hold_awake=True`、`gpu_memory_utilization=0.6`。vLLM 在验证间隙保持驻留，给验证 forward 留显存，所有轨迹结束后才 sleep；0.6 是 vLLM 内存规划参数，不是固定给 teacher 划出 40% 显存，也不是计算利用率。源码记录降低预留是因为 0.8 下验证 OOM，避免反复恢复可降低轮间固定开销。这支持共享显存下的阶段交替，不能据此宣称填满了 teacher 的计算 bubble。

[论文附录 C](https://arxiv.org/html/2610.06105v1)明确验证端没有持久 KV，需要重算 prefix；源码虽支持复用验证输出，但启动器的 `reuse_verify` 默认仍为 False。论文硬件为八张约 96 GB 的 H20，本机为约 80 GB 的 H800，不能照抄共驻显存比例。我们应先测当前共享八卡的阶段边界、生成长尾与每卡活跃情况，再比较共驻交替和专用 scorer；7+1 是待验证的替代方案，不是 Flash-OPD 原方案。

## 信号控制：最接近的是 KAT，但目标不同

这里有三个容易混淆的 chunk。引擎的 **chunked prefill** 将长 prompt 拆成多个调度批次，改善 prefill/decode 混排；它不提供基于 teacher 信号的 rollout checkpoint。**Streaming** 让调用方提前收到输出；消费端暂时不读，不代表 GPU 不再 decode。我们需要的是 **chunk rollout**：每条请求只允许生成有限的新 token，评分确认后才能继续。前两种能力都不能单独保证第三种行为。

KAT 的官方代码每轮把存活请求延长至多一个 chunk，再用两个带 KV 的 no-grad 模型评分新位置。vLLM 侧提交 `prompt_ids + generated_ids`，不应由此声称它保留了同一个 native request 或不发生 prefill；teacher/student 评分侧则显式保留 cache。最后将线上停止与完整 prefix 的同一个 `find_truncation` 结果比较，发现不一致就失败。

它使用 student top-k support 上的稀疏 divergence，可选择 tail bucket；这不是我们的全词表 $a,b$。规则是滑动窗口 KL 连续偏低时终止：窗口 64、跳过起始位置、连续窗口数、FIFO 分位数、warmup 等共同决定阈值。我们的 $R=\sum(a-b)_+$ 检测累计期望异常偏高，不能把两种信号互换，也不能继承其性能或准确率。

可借鉴的是：同一个纯停止函数、冻结一个生成阶段的模型/阈值、增量状态、保留教师评分结果、在线/离线决策等价测试。不能直接照搬其 top-k 近似、阈值或双模型前向成本。

## 暂停、取消与内存释放

vLLM `keep` 冻结请求队列；是否保留 KV 由 cache 控制决定。`abort` 返回 partial 后结束当前请求；`wait` 等待在途请求结束。最新上游还明确了 pause 期间 admission 的行为，本地 0.28 文档写法不同，因此本项目继续依赖自己的提交闸门和 drain 确认，不能只靠 engine pause。

SGLang `in_place` 保留 running batch 等 scheduler 状态。`retract` 先处理 overlap 的在途结果，再回收或重新排队请求；PD transfer、decode offload 等路径有额外限制。AReaL 的两阶段 pause 解释了一个容易忽略的区别：tokenizer 侧 abort/drain 完成，不代表 scheduler 已进入可 offload 状态。

vLLM level-1 sleep 卸载权重并丢弃 KV；level-2 还丢弃可重建参数。请求可以保留，但 wake 后需要重建 KV。prefix cache 也不是持久 checkpoint；参数变更后必须失效或使用权重版本隔离，跨版本继续使用旧 KV 会改变条件分布。

因此每个 signal checkpoint 不应调用 sleep 或重新向 HQ 申请 GPU。signal stop 是请求级终止；GPU 交接是整个执行阶段的 drain、缓存释放和模型切换。

本机 `pause_generation(keep)` 探针验证的是只有一条请求时的全引擎暂停，不是某条请求独立让出执行权。多请求线上方案仍需实现 request-boundary chunk transport，或验证引擎确有 per-request yield；不能把全局 pause 套到每条轨迹，令短请求跟着长请求等待。

## Partial rollout 与 streaming 的一致性

slime 的 streaming accumulator 同时处理累计与增量输出，校验 reported token length，避免重复追加。每次 partial 已接收的 token、logprob 即刻进入样本，取消 HTTP 流后仍可保留已接收部分。但是 top-p support 和 routed-expert replay 等元数据可能只在终态返回，直接取消连接可能丢失这些材料。仅保留 token 的流式消费者不够支撑完整行为分布重建。

AReaL/slime 允许一条轨迹跨多个模型版本，记录 token behavior version 并控制 staleness。这是异步训练算法选择，不是我们应默认引入的基础设施行为。首版 prefix budget 在一次轨迹内冻结 actor/teacher 和 sampling contract；跨版本 chunk 必须拒绝或显式开启另一套经过验证的算法语义。

## 如何比较调度方案

候选 chunk 256/512/1024 的优劣不能只看原始 decode TPS。至少同时报告：有效保留 token/s、生成但丢弃的 token 比例、scorer 排队及执行时间、prefix 重算 token 数、KV 峰值和 stop-to-release 延迟。在每请求至多一个未评分 chunk、无预取、信号逐位置可重放的条件下，首次越界后的生成浪费最多是该 chunk 剩余位置；它不等于停止延迟的墙钟上界，排队和评分仍会增加等待。

共驻方案减少全词表跨卡传输，但 generation decode 与 scoring prefill 会争用同一 GPU；另开 CUDA stream 不保证并发提速。首轮应比较受控交替和批量增量评分，再决定是否需要独立 scorer GPU。独立服务必须限制未评分 token/KV 总量，否则 student 持续 decode、scorer 越积越慢，会同时浪费生成并耗尽 KV。调度单位应是新增 token 和活跃 KV，不应仅按“请求数相同”做均衡。

## 原生 verl teacher 服务是否已经解决在线评分

核对固定版本的 [teacher manager](https://github.com/volcengine/verl/blob/22a8903ae6e661adc19ea9f8af2b9397eb5773c9/verl/experimental/teacher_loop/teacher_manager.py) 与本地 [AsyncTeacherLLMServerManager](../../../../../verl/experimental/teacher_loop/teacher_manager.py)：teacher 确实可以使用独立资源池和常驻推理服务。客户端把已经生成的 `sequence_ids` 作为 prompt，设置 `max_tokens=1`、`prompt_logprobs=0/K`，取回原序列的实际 token 或 top-k 概率；额外生成的一个 token 不是 teacher continuation 监督。

本地 agent loop 在获得该条完整 rollout 并执行 score 后调用 `_compute_teacher_logprobs`。不同样本的生成与 teacher 请求可以异步交叠，但单条轨迹内部没有“每个 chunk 先等 teacher 再决定续写”的门。当前 `shared_sync` 则明确在整个 rollout batch 完成后，用同一八卡 teacher worker 评分、卸载，再进入 actor 更新。前者是独立服务模式，后者是复用 GPU 的阶段模式；不能把“原生 verl”概括为固定留一张 teacher 卡，也不能把其 prompt logprobs 接口当成精确全词表 H 或 R 接口。

## 请求级动态停止：现成接口比全局 pause 更合适

### Flash-OPD 已覆盖什么，新的实验还缺什么

2026-11-30 补读 Flash-OPD 固定 commit `aa3252e33512` 的 [trainer](https://github.com/Onedean/Flash-OPD/blob/aa3252e3351265c639b442d103a01acbe4c7406a/verl/verl/trainer/ppo/ray_trainer.py)、[ICT 控制器](https://github.com/Onedean/Flash-OPD/blob/aa3252e3351265c639b442d103a01acbe4c7406a/verl/verl/utils/ict.py)和 [ICT loop](https://github.com/Onedean/Flash-OPD/blob/aa3252e3351265c639b442d103a01acbe4c7406a/verl/verl/utils/ict_loop.py)。源码已有共享 GPU、生成/评分交替、`hold_awake`、检查输出复用和按剩余事件预算预测下一检查位置；首次越界在已验证 chunk 内精确定位，因此预测参数只影响执行成本。控制器默认 allowance200、首检 128、rho0.7、窗口 128、最小步长 16、最大长度 12288；这些是该 commit 的默认值，不等于论文全部实验设置。

`reuse_verify` 直接复用每轮验证结果，源码注释记录 G1 曾有 152.9 秒 step 中 17.7 秒用于重复计算；这是作者代码中的观测，未在本机复现。`ict_overlap_only` 减少返回 payload，`ict_token_budget` 约束词表计算内存。因此“少传 logits、复用验证输出、动态检查”都已有先例，不能单独包装成新贡献。

KAT 固定 commit `db5486626696` 的 [停止实现](https://github.com/xhran2010/KAT/blob/db5486626696bec49a51ed971cb9a27338f7c75f/distillation/kl_truncation.py)与 [online rollout](https://github.com/xhran2010/KAT/blob/db5486626696bec49a51ed971cb9a27338f7c75f/distillation/online_rollout.py)已有持续低 KL 窗口、阈值更新和增量 cache。它的停止目标与累计高异常预算不同，比较时应保留各自原始语义，不能只替换一个指标后称为完整复现。

当前更具体的空缺是：**停止改变活跃 batch 后，评分历史重放与最长剩余 decode 链怎样影响达到目标质量的时间？** 本机实验已观察到这种反作用，但尚未证明既有系统都缺少相应机制。可借鉴 [Sarathi-Serve](https://arxiv.org/abs/2403.02310) 的 chunked prefill/组批、[DistServe](https://arxiv.org/abs/2401.09670) 的阶段资源与通信成本建模；它们主要优化服务延迟/吞吐，我们还需计入 reuse 更新、版本同步与质量。新方案应与 Flash 原始控制器、KAT 及固定等长度对照，而不是只与未优化 replay 比较。

### 本机 vLLM 的续写合同

本机 vLLM 0.28 的 `AsyncLLM.generate` 已接受 `AsyncGenerator[StreamingInput]`。每个输入更新设置自己的 `max_tokens=C`；本段结束而输入流尚未关闭时，scheduler 将该请求放入 `WAITING_FOR_STREAMING_REQ`，保留 session，其他请求仍可推进。协调器只有在 scorer 允许后才 yield 下一次输入；停止则关闭输入流或取消该请求。这使评分背压发生在请求边界，不需要每段暂停整个引擎。

这一接口有一个关键语义：本机 `_update_request_as_session` 只保留已经前向的输出 token，丢弃上一段最后一个已采样、尚未前向的 token。纯续写不能简单发送空 prompt；对本次非 speculative 探针，需要把该尾 token 作为下个 `StreamingInput` 的输入补回，业务轨迹中仍只记一次。Prompt logprob、输出片段边界和 EOS 都必须按真实坐标校验，不能让这个输入 token 变成新 prompt 的监督屏蔽位置。上游 [streaming scheduler 测试](https://github.com/vllm-project/vllm/blob/740a766278f811ef56277e7fb49e080c48060f09/tests/v1/streaming_input/test_scheduler_streaming.py) 覆盖等待、续接与关闭；它不是本项目 full-vocab signal 的集成测试。

前端 `apply_streaming_update` 另有 TODO：返回的 prompt 元数据只追加新输入，没有把中间生成历史补进来；输入 token list 还可能被追加修改。Adapter 应传入列表副本，保存自己的不可变完整轨迹，不使用返回 prompt 元数据反推真实模型上下文。输入流关闭也可能再发一个无新增 token 的终态通知，应按 offset 去重而不是每个 `finish_reason=length` 都记成新 chunk。探针分别揭示了这些合同差异，不应把最初过强的元数据断言失败解释成模型续写失败。

SGLang 的 [StreamingSession](https://github.com/sgl-project/sglang/blob/0adbc2076732ed2c3dc7cdc476c431da26292b4d/python/sglang/srt/session/streaming_session.py) 由 session slot 持有 KV 和 tree lock，每一轮借用；正常长度结束后把 KV 停放到 slot，下一轮继承。其 [继承/取消测试](https://github.com/sgl-project/sglang/blob/0adbc2076732ed2c3dc7cdc476c431da26292b4d/python/sglang/test/kits/streaming_session_kit.py) 允许末 token 尚未前向导致缓存长度差 1，abort 可能回到上一个成功 turn。不能用“session”一词推断所有停止方式都保留当前 partial。当前主训练后端是 vLLM，因此先验证已有 resumable 接口，不为这一能力整体切换引擎。

若只在流式消费端检测后发 abort，引擎会在评分期间继续生成，浪费量没有 C 的上界；它适合尽快终止，不适合严格限定每轮未评分 token。通过 logits processor 强行输出 EOS 则改变采样分布和终止语义，不能作为 signal stop 的默认实现。若未来在 worker 内同时拥有 p/q，可返回请求级停止标志，但应放在 sampler/调度边界，避免 Python processor 内发远程 teacher RPC、逐步 host 同步或影响整个 continuous batch。

本地 `vLLMHttpServer.generate` 目前只向调用方返回最终 TokenOutput；其 `session_id` 用于 DP affinity，不等于上述 resumable KV session。接入应在已有 server/client 添加明确的 chunk session 操作，复用 admission、版本和取消逻辑，而不是让 agent loop 访问 scheduler 私有对象。现有 `abort_request` 默认会清 prefix cache；正常 signal 终止不应借此清除其他请求的可复用缓存。

建议只增加一个明确的异步 chunk session 合同：打开时绑定轨迹、版本和采样契约，`next(C)` 返回新增 token/logprob 与 `[start,end)`，`close(reason)` 结束请求并等待确认；具体使用 streaming input 还是 prefix-cache 请求由 vLLM adapter 实现，不引入通用引擎插件框架。一次只允许一个 `next` 在途；scorer `score_to(end)` 必须恰好返回尚未评分的 pre-action 状态，重复/缺口在预算累加前失败。超时、取消和显存不足进入清理路径，不把半条统计标为完整。

状态对齐必须单独验收：teacher 的 prompt prefill 末状态预测第一个 response token；新增 chunk 的最后一个 token 尚未 forward，不能把“读完 y_i 的分布”拿来给 y_i 评分。Scorer 可保留一个 pending token，将前一段末 token 与本段前 C−1 个 token 一起 forward，得到恰好 C 个 pre-action 状态。既有 KAT 也显式保存这种 pending/cache 状态。R 的本位置增量可在动作前定义，但 chunk 实现通常在 C 个动作都生成后才获得它；越界 token 仍从训练 prefix 排除，不能声称已经避免生成该 token。

阶段内不更新 actor 权重、不改变采样配置，固定 teacher；reuse16 固定同一份 retained mask。所有 session 完成后才把有效 hidden、response 和 mask 提交给现有训练接口；需按 retained prefix 真正裁短输入，单纯将 suffix loss 置零不能省掉 dense backbone。全截断样本与全局零有效 token 要有明确跳过/归一化行为，不能直接沿用“每卡至少一个有效位置”的假设。

SwanLab 可分 `prefix/signal`（a、b、rho、R/P 终值）、`prefix/stopping`（retained length、触发率、越界后浪费、EOS/cap/signal 分布）、`perf/chunk`（有效 token/s、score queue/service、checkpoint wait、recompute tokens）、`health/chunk`（offset/版本错误、非有限、取消未确认）；模型/采样版本放 config，本地逐位置 Parquet 支持复算。GPU util 采用按角色/阶段采样的活跃率与显存峰值，结合 profiler 时间线区分等待 scorer、decode 长尾、传输和真正算子占用，不能把 nvidia-smi 的高 util 当作无 bubble。

## 对照过去的 profile，如何选择一张 teacher 卡

过去[四卡离线评分 profile](../../infra/performance/full-vocab/training.md)中，同一 Qwen3-1.7B/4B 真实输入，四卡串行中位 98.67 s、2+2 并行 101.27 s；优化后的 1.7B/8B 对照为 75.78/92.66 s。它说明分卡流水不是免费收益，但测的是完整轨迹评分及模型切换，不是在线 chunk，不可据此否定常驻 teacher。

此次从停止训练的本地 `metrics.jsonl` 重算两个 seed 各自最后五个完整 outer；cap32k、batch64、reuse16，每 inner 都有 256+64 固定银行读出。各列为独立中位数，不能直接相加。

| 阶段                      | seed42（update256–320） | seed43（update144–208） |
| ------------------------- | ----------------------: | ----------------------: |
| Rollout pipeline          |                479.45 s |                210.62 s |
| Teacher transfer          |                  0.87 s |                  0.91 s |
| Teacher backbone forward  |                  2.10 s |                  2.08 s |
| Actor 阶段，含 inner 读出 |                277.77 s |                280.98 s |
| 每 outer 的 16 次读出合计 |                126.34 s |                126.78 s |
| 完整 outer                |                775.59 s |                497.25 s |

`update_actor` 的计时包住每次更新后的 readout，不能再把 126 s 加到 281 s。Teacher forward 不含后续 actor 内的 teacher head 投影，不能当作全部 teacher 成本。两个 seed 的 rollout 差异没有固定响应与调度的配对对照，不由此归因为某一个补丁。原始取数和中位数在 `runs/prefix-budget-infra-gpu-20261129/recent-stage-profile.json`。

对于完整 rollout 后的观察模式，专卡只为隐藏约 3 s 的 teacher 准备收益有限。对于真正在线停止，teacher 必须在生成期间可用；7 student + 1 scorer 应与共享八卡直接比较，不能从串行 profile 推断专卡获胜。后续[八卡实测](../../experiments/rollout-policy/gpu-scheduling.md)支持先采用共享八卡基线：分卡的收集收益未必覆盖少卡 reuse 和恢复成本。分卡对照仍应区分**生成阶段 7+1、更新阶段恢复八卡 actor**与永久七卡 actor。当前 full-batch64 的 DP 分片不能直接整除七，固定池配置也不能自动完成这种阶段借卡；需要明确的 phase barrier：所有生成/评分 session 结束、持久产物完成、teacher 卸载、KV 释放，再唤醒八卡 actor。池/进程可以持久化，GPU 内存归属按阶段变化；不应重建 FSDP process group。

一张 teacher 卡的首要限制可能是 KV 而非权重。当前 4B teacher 的 BF16 KV 约 144 KiB/context token；64 条同时到 16k 已约 144 GiB，尚未包含 prompt。16 条到 20k 约 45 GiB；若同时保留独立 student scorer 的 KV，还要再加约 35 GiB。必须按全局活跃 KV 预算限制 admission，不能让七张 student 卡各自无限开请求后再堆到唯一 scorer。停留待评分的 session 也占 KV，低 util 不等于可继续加并发。

若生成吞吐恰好按 GPU 数线性缩放，8→7 的同工作量生成墙钟增加约 14.3%；这只是容量估算，不是当前长尾请求的实测。忽略新增评分成本时，至少要省掉 12.5% 的生成工作量才抵消少一张生成卡；计入 chunk scoring、通信和重算后，需要更多。用 `T_new≈T_gen×(8/7)×保留生成工作比例+新增关键路径成本` 作为初步账本，并实际测量 teacher 的 token 服务率是否超过生成侧到达率。最终收益还包含后缀减少对 reuse16 的训练节省，以及固定 bank readout 不受训练 prefix 截断影响的成本；不能只看截断率就宣布加速。

H、varentropy、实际 token 的 e/P 只需要 teacher；R 还需要完整 behavior p。只给专卡一个 teacher 和 student action logprob 不够。两种真实实现是：（1）专卡再放冻结 student scorer，按相同轨迹增量 forward，代价是多一份权重/前向/KV，且仍需验证 behavior；（2）生成端返回新 token 对应的 student hidden 和真实采样变换元数据，在 scorer 端复用冻结 student head 与 teacher head 归约。第二种更省重复 backbone，但需要显式 worker 接口和版本校验，现有 debug logits 不是这个接口。

不要传完整 p logits：词表 151936 的 FP32 每位置约 0.58 MiB；2048 维 BF16 student hidden 每位置仅 4 KiB，前者约为后者 148 倍。Hidden 方案仍必须验证投影精度、mask、temperature、top-p/top-k 与生成端一致；action logprob 接近不能单独证明完整分布一致。共驻双模型、两 head 在本地归约是另一个真实备选，它消除传输，但 teacher 逐 token decode 与 chunk prefill 的效率不同，应与 7+1 比有效保留 token/s，而不先宣布其全局最优。

评分 forward 的模型 KV 与训练标签缓存也要分开：前者在增量评分时驻 GPU，只服务当前生成 session；后者把保留位置的 teacher hidden 发布到已有 TQ/CPU，供之后 reuse16 使用。八字段统计只有几十字节/位置，不能替代 full-vocab loss 所需的 teacher hidden。应复用同一次 teacher forward 同时产出两者；预算越界后的 hidden 可释放，保留部分必须在阶段切换前发布完成。否则在线 scorer 虽然做了前向，训练前又完整重跑 teacher，就失去了应有的复用收益。

## 本机证据与限制

本机单卡 Qwen3-1.7B、128 个新 token、EAGER、seed42 的初次探针：keep pause 约 33 ms；level-1 sleep 约 2.235 s、wake 约 0.186 s。完整请求 baseline 约 1.93 s、sleep 请求约 4.14 s。baseline 包含首轮开销，这些不是稳态吞吐比较，也不是 P95。已接收 prefix 和最终 128-token 长度保持完整；同 seed 与 baseline 的完整输出不同，不能据此归因于暂停或承诺逐 token replay。

增加同 request ID 的重复 baseline 后，重复 baseline、keep、sleep 均在位置 123 首次偏离首次 baseline；三者与首次 baseline 的相同长度前缀一致。sleep/wake 合计约 2.31 s，完整请求约 4.00 s，keep 请求约 1.67 s。该对照排除了“只要与首轮输出不同就认定 pause 破坏 RNG”的推断，但尚未建立所有批次形状下的确定性。

进一步用本机 vLLM 0.28 的 resumable streaming input 验证请求级等待：Qwen3-1.7B、greedy、EAGER，session 在 32-token 边界等待时，另一个请求独立完成 96 tokens，耗时约 1.27 s；等待请求随后续写至 64 tokens，32+32 拼接与单次 64-token 输出逐 token 一致。已补回未前向尾 token，关闭流的终态按 offset 去重。返回 prompt 元数据确实只含输入部分，不是完整模型上下文。入口 `probe_chunk_session.py` (`ff7b2ecd0:examples/mirroropd/benchmarks/full_vocab/probe_chunk_session.py`)，结果 `runs/prefix-budget-infra-gpu-20261129/session-04/results.json`。这是请求级 checkpoint 可行性的单卡小验证，不含真实 teacher、随机采样一致性、KV 峰值/命中率测量或八卡吞吐验收。

可复算入口为 `probe_chunk_lifecycle.py` (`ff7b2ecd0:examples/mirroropd/benchmarks/full_vocab/probe_chunk_lifecycle.py`)，原始结果在仓库 `runs/prefix-budget-infra-gpu-20261129/`。实际 GPU 执行通过 HQ 与 guardian；请求 pause 不触发 guardian，占卡只在作业结束并清理自有进程后恢复。
