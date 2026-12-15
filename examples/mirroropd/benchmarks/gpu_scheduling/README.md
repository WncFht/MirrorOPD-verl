# 八卡 rollout / teacher 放置测量

本工具比较真实 vLLM 生成、HF teacher forward、全词表统计与训练交接。它是独立性能实验，不替换训练主线，也不启动长期训练。

查已有运行与负结果用[实验导航](../../docs/infra/performance/prefix-execution.md)，查主线与实验的调用边界用[代码地图](../../docs/archive/engineering/architecture-snapshots/prefix-execution.md)，未来接入按[资源边界提案](../../.agents/notes/proposed/architecture/2026-11-29-Signal停止与Chunk资源边界.md)进行。本包不是生产 trainer：当前 scorer GPU 和冻结批选择共用 `PrefixBudgetState`，独立 NumPy 参考仅用于数值验收。

公共测量工具 `common/telemetry.py` 负责八张物理设备的 NVML 采样，`run.py`、`harness/actor.py` 与 `studies/prefix_training.py` 直接调用它；不要为使用该工具反向依赖 CLI driver。字段与采样间隔沿用已有产物。它不拥有 GPU 作业，不计算逐进程 allocator 或精确 kernel bubble。

## 模块职责与调用顺序

`harness/` 拥有模型、RPC、KV 和单 case 执行；`analysis/` 只读产物并生成报告；`studies/` 维护实验矩阵与训练交接。顶层保留唯一运行入口和有界观察入口，旧模块路径已删除，不提供 import 或 CLI 别名。报告格式化共用 `common/publication.py`，不再依赖 campaign。

| 模块                                       | 唯一职责                                                        |
| ------------------------------------------ | --------------------------------------------------------------- |
| `run.py`                                   | 显式 plan、进程启动、启动等待、逐 case 调用和退出清理，唯一 CLI |
| `trial.py`                                 | 一个 case 的收集、停止与 actor 交接；不拥有整个 campaign        |
| `rpc.py` / `transport.py`                  | 有超时的控制请求与 launch 身份；不加载模型                      |
| `batching.py`                              | collective-safe 波次、dummy rank 和独立副本队列                 |
| `worker.py`                                | 单 rank 进程入口、阶段 barrier、事件记录和 RPC 分发             |
| `decoder.py`                               | vLLM 引擎、事件循环、请求续传和生成 KV/session                  |
| `scorer.py`                                | 冻结模型/head、评分 KV、配对统计与 teacher 监督                 |
| `actor.py` / `prefix_training.py`          | LR0 生命周期 / 非零 LR 冻结批试验，共用 `common.training`       |
| `*_path.py` / `*_plan.py` / `pairs.py`     | 构造显式对照，不自行启动模型                                    |
| `*_report.py` / `analyze.py` / `report.py` | 读取落盘证据、比较和绘图，不启动训练                            |

`Laboratory` 显式组合 Decoder 与 Scorer，不通过 mixin 或属性转发共享隐式状态。模型驻留与 FSDP collective 的阶段边界仍由 worker 协调；缓存和 head 属于 Scorer，生成 session 属于 Decoder。worker 仅在作为进程入口执行时绑定设备，普通导入不改变 `CUDA_VISIBLE_DEVICES`。

新运行复用 `research/runtime/source.py` 冻结完整 `verl` 与显式项目依赖，子进程从冻结包以 `python -m` 启动，PYTHONPATH 只指向该源码根。源码哈希使用 bundle 相对路径，包含未跟踪依赖；不保留 flat worker/actor 路径或从 checkout 混合导入。旧运行的源码与 JSON 格式不重写。

`prefix_training.py` 是独立的非零学习率冻结 batch 筛选：从明确 case 的完整 `labels/` 和连续 `scores.json` 选择 prefix，真实裁短 response、输入和 teacher hidden，训练 16 次并在独立 prompts 的完整轨迹上读出共同 RKL。支持 `full`、`budget`、`matched_fixed`；预算首次越界位置不保留，零有效行显式拒绝。它核实实际 LR、optimizer applied 和各 rank 权重变化，保存模型与逐阶段 NVML；`--swanlab` 按 train、eval、perf、prefix 分类上传，另在 step0 上传一次 `rollout_frozen/` 的冻结行为信号，具体口径见[训练协议](../../docs/experiments/rollout-policy/gpu-scheduling/training.md#信号与上传口径)。只有 rank0 读取完整评分 JSON、在 GPU 汇总保留位置，再广播长度和少量标量，避免八个 rank 重复解析；失败也广播，避免其余 rank 卡在等待。这些诊断不增加全词表 forward。这个 pilot 没有下一 outer 的权重同步，不能作为生产在线训练或 rollout 加速结论。

`worker.py` 在八张独占 GPU 上组合 decoder 和 scorer，按配置加载 teacher；`trial.py` 控制批次、chunk 与停止，`batching.py` 管评分队列。FSDP teacher 的请求按 rank 分波，空 rank 执行 dummy forward，维持一致的 collective 次数；TP teacher 的各 rank 收到同一批输入，只有 leader 计算联合统计并保存标签。`score_batch_size` 控制 packed prefix 或 padded KV cohort 批次，`score_wait_ms` 给流水线一个有上界的聚合等待窗口。KV cohort 的成员及顺序改变时显式重算，释放一名成员会失效该 cohort；这是正确性优先的测量实现，未使用生产 paged scorer KV。

`training_report.py` 只合并初始条件、prompt 分区、LR 和 seed 相同且确认权重变化的成功结果；更新/readout 时间排除 rollout、冷初始化和同步。`--document --assets --name` 只替换预先放置的同名结果标记，完整条件与解释归[截断训练报告](../../docs/experiments/rollout-policy/gpu-scheduling/training.md)。

`training_handoff.py --plan <explicit-plan.json> --root <new-output>` 是有界的后续交接入口：先核对 plan 列出的 HQ server/job 身份及逐任务 guardian 回收；指定 collection 成功后提交显式训练 arms，全部指定实验终态后准备成功训练快照与历史 checkpoint 的评测。等待阶段不申请 GPU，不取消或重启已有任务。plan 包含 `experiment_receipts`、`collection_receipt`、`training_case`、`student`、`runtime_workflow`、`seeds/arms`、评测请求与 dataset 路径和 Codex `thread`；运行环境须保留现成 SwanLab 凭据。提交意图没有 receipt、部分导出或 server 换代均要求核对，不自动重复提交。评测观察每 20 分钟向指定会话发 hook，排队静默，终态且回收确认后退出；完整的既有评测不重跑。

## 测量边界

- `phased`：生成后 sleep rollout，加载 scorer，评分后卸载；下一 chunk 再 wake。`resident_round`：模型常驻，整轮生成与评分仍有 barrier。`resident_pipeline` / `split_pipeline`：每条请求生成、等待评分、继续生成，其他请求可以前进。
- 每个 case 必须显式给出 `teacher_ranks` 和 `rollout_ranks`，`teacher_count` 与前者长度一致；共享与分卡从角色集合直接读取，不从卡数猜测。计划生成器可以用 `device_roles` 构造常用映射。`teacher_parallel=fsdp` 为默认；`tp` 使用 HF 自动 TP plan，不等同于 FSDP data parallel。TP 宽度需满足模型 attention/head 约束。`replica` 则每卡保留完整 teacher，使用独立队列和组批，不执行跨 rank 评分 barrier；其显存按完整模型而非分片计算。
- `stats_mode=labels` 只准备 teacher hidden，联合统计可在真实 actor forward 计算；其他模式额外重算 student 并计算完整 (H)、方差、(a,b,\delta) 与 RKL。只有后者允许 signal stopping。
- `compute_rkl` 默认开启以保留诊断。collector 路径将 RKL 融合进 paired kernel 的第二轮词表读取，direct 对照保留独立归约。设为 `false` 会省去 RKL 计算，但保留 H、方差、(a,b,\delta)、健康检查和停止边界。`chunk512-budget512-decision-only` 是对应的隔离消融；返回记录中的 `rkl_computed=false` 和 RKL 的 `null` 表示未记录。
- `rkl_impl=separate` 保持 collector 的八列计算不变，但额外执行原来的独立 RKL 归约，用于与默认 `fused` 做匹配对照。driver 将这两个开关的实际默认值写入 resolved plan/config，避免把跨源码版本的结果混作同一实现。
- 停止累计 `max(expected_delta, 0)`，严格越界位置不保留；chunk 中已经生成的剩余 token 单独计为浪费。评分 KV 可以保留；默认 rollout 使用新请求加 prefix cache。`native_session=true` 切换到 StreamingInput 原生等待/续传，handoff 重插最后一个尚未 forward 的 sample token；待评分请求保留 KV，其他请求继续。缓存命中、cohort 变动重算及 session 数量要据实解释；各模式仍须通过同轨迹 GPU 对照验收。
- HF 重算分布未经证明等于真实 vLLM behavior distribution。采样 logprob 差异会保存，`behavior_verified=false`；这些停止实验验证调度成本，不能据此宣称严格 behavior 预算或学习质量保证。Greedy / ignore-EOS 仅用于固定工作量对照。
- 默认结束时 sleep rollout、卸载 scorer，把八卡交回 actor。`handoff=retain` 明确保留它们的显存，用于检验真实 actor 是否还能运行；`handoff=teacher_resident` 只 sleep vLLM、卸载重算用的 student，保留 teacher 分片与 head。结束状态不同的计时不能直接混为同一比较。`reuse_residency=true` 要求前一 case 保留相同 teacher 放置、所有 session/scorer KV 已释放；它跳过 teacher 重新卸载，测量下一 outer 的恢复。这只验证 LR=0 下的资源生命周期，生产更新仍需独立验收 student 权重版本同步。

`offload_policy=cpu_mirror` 是隔离的 frozen-teacher 优化实验：从 CPU 状态保存不可变镜像，卸载时经模块的 `to_empty` / `load_state_dict` 路径恢复镜像，避免重复 D2H；非持久 buffer 也显式恢复。它增加主机内存，只能用于绝不更新的 teacher，不能用于 actor/optimizer；逐位统计与重复恢复验收仍按模型/放置分别保留。默认仍为实际 D2H。另有隔离的 `cpu_alias` 变体，经 FSDP 的 `_apply` 恢复流程直接复用 CPU 镜像存储，避免第二份 CPU 模型的分配与复制；teacher 与镜像均不得写入。`frozen-alias` 独立运行已完成 4B/30B×单卡/八卡、各两次恢复的 GPU 验收：八项统计逐位一致，累计 R 与三个预算的截断均无差异。该证据不替代其他模型、长时间恢复及主机内存验收。

`chunk_policy=budget_rate` 仅预测下一次检查间隔：初始用 `chunk`，后续按最近 `chunk_rate_window` 的正 delta 均值与剩余预算估计长度，乘 `chunk_safety` 后限制在 `chunk_min`–`chunk_max`。实际停止仍检查精确累计 R；预测不决定是否停止，也不提供质量保证。

## 执行与复算

输入 plan 保存 `student`、已经使用 student tokenizer 编码的 `prompts`，以及每个 case 的 teacher、放置、batch、cap、chunk、预算和缓存配置。`make_plan.py` 从冻结输入生成固定工作量消融；正式长序列实验另存明确配置。不得把其他 tokenizer 的特殊 token ID 直接交给 Base 模型。

通过仓库现有 guardian 提交 `python -m examples.mirroropd.benchmarks.gpu_scheduling.run --root <run> --plan <plan>`，申请全部八卡；该入口拒绝无 guardian 的执行。进程有界退出，失败不自动重启。`progress.json` 表示正在开始的 case，`summary.json` 表示该 case 已完成，`exit.json` 表示 driver 结束；GPU 回收须另查 guardian 的 durable receipt，不能由 driver 的 exit 代替。

每次运行冻结实验源码与 SHA256。case 保存 generation、逐 token 紧凑分数、轨迹 hash、评分波次与阶段事件。`config.json` 的 setup 包含冷模型构造；新版本另外记录 activation 时间。修正后的计时在所有 rank 冷构造完成后先同步，再开始 activation；旧版非 teacher rank 的首次 activation 可能混入冷构造等待，不作完整周期排名。冷 setup 不算稳定吞吐，但共同起点的模型恢复成本应计入：优先比较 `activation_plus_collection_seconds`，或在旧版本中单独报告预热 case 的 setup + collection。

`analyze.py --root <run> --output <analysis>` 生成逐卡利用率/显存图、时间加权指标和表格。`phase_measurements` 另记录 driver 各阶段的逐卡利用率、显存和样本覆盖；流水线的请求时间存在重叠，不能相加为总耗时。NVML ≤10% 是低活跃代理，不是精确 kernel bubble；CUDA event elapsed 包含依赖等待，也不是 kernel 时间之和。`--nsys` 创建每物理卡一份 Nsight capture，`kernels.py --root <run>` 计算已同步 case 内 kernel interval union，另分 NCCL、其他 kernel、copy/set 与完全无活动。子阶段按同一 host thread 的 CUDA correlation ID 关联 kernel 与拷贝，取首个至最后一个关联活动的 device 包络，避免异步尾部落出 host 范围；该包络不含首个 device 活动前的 CPU 准备，也不把并发 stream 活动宣称为该阶段独占工作。无关联活动时保留 host 窗口并显式标记。kernel 忙碌也不代表 SM 高效。

设置 `export_labels=true` 可保存同一次 teacher forward 的 hidden，避免交接验收时重跑 teacher。`actor.py` 用真实 TrainingWorker 消费标签，执行前反向、clipping、AdamW 与 offload；LR=0 保持输入策略，默认在完整 reuse block 外层进入一次 engine train_mode，actor/optimizer 只恢复和卸载一次，冻结 head 在 block 内复用；这匹配主线 train_mini_batch 的生命周期。`actor_resident_updates=false`（CLI `--no-resident-updates`）单独测逐次卸载成本。新版本在 actor block 恢复时显式加载冻结 head，将其一次 H2D 计入 staging 并记录 `head_activation_seconds`；早期没有此字段的 pilot 将该成本含在首个预热 update 中。默认交替开关统计，区分首次分配和预热 update，并检查实际 optimizer step 已应用。文件交接为实验 artifact，其成本独立于 actor 计时，不代表生产数据通路。`actor_steps` 默认在原八 rank 进程组调用该验收并复用已卸载的 actor；不为每轮更新重建进程。

`actor_count<8` 要求 resident handoff（`retain` 或 `teacher_resident`）、actor 与 teacher 卡数之和为八，以及 batch 可被 actor 卡数整除。此时在 rollout 卡上启动一个有界 actor 进程组，teacher 保留在其余卡；启动时间另记在 `actor-exit.json`，更新时间在 `actor/summary.json`。比较 7 卡和 8 卡可用 batch56，比较 4、6、8 卡可用 batch48；不同 batch cohort 不直接比较速度。`analyze.py` 汇总预热后统计开关各自的更新时间范围、逐次更新显存与全部八卡利用率，后者包含专用 teacher 卡的空闲。`report.py --cache <run> --actor <run> --analysis <analysis> --output <report>` 汇总已有读数；`--pair-analysis <analysis>` 生成同 pair 的放置对照和 chunk/预算曲线，排除 CPU 镜像等不同交接策略，避免混合柱状图；reuse16 周期估计明确采用 activation+collection+ 一次预热统计开启更新 + 十五次预热统计关闭更新，另加 block 的一次 actor/optimizer 恢复与卸载，不包含首次 actor 构造或未测的生产 weight sync，不能标成已完成的生产 outer 时间。

跨 pair 的对照与优化结果归[调度实验](../../docs/experiments/rollout-policy/gpu-scheduling.md)，原生训练性能记录归[工程性能](../../docs/infra/performance/README.md)。生产主线已有的两轮真实更新和自然生成长尾记录见[训练性能](../../docs/infra/performance/full-vocab/training.md#共享八卡的阶段与生成长尾reuse12026-11-29)。

新运行另存 `device-memory.json`，记录 scorer 进程 PyTorch allocator 的 allocated/reserved 峰值；vLLM 在独立进程，其显存由逐设备 NVML 统计。NVML 峰值受采样间隔影响，两者不能混称或简单相加为同时峰值。

Plan 的 `numa_local=true` 要求分配横跨两个 NUMA 的 CPU，在分配范围内按 NVML affinity 分配本地核，无法满足时失败而不越权绑核。`memory_fraction` 控制 vLLM 池，`cuda_graph=true` 单独启用有限 batch 尺寸的 decode CUDA Graph；其初始化/capture 时间不计入预热吞吐。

`pairs.py --seed-plan <seed> --student <local> --teacher <local> --cap <tokens> --output <plan>` 生成 Flash-OPD pair 的有界调度矩阵，并按各 student 模板重编码同一批问题、检查师生 tokenizer 对齐。G2 的 teacher head 更宽，scorer 显式将 student 分布以零概率扩展到完整 teacher 支持集，保留 teacher 熵与背景；不暗中截到词表交集。该 pair 的 actor 使用现有完整 teacher normalizer 的 RKL 路径，关闭暂不支持异宽 head 的 actor prefix 统计；真实更新仍参加比较，但不将其时间解释为统计采集开启时的成本。四个 pair 的实际结果维护于[跨 pair 实验](../../docs/experiments/rollout-policy/gpu-scheduling.md)。

`campaign.py --manifest <explicit-jobs.json> --document <report.md> --hours 6` 有界观察已提交的 pair。它仅在终态且 guardian 回收已确认后分析完成 case、复制图和数据并更新专用 Markdown 结果区；从不提交、取消或重启 GPU 任务。配对结果的人工解释仍在报告正文维护。

`report.py` 还生成 `reuse-model.json` 与投影图：仅对相同 pair、batch、cap、统计协议和交接终态的无停止工作量拟合阶段加法模型，显式保存 head activation 是否计入。它用于预测 reuse 交叉点，不是不同 reuse 次数的实测吞吐；生产权重同步与数据通路仍需计入。

`illustrate.py` 从指定的已完成 case 生成流程解释图：`stages-g1.png` 分解阶段墙钟，`activity-g1.png` 对齐请求窗口、逐卡 NVML 与显存，`lengths.png` 区分 response cap、生成长度与保留长度。它读取正在运行的 campaign 时只分析已有 `summary.json` 的明确输入，不把未完成结果填为零；最后一条尚未写完整的采样行忽略。请求窗口按并集绘图，pipeline 阶段单列联合墙钟，不累加有重叠的请求耗时。调用示例：

```bash
.venv-tim/bin/python -m examples.mirroropd.benchmarks.gpu_scheduling.analysis.illustrate \
  --root runs/gpu-scheduling-20261129/flash-g1-01 \
  --qwen-case runs/gpu-scheduling-20261129/pilot-05/small-actor8-dynamic-teacher-resident-outer1 \
  --output runs/gpu-scheduling-20261129/process-illustrations
```

这些是指定首轮案例的说明图；首个 forward 可能有冷初始化等待，不能代替重复、预热后的调度排名。图与输入 case、分阶段秒数、逐卡统计和逐轨迹长度一起保存为 `illustrations.json`；解读归[调度报告](../../docs/experiments/rollout-policy/gpu-scheduling.md)。

## 验证关键路径消融

`critical_path.py --seed <pair-plan.json> --root <new-run> --output <new-plan.json>` 从已核验的 pair 输入生成 31 项对照：先保存 16×1024 的实际响应；再用同一冻结响应比较 scorer 八卡/两卡、chunk128/512、独立/融合/关闭 RKL，各两次、反转路径顺序；最后以 batch48、cap2048、chunk512、预算 512 运行三条路径、两次真实生成和各 18 次 actor 更新。冻结评分不提前停止，三个预算的截断由分析器离线比较，避免执行路径改变覆盖范围。真实生成保留组批差异，不能替代冻结数值检查。actor 的 LR=0，测执行成本，不测学习收益。

通过同一 guardian 入口执行新 plan。终态运行 `critical_report.py --root <run> --output <analysis>`，保存逐 case 的八字段误差、预算 128/512/2048 的停止位置差异、NVML 利用率/显存/低活跃 GPU·s、driver 阶段墙钟和 worker stream elapsed。后者含依赖与 collective 等待，不能当作纯计算或与嵌套阶段直接相加。真实 18 次更新周期包含 block staging、预热更新和卸载，排除冷构造、文件交接和生产同步，与之前的热 reuse16 投影口径不同。

`critical_campaign.py --manifest <explicit-jobs.json> --document <report.md> --hours 3` 只观察这批明确提交的作业，终态先验证 guardian 回收再分析、发布专用结果区；它不提交、取消或重启 GPU 作业，到截止时间退出。

生成 hidden 的独立原型入口是 `python -m examples.mirroropd.benchmarks.full_vocab.probe_decode_hidden --model <local-student> --output <new-output> [--graph]`，也必须经 guardian 提交。它通过 vLLM 的 worker extension 捕获真正送进 LM head 的 pre-action hidden，验证变长请求的 action/绝对位置和 StreamingInput 末尾 token 续传，并比较捕获开关的生成时间。容量有界，溢出报错；drain 的 host 传输/重建校验时间单列。目前只支持同步、TP1/PP1、非 speculative 的 vLLM 0.28 V2 runner 路径；没有在训练主线启用，默认路径仍会重算 student；下述 opt-in A/B 路径可省去该 forward。探针重建的是原始 head logits，不能据此宣称任意 sampling transforms 或 HF backbone 已验证一致。

`probe_decode_hidden` 支持 `--head-dtype model|float32` 和 `--temperature`：head 默认 BF16 输出与训练 FP32 投影不自动等价，必须分别检查。`--temperature 1` 保留完整 raw-softmax，greedy 探针仅用于位置和 head 重建。每次开启捕获的 payload 保存 prompts、actions 和绝对位置；来源在引擎初始化前冻结，结束时重新核验 hash。

`python -m examples.mirroropd.benchmarks.full_vocab.probe_captured_score --capture <capture-r0.pt> --teacher <local-teacher> --output <new-output>` 在独立 guardian 分配中，用同一真实轨迹比较 captured decoder hidden 和 HF replay hidden：八字段误差、累计 R、预算截断位置、H2D、student/teacher backbone 与投影归约时间分别落盘。它不将 head 重建正确等同于两种 backbone 一致；greedy 轨迹上的 raw-softmax 指标仍不是 greedy behavior 期望。此探针尚不接入生产传输。

`decoder_path.py --seed <pair-plan.json> --output <new-plan.json> [--pilot]` 生成同步 TP1、FP32 head 契约一致的 hidden 复用 A/B。pilot 为两项预热和四个真实 18-update 周期；完整模式还覆盖两卡 scorer、预算 512、无停止、labels-only 基线和 16k 收集。`decoder_hidden_capture=true` 才启用 extension；每个 case 的 `reuse_decoder_hidden=true` 决定是否省去 scorer student backbone/KV。仅支持固定 chunk 的 resident round；异步流水、speculative、TP/PP 和 sampling transforms 不在该原型契约内。

`transport.py` 为一次 driver/torchrun 启动创建共享认证身份，控制 socket 与 PyTorch Tensor FD 的 resource-sharer 使用同一密钥。hidden 先经 vLLM bytes envelope 导出，再通过本机共享 Tensor 存储转交 scorer；不是 GPU 直连。未知 owner、重复位置、action 错位和容量溢出均失败。所有传输成本必须计入完整收集计时。

终态回收后运行 `decoder_report.py --root <run> --output <analysis>`：检查 capture case 是否意外执行 student backbone，分别保存 driver 墙钟、worker stream elapsed、缓存命中、逐设备显存、NVML 低活跃 GPU·s、实际更新次数、完整周期和轨迹 hash 一致性。图中生成量与保留量并列，避免把不同工作量直接解释为实现提速。`full_vocab/hidden_drift_report.py` 读取 GPU 已计算的八字段及 R，展示同轨迹上的 decoder/HF 数值漂移；它只绘图，不在 CPU 上重算模型或全词表。

`timeline_report.py --root <run> --cases <case> ... --output <analysis>` 将实际 driver 阶段与八卡 NVML 利用率、显存对齐；未标记间隙保持可见，不猜测为 teacher 计算。墙钟跨度包括文件交接间隙，与阶段求和的 cycle 口径不同。`hidden_alignment=batched` 是独立 opt-in 消融，用紧凑 buffer 的批量 gather 代替逐 token Tensor view，仍检查 owner、绝对位置、action 和完整 span；默认 `token_views` 保留基线。

`full_vocab/probe_hidden_transport.py --output <new-output> [--consumer-device 1]` 比较独立进程的 CPU staging/CUDA IPC；默认同卡，指定消费卡时额外将共享 storage 物化到该卡，并记录设备 UUID 和 peer access。源 storage 在消费者同步、校验与释放确认前不可复用；该微测不包含 vLLM 或模型。`full_vocab/probe_pooling_cache.py --model <teacher> --trajectories <frozen-trajectories.json> --output <new-output> [--read-prefix-cache]` 检查原生 causal ALL pooling 在 owner 增减及 chunked prefill 后能否覆盖所需 suffix，并对照同后端冷评分。默认遵循 token pooling 跳过读缓存的行为，显式开关才允许读缓存；命中时返回的 hidden 可以只是 suffix，覆盖不足会记为失败。两者都须经 guardian；后者尚未作为 teacher 后端接入。

`studies.prefix_training --capture-prefix-statistics` 在首次训练更新启用主线 worker 级统计写盘，后续更新关闭。它要求输入 case 的 `generation.json` 保存真实、连续且与训练动作相同的 action logprobs；缺失则失败，不用重算分数冒充 rollout 分数。输出 `prefix-statistics/` 复用 ArtifactStore，保留当前重算分布的 provenance，不因此设置 behavior_verified=true。此开关用于 IO/重放验收，不会开启生产 online rollout。
