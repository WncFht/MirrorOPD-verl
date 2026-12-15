# Prefix 执行：代码归属与接入状态

本页用于定位 prefix 统计、动态停止和 GPU 调度的实际代码，区分生产调用链与独立实验。实验材料统一从[证据导航](../../../infra/performance/prefix-execution.md)进入，统计数学与字段以 [prefix-statistics](../../../infra/architecture/prefix-statistics.md) 为准，未来架构与迁移顺序见[资源边界提案](../../../../.agents/notes/proposed/architecture/2026-11-29-Signal停止与Chunk资源边界.md)。核对日期为 2026-11-30；源码存在、被生产入口调用、实际作业采用该源码是三个不同状态。

## 当前有两条执行链

```mermaid
flowchart TB
    subgraph CURRENT["当前训练主线"]
        T["PPOTrainer / TQ"] --> R["完整 response rollout"]
        R --> Q["SharedTeacherScorer<br/>完整序列 teacher hidden"]
        Q --> S{"training_prefix_budget<br/>是否配置？"}
        S -->|否| W["TrainingWorker / FSDPEngine<br/>完整 response reuse 更新"]
        S -->|是| V["只读 student forward + 配对 GPU 归约<br/>每 outer 固定一次 prefix 长度"]
        V --> C["训练 view 裁短输入、mask 与 hidden<br/>沿用原 optimizer / reuse / heldout"]
        C --> W
        W --> K["可选 prefix_statistics<br/>复用训练 head logits 捕获统计"]
        K --> O["Observation + Parquet<br/>SwanLab 选择适配器"]
    end
    subgraph LAB["独立八卡实验"]
        P["显式 plan / run.py"] --> L["worker.Laboratory<br/>vLLM session + HF scorer"]
        L --> D["Scorer GPU PrefixBudgetState<br/>driver 控制续写与释放"]
        D --> A["actor.py：LR0 生命周期<br/>prefix_training.py：冻结批训练"]
    end
    N["verl 中的 paired statistics kernel"] -.-> K
    N -.-> L
    B["PrefixBudgetState<br/>实验 Scorer 与训练 mask 共用"]
```

**读图说明。** 主线支持完整生成后的训练 prefix 裁剪，在线生成编排仍属于独立实验。`prefix_statistics=true` 仅控制观测；`training_prefix_budget` 才选择训练 prefix。二者及实验 scorer 共用配对统计 primitive，训练选择与实验停止共用 `PrefixBudgetState`。完整 rollout 和 teacher 打分已经发生，裁剪长度不能解释为生成时间节省。

## 完整生成后的训练 prefix

在 `distillation.distillation_loss.full_vocab` 中设置 `training_prefix_budget: 128`，即可启用单预算选择；默认 `null` 保留完整训练。128 是实验候选，不是推荐最优阈值。该路径要求原生同 token 坐标、precompute 或 precompute_fused、无 termination coarsening、future=none、无 prefix weighting，且为 FSDP、无 sequence parallelism、单轮文本、temperature=1、top_p=1、无 top-k 的 teacher-only reverse KL。

每个新 outer 先完整生成，再由已有 shared teacher 输出完整 teacher hidden。trainer 通过现有 `score_full_vocab` RPC 做一次更新前 student forward，在包裹的 head callback 内调用 `prefix_selection.select_training_prefix`：分块投影和 GPU 配对归约得到 $a_i-b_i$，公共预算状态以 FP64 累计 $R_t=\sum_i(a_i-b_i)_+$，保留首次严格超过预算之前的位置，越界 token 排除，等于预算的位置允许保留。选出的长度作为 TQ 的独立标量字段保存，整个 reuse 周期固定，下一 outer 才重新选择。

`training_prefix_view` 在训练 token 归一化和动态 microbatch 拆分之前裁短输入、position IDs、response 和 mask；`HiddenBatchIO` 按相同预测位置裁短当前 microbatch 的冻结 hidden。原始 TQ 轨迹与完整 teacher payload 不覆盖，heldout 不携带训练长度字段。允许单条轨迹保留零 token；全局零有效 token 的 optimizer batch 在 AdamW 更新前报错，不补一个 token、不伪造 EOS。训练 normalization 按保留 token 计算，原生 optimizer、reuse 和每更新 readout 路径保持一致。

该方案每 outer 增加一次只读 student forward 与配对投影，换取后续 reuse 更新中的后缀 forward/backward 和 head-loss 计算节省；净收益需要真实测量。teacher 的完整打分、原始 hidden 存储和 TQ 读取成本仍在，不能以 retained fraction 直接推算总时长加速。

配对分布目前声明为 `current_pre_update_recomputed`，`behavior_verified=false`。同一更新前权重不等于已验证与 vLLM 的数值采样分布相同，因此此候选尚不能直接声称满足真实 behavior 分布下的精确预算保证。Qwen3 专用的 `vllm_aligned` 不适用于基于 Qwen2 的 R1/JustRL pair，应沿用该 pair 支持的原生 forward。

每个 outer 的 `prefix-selections/outer-*.json` 保存样本 key、生成和保留长度、累计成本、更新前 optimizer step、规则及分布声明。`distill/prefix_selection/*` 汇报预算、保留 token 比例、长度中位数、截断/空 prefix 比例、成本与 behavior 核验状态；`perf/timing/prefix_selection_seconds` 单列选择开销。它们是每 outer 的选择事实，不是每次 reuse 重新计算的停止点。原始 `prefix_statistics` 仍可独立启用，且在裁剪训练时只观察实际训练 view。

这条路径提供了未来 chunk rollout 可复用的预算扫描合同，尚未把 teacher 在线评分、KV cache、续写和取消接入正式生成循环。

## Teacher excess 软权重：保持完整上下文

设置 `distillation.distillation_loss.full_vocab.teacher_excess_budget: 512`，启用严格历史累计的指数权重。`teacher_excess_signal: p` 使用实际 token 的 teacher excess；`r` 使用 `max(E_rollout u−E_teacher u,0)`。budget 默认 `null`，保留原行为。仅支持 shared-sync FSDP/SP1、原生坐标纯全词表 RKL、precompute/precompute_fused 和原 token-mean 聚合；禁止与 hard prefix、其他 prefix 权重、future 或 termination coarsening 混用。归一化通过 `prefix_normalization` 独立选择，默认 `none` 保持历史目标。

P 在已有 teacher forward 的 head callback 内计算，不需要 student backbone；利用 `−log q(y)−H(q)=E_q z−z_y` 和两阶段 tiled reduction 避免物化完整概率。R 需要两个分布，因此在 `_update_actor` 的任何 optimizer update 之前增加一次只读 student forward，读取已有 teacher hidden，通过已有 paired Triton reduction 求词表内 signed expected delta，再取正。两侧 head 均按 token chunk 投影，缓存为 O(tokens) 的统计量和权重，不保存整批词表 logits，不在 reuse 中再次投影。

R 当前只接受单一 current 模型、full sampling、T1、top-p1、无 top-k/min-p 截断、无 repetition penalty、single-turn 和单个 in-flight batch；保留历史 native/vLLM-aligned forward，并使用同一非法 token mask。Qwen 使用 aligned；JustRL Qwen2 仅支持 native，其 R 是重算分布的近似，不是精确 vLLM 行为期望。native 配置显式警告，每批记录实际 forward implementation。未支持的采样变换必须拒绝，不能静默用原始 student 分布。每批记录重算 action logprob 与原 rollout 的 MAE/max；它是数值差异诊断，不能验证完整分布，记录仍明确标记 `behavior_verified: false`。`begin_rkl_readout/end_rkl_readout` 保留原 optimizer 和 RNG 状态，评分失败阻止后续更新。该接口不声称跨实现概率逐位完全相等。

两条路径都按回答边界进行 FP64 exclusive scan，先右移累计量，再指数并保存 detached FP32 `teacher_excess_weights`。当前 token 不降低自身权重，不设 floor、不改写已冻结的原始权重；P 的无穷成本使后续位置归零，避免 `inf−inf`。R 的不兼容概率支持直接失败。权重经既有 TQ key/partition 传输，完整 response 和原 loss mask 保留；synthetic padding 不贡献损失。训练统一将它传给 `PackedReduction.state_weights`，只加权原 RKL 分子与梯度一次，默认分母仍为原有效 token 数。heldout 不请求或消费这些权重。

设置 `prefix_normalization: batch_mean` 时，目标变为 $L=\sum_t w_t\ell_t/\sum_t w_t$，分母覆盖一个 optimizer batch 内所有 DP rank 与 microbatch 的有效 loss 位置。执行时先沿原 token 分母累积梯度，额外累积 detached FP64 的权重总量、有效 token 数与加权 loss 总量；所有 microbatch backward 完成后只做一次小向量 DP all-reduce，以 $N/\sum w$ 缩放梯度，再进入裁剪与 AdamW。无需保存全部 microbatch 计算图、额外模型前向或传输全词表。每次 reuse 都从同一冻结权重计算分母，不做 per-sequence 或 per-microbatch 归一化；观测同时报告原始权重和 normalization factor。零/非有限分母在 optimizer 前失败。该路径仅允许纯 RKL、token-mean，显式拒绝 entropy bonus 与额外 actor KL，以免统一缩放改变辅助目标。

`distillation/teacher_excess/weight`、`weight_p50`、`below_001`、`terminal_p50` 记录训练权重。R 额外将每 outer 的长度、成本、末权重、权重总量和 logprob 误差写入 checkpoint 目录 `excess-weights/`；`timing_s/excess_weight_capture` 单独记录一次性读数成本。CPU 测试覆盖独立公式、先期望后取正、p=q 零成本、严格历史、回答边界、冻结复用、原分母与真实引擎读数到训练的传递；CUDA 验证覆盖现实词表宽度，并记录归约微基准，不能代替端到端 TPS。

完整 rollout 和 backbone 训练仍然存在，权重总量不能推算时间收益或实际梯度缩放倍数。研究定义及 P/R 对照见[信号比较](../../../experiments/reuse-budget/prefix-budget/soft-weight-preview.md#扣背景预期异常-rb512-软权重)。配套 sweep 等待已授权 checkpoint 评测及 guardian 回收确认，再依次运行 CUDA 检查和两个 arm；等待阶段不占 GPU，不重启终端监控，失败阻止下游任务。

## 本轮研究相关的主线改动在哪里

以下按功能归组，表内当前代码均已入库。早期改动范围的工作树快照为 `runs/prefix-critical-path-20261130/infra-audit/source-map.json`：基点 `f35136346`，`verl/` 下 21 个 tracked 文件有修改、16 个文件 untracked。该清单是相对本地 HEAD 的状态与内容 hash，不是作者归属、上游完整 diff 或部署证明；没有把共享工作树所有改动归因给一次实验。

| 功能                | 代码位置                                                                                                                                                                                  | 实际改动与接入边界                                                                                         |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| 配对数值归约        | `verl/trainer/distillation/prefix_statistics.py`、`prefix_statistics_triton.py`                                                                                                           | 新增八字段公共 primitive、块 collector、健康检查及可选融合 RKL；CPU 是测试参考，CUDA 是生产计算路径        |
| 复用已投影 logits   | `full_vocab.py`、`reverse_vocab.py`、`rows.py`、`full_vocab_triton.py`                                                                                                                    | 增加可选 statistics sink；不改 loss/VJP，不为统计重新投影；当前支持有配置限制                              |
| 跨 chunk 预算状态   | `verl/trainer/distillation/prefix_budget.py`                                                                                                                                              | 新增身份、offset、首次越界和累计状态；实验评分、冻结批训练与主线每 outer 选择已复用；在线 rollout 尚未接入 |
| 主线统计接线        | `verl/workers/engine/fsdp/transformer_impl.py`、`verl/workers/engine_workers.py`、`verl/trainer/ppo/v1/trainer_base.py`                                                                   | 可选统计捕获；额外只读选择 RPC 固定训练 prefix，reuse 使用同一 view；分布声明不冒充 behavior 核验          |
| 配置与约束          | `verl/workers/config/distillation.py`、distillation YAML                                                                                                                                  | 默认关闭 `prefix_statistics` 与 `training_prefix_budget`；显式拒绝不支持的分布、目标和执行条件             |
| 训练 prefix view    | `verl/trainer/distillation/prefix_selection.py`、`hidden_io.py`                                                                                                                           | 选择、只读训练 view 与冻结 hidden 的预测位置对齐；原生成数据不覆盖                                         |
| 本地统计产物        | `verl/trainer/evaluation/prefix_statistics.py`                                                                                                                                            | Parquet/manifest 和可合并观测；worker 调用级 scope 拥有 writer；engine 仅发出 detached 紧凑统计            |
| 单 teacher 不确定性 | `verl/trainer/distillation/surprisal.py`、`shared_teacher.py`、`verl/trainer/evaluation/surprisal.py`、engine 的 `_teacher_statistics`                                                    | teacher-only H/方差/NLL，以及 T+1 状态接口；不同于 paired 的 T 个动作前状态                                |
| SwanLab 筛选        | `verl/utils/tracking.py`、`ppo_trainer.yaml` 及四份生成配置                                                                                                                               | 白名单、重命名与按坐标去重；保留完整本地指标，不改训练时间坐标                                             |
| 生成请求分散        | `verl/trainer/ppo/v1/agent_loop_tq.py`                                                                                                                                                    | 分 worker 之前补齐全局 priority，避免确定性请求身份/调度集中；不改变 teacher 调度算法                      |
| RoPE 数值生命周期   | `verl/models/transformers/vllm_aligned.py`、FSDP engine 的 `rebuild_cache` 调用                                                                                                           | 指定实际 accelerator 上重建派生 cache，避免 CPU trig 舍入后搬卡；是执行一致性修复                          |
| Decoder hidden 原型 | `verl/workers/rollout/vllm_rollout/hidden_capture.py`、`decoder_hidden_client.py`                                                                                                         | engine hook、紧凑导出、token 坐标对齐；目前由 benchmark 加载，正式 vLLM server 未接入                      |
| 相邻研究与评测      | `prefix_weighting.py`、`prefix_trace.py`、`conditional.py`、`verl/trainer/evaluation/{offline,standalone,jsonl,math_grading,sample_grading}.py`、`verl/utils/reward_score/math_verify.py` | 加权归一化/诊断、条件支持实验及公共离线评测；属于相邻功能，不应打包成动态停止主线变更                      |

精确文件列表由快照提供，表中只解释职责。已有主线里还包含早于本次实验的 full-vocab、教师生命周期与评估框架；不能把它们的全部代码算作新增贡献。

## 实验代码在哪里，哪里开始混乱

| 实验代码                                           | 当前职责                                                                          | 应保留的边界                                           |
| -------------------------------------------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------ |
| `examples/mirroropd/benchmarks/gpu_scheduling/`    | 放置、cache、decoder、actor 交接、冻结批训练和报告；按独立资源 owner 与 case 拆分 | 验证不同方案，不成为第二个长期 trainer                 |
| `run.py` / `harness/worker.py`                     | driver 只负责启动与逐 case 调用；worker 组合 Decoder/Scorer 并协调阶段            | RPC、组批和单 case 已拆出；新消融复用同一 runtime      |
| `full_vocab/probe_*`、`benchmark_prefix_budget.py` | 单机制、数值与 transport 探针                                                     | 继续保留为有界验收，稳定能力提取后调用公共 API         |
| `profile/`                                         | 原生训练、bubble、token budget、NVML/Nsight 分析                                  | worker 构造已提取到 `benchmarks/common/training.py`    |
| `fusion/`                                          | 双模型生成、原生生命周期与拓扑实验                                                | 保留独立问题；不为 prefix stop 同时维护第二个生成后端  |
| `research/studies/rkl_optimizers/`                 | 历史轨迹分析、reuse 研究、监控与 handoff                                          | 科学分析留研究线，公共评测与通用运行能力回归已有 owner |

整理后的五项边界：

1. **停止逻辑统一。** 公共预算状态已取代 driver Python 累计与训练 mask 的独立扫描；`verify.py`/`critical_report.py` 的独立 NumPy 参考则保留，避免同实现自证正确。浮点累加顺序改变时必须比较停止位置，不能只比较总量。
2. **资源 owner 已拆分。** 原约 900 行的 worker 现在显式组合 `Decoder` 与 `Scorer`：前者持有生成 session，后者持有评分模型、head、KV 与监督。worker 保留跨阶段协调和真实 actor 验收。整类迁入 `verl/` 仍会把实验开关固化到生产。
3. **共享依赖已归位。** NVML 与 worker/loss 构造分别属于 `benchmarks/common/telemetry.py`、`training.py`。收集、actor 和 profile 不再为使用共享工具而导入另一个 CLI；该 factory 仍是 benchmark 的配置，不替代正式 launcher。
4. **schema 分叉。** 主线用不可变 Parquet/manifest，实验用 `generation.json`、`scores.json`、`summary.json`；旧结果必须保留原格式，新生产路径应共用紧凑统计与身份合同，历史产物由其冻结源码读取，当前入口不增加兼容 reader，也不重写历史数据。
5. **能力状态含混。** hidden capture 文件位于主线目录却仅有 benchmark 消费；pooling 仍有停止点漂移；LR0 更新不等于生产训练。当前文档与实验索引明确标注这些边界，后续接入需以真实 caller 和验收为准。

## 当前整理与后续接入的分界

当前已完成代码地图、实验导航，以及 benchmark 的 common 支持、RPC/组批、单 case、Decoder/Scorer 与进程入口拆分，详见[目录合同](../../../../benchmarks/README.md)。新运行冻结拆出的 benchmark 包依赖，历史产物保持原位。预算扫描合同显式标记为 `positive_expected_fp64_v1`；沿用 FP64 累计、首次越界排除的定义，不为边界加 epsilon。GPU 验收证据在性能页更新。结构重构的 GPU 生命周期已单独验收，结果与干净 Git 源码复验见上述性能页；生产性能仍需在正式调用链独立测量。

下一步按[资源边界提案](../../../../.agents/notes/proposed/architecture/2026-11-29-Signal停止与Chunk资源边界.md#最小架构与迁移顺序)逐步收敛：公共契约 → scorer/session adapter → coordinator → 正式在线 rollout 接线。每一步都以固定输入及现有测试验收；模块接入和性能实验分别完成，不能以目录重排宣布生产化。
