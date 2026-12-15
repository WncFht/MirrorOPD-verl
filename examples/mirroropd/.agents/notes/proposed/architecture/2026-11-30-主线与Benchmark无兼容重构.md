# Agent Note: 主线与 Benchmark 无兼容重构

Status: proposed

用户已于 2026-11-30 review 后授权分批实施，并授权重构后停止现有评测、运行基础 GPU 验收。选择是：沿用主线已有执行、数值、产物和资源所有者，收敛 benchmark 的重复实现；一次性更新活动调用方，删除兼容入口。代价是旧命令与旧产物不再由当前代码支持，复算历史结果须使用对应冻结源码。实施状态和验收证据按下文阶段更新；在线多 outer 与动态停止生产闭环仍受独立验收门控。

## 1. 范围、证据与已有决定

走读日期为 2026-11-30，HEAD 为 `f35136346`。判断同时包含工作区已修改与未跟踪源码，不能把全部差异归为本轮修改。审计时 `verl/` 有 21 个已跟踪修改文件及 16 个未跟踪文件；benchmark 有 154 个 Python 文件、约 24.1K 行，其中 64 个文件未跟踪。这是审计快照，实施前必须重新导出完整状态，不能只读 `git diff --stat`。

重点走读范围是 trainer → rollout → teacher → full-vocab objective → engine → worker → update/metrics，以及 benchmark 的入口、子进程、模型驻留、停止、遥测、训练交接和报告。当前发现的主线修改集中在 prefix 统计/归一化、条件目标、hidden 捕获、离线评估和日志选择等处；工作区 diff 不能证明这些修改的作者、部署状态或每个版本的实验归属。

已有文档与本提案的关系：

- [架构入口](../../../../docs/infra/architecture/README.md)、[执行迁移](../../../../docs/archive/engineering/architecture-snapshots/runtime-migration.md)、[Prefix 执行](../../../../docs/archive/engineering/architecture-snapshots/prefix-execution.md)描述当前实现，不把本提案提前写成现状。
- [KL 后端与 VJP 重构](../../implemented/architecture/2026-11-04-KL后端统一执行与VJP重构.md)已实施，继续采用；这里不重做其数值骨架和 engine 拆分。
- [评估与训练执行重构计划](2026-11-04-评估与训练执行重构计划.md)已完成的 coverage、服务生命周期、公共 VJP 等保持有效。本提案细化其余配置、指标和编排清理，并替代其中保留历史 artifact 适配的实施选择。
- [Signal 停止与 Chunk 资源边界](2026-11-29-Signal停止与Chunk资源边界.md)继续拥有在线停止、KV、请求和 GPU 生命周期。本提案拥有跨主线/benchmark 的结构整理，并替代其中“保持旧 CLI、schema 和历史 run 可读”的兼容条款；两者均仍为 proposed。
- [指标架构](../../../../docs/infra/architecture/metrics.md)、[Prefix 统计](../../../../docs/infra/architecture/prefix-statistics.md)、[评估包合同](../../../../../../verl/trainer/evaluation/README.md)是指标和科学口径的来源，不另造一份平行定义。

文件超过十个不是拆分或合并的判据。真正的问题是同一职责由多个模块实现、依赖方向反转、生命周期隐含在工具函数中，或者一个入口同时承担运行、分析和发布。

## 2. 已有什么：直接复用的所有者

| 职责                  | 已有实现                                                                                                                                                                 | 决定                                                                                        |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| 数值执行能力          | [distillation/execution.py](../../../../../../verl/trainer/distillation/execution.py)，已有不可变执行计划和能力校验                                                      | 保留有限策略表；不再引入通用 plan/compiler/registry                                         |
| Full-vocab 数学与反传 | `distillation/{rows,vjp,reduction,results,output}.py`                                                                                                                    | 复用逐行数学、VJP、packed reduction；`FullVocabOutput` 保持 FSDP 可识别的 NamedTuple/pytree |
| 一次更新的事实        | [update_records.py](../../../../../../verl/workers/update_records.py)、[progress.py](../../../../../../verl/trainer/ppo/v1/progress.py)、`workers/utils/loss_context.py` | 保持实际 applied 更新与指标独立；按分子/分母归约，不平均 rank 均值                          |
| 产物与身份            | [ArtifactStore](../../../../../../verl/trainer/evaluation/artifacts.py)                                                                                                  | 沿用有界 Parquet shard、不可变 manifest、身份与校验；不增加第二套完成协议                   |
| Rollout 生命周期      | [service.py](../../../../../../verl/experimental/rollout_policy/service.py)、同包 plan/phases/sessions/collector/lifecycle                                               | 沿用同步、驻留、drain、TQ 发布和副本所有权                                                  |
| Teacher 评分          | 现有 `SharedTeacherScorer`、HiddenBatchIO、readout callback                                                                                                              | 仍由 scorer 管理模型装卸、collective、评分与完成等待                                        |
| 截断状态              | [PrefixBudgetState](../../../../../../verl/trainer/distillation/prefix_budget.py)                                                                                        | 接入活动消费者，取代重复扫描；它目前不等于生产在线停止已接通                                |
| 实验公共能力          | [benchmarks/common](../../../../benchmarks/common/README.md)、`research/core/{io,plotting,statistics}.py`                                                                | 复用训练、遥测、产物、绘图与统计；只抽真实重复函数                                          |
| 冻结运行源码          | [research/runtime/source.py](../../../../research/runtime/source.py)                                                                                                     | 扩展已有冻结能力覆盖 benchmark 所需源码；不用第二套快照框架                                 |
| 评估与进程观察        | 现有 checkpoint launcher、accuracy observer、GPU exit hook                                                                                                               | 保持现有运行入口和 guardian 交接，不再创建队列或后台服务                                    |

七种 full-vocab backend 是有不同内存/计算取舍的真实策略，不属于兼容别名。显式 capability 拒绝、TP/FSDP 拓扑区分、不同实验 transport 也不是兼容层，不应借清理之名删除。

## 3. 目标架构：只补缺失的边界

```mermaid
flowchart TD
    C[实验配置与 CLI] --> L[现有 launcher / 实验编排]
    L --> T[Trainer 与 RolloutService]
    L --> B[Benchmark case runner]
    T --> S[现有 session / collector / teacher scorer]
    B --> D[Decoder 与 Scorer 组合]
    S --> N[公共配对统计与 PrefixBudgetState]
    D --> N
    T --> W[TrainingWorker 与 engine]
    W --> M[现有 distillation 数学与 VJP]
    W --> O[调用级统计 sink]
    O --> A[ArtifactStore]
    W --> U[Observation / UpdateResult / Tracking]
    B --> R[有界遥测与实验产物]
    A --> Q[纯分析与报告]
    R --> Q
```

图中公共停止状态不拥有生成会话；统计 sink 不拥有 optimizer；报告不能反向成为运行时依赖。Benchmark 可以调用主线，主线不能导入 benchmark。现有 rollout policy 层与 vLLM backend 的反向依赖只迁出必要的中性合同，不整体搬动运行时。

### 3.1 主线：计算、更新与持久化分离

当前 `transformer_impl.py` 直接依赖 evaluation 的 prefix writer，涉及路径、来源元数据、writer 懒创建及刷盘；数值路径因此承担实验落盘职责。拟增加一个具体的 worker 级 `prefix_observation.py`，接收 detached 的紧凑逐位置统计，复用现有 Observation 和 ArtifactStore。Engine 只产出数值结果，worker 绑定本次调用的记录上下文并负责 flush/close 与失败传播。

不创建通用 telemetry 子系统，也不缓存完整 batch 的 GPU 结果等待统一写出。统计记录在每个 microbatch 的确定边界发出一次，位于可能被 activation checkpoint 重放的 head 回调之外。首步保留现有传输语义；pinned 异步 D2H 需单独验证 buffer 生命周期、stream/event 和吞吐，不能在结构重构中宣称零开销。

`_prefix_batch_totals` 和 backward 后归一化属于 optimizer-batch 生命周期。用现有 LossContext/PackedReduction 表达累计和 finalize：全部 microbatch 完成后、gradient clipping 前统一缩放，成功、异常和下一次更新均有明确状态边界。不能为拿分母再做一次 forward，不能改变 DP、梯度累积、零 token rank 的数学含义。

已有 capture/readout/train helper 拆分继续沿用，不再为缩短 engine 文件做一次同义搬迁。生产 hidden/pooling 路径是否接入按独立能力验收决定，不能因为文件已经位于 `verl/` 就视为生产支持。

### 3.2 停止：统一数学，保留独立验算

目前存在公共 `PrefixBudgetState`、benchmark `trial.consume` 和 `prefix_training.cut_lengths` 三条扫描路径。活动 GPU replay、训练 mask 与未来 chunk 停止统一调用公共状态；NumPy 参考留在 verify/测试侧，保持独立实现，避免实现和 oracle 同错。

统一的停止含义是累计正期望偏离 `R=sum(relu(a-b))`，仅保留加入该位置后仍满足 `R<=B` 的位置；越界位置不保留，后续不会恢复。实际路径正 excess `P`、加权路径 `G` 和噪声曲线仍是不同诊断量，不混用名称。measure 绑定轨迹、模型版本与采样合同，offset 必须连续。

现有状态使用 FP64 扫描，Python 串行加法和并行 cumsum 在边界附近可能给出不同 cut。验收必须直接比较截断位置与保留成本；新数值合同显式写入新产物版本，不添加任意 epsilon 或悄悄改写旧结果。只有精度、切分不变性与速度都通过，才考虑进一步融合 GPU scan。

当前训练统计是 `current_pre_update_recomputed`、`behavior_verified=False`。不能把更新前重算分布自动标成 rollout behavior；实际温度、top-p/top-k、词表支持集和权重版本均须对应。action logprob 相近不足以证明整个分布相同。Teacher-only 的 T+1 状态与配对的 T 个 action 统计保留各自对齐合同。

### 3.3 Benchmark：按职责组织，不按文件数整理

`gpu_scheduling` 审计时约 6.6K 行/37 个 Python 文件，`profile` 约 5.6K 行/36 个文件；不能通过把函数堆进大文件来解决。拟在现有专题内形成以下依赖方向，所有活动 import/CLI 在同一迁移阶段更新，不留旧路径转发：

| 归属                       | 迁入内容                                                                          | 明确排除                          |
| -------------------------- | --------------------------------------------------------------------------------- | --------------------------------- |
| `gpu_scheduling/` 顶层入口 | `run`、实际 campaign 入口与包说明                                                 | 数学内核、报告辅助函数            |
| `gpu_scheduling/harness/`  | worker、decoder、scorer、RPC、batching、transport、topology、cache 与冻结执行接线 | 科学聚合、绘图、guardian 排队策略 |
| `gpu_scheduling/analysis/` | analyze、各类 report、timeline 和图示                                             | 启动 GPU、加载模型、修改运行状态  |
| `gpu_scheduling/studies/`  | critical/decoder 等具体实验矩阵、case 与训练交接                                  | 再实现通用 trainer 或独立停止器   |
| 现有 `benchmarks/common/`  | 多专题确实共享的测量、训练调用与产物工具                                          | 为每个 topic 强制制造相同模板     |

`trial` 收敛为 case 的执行序列；模型和缓存由 Decoder/Scorer 持有，actor 更新走已有训练调用。`teacher_count=8` 隐含 shared、较少卡隐含 split 的判断改为显式 placement/角色映射。配置分清 workload、placement、scoring、stopping、检查间隔、measurement 和 training；复用已有 typed config/能力校验，未知组合在占卡前报错。

Broker 中 collective wave、空输入和 dummy rank 是组执行正确性的一部分。Replica、TP、FSDP 不共享同一种调度假设，不能为统一接口删掉其语义。Scorer 的分布与支持集复用主线合同，teacher normalizer 不可为对齐 student 词表而错误截断。

报告对 `campaign.canonical_block` 等运行模块的依赖改为最小纯函数共享；重复 interval/union 计算仅在定义相同时合并。NVML 采样空闲、CUDA event 等待和 kernel 覆盖是不同测量，不汇成含义不明的单个 bubble。`full_vocab/probe_hidden_transport` 对另一专题 transport 的直接依赖，按真实共享程度迁到 common 或作为显式 probe 依赖，不整体提升实验包。

`profile`、`fusion`、`full_vocab` 的专题身份保留。先删除跨专题反向依赖与 monkeypatch/runpy 包装，再决定是否确有必要细分目录；不做全仓目录改名。

### 3.4 冻结源码与实验编排

复用 `research/runtime/source.freeze/environment`。现有实现已冻结完整 `verl` 及研究依赖，但尚未复制 benchmark；扩展为调用方显式声明所需源码范围，统一生成可直接 `python -m` 执行的包布局。删除 benchmark 重复 freeze 实现、额外平铺的 `worker.py/actor.py` 和路径别名，所有活动调用者同步更新。

源码根与外部 workspace、模型、数据根继续分开；子进程只能从冻结源码解析项目 import。验收必须包含未跟踪源码、子进程与原工作区隔离，单有 git patch 不算完整冻结。现有冻结函数保持原位即可满足目标，不为命名再加一个 runtime 包。

复用现有进程身份/tagged signal 等必要工具；`research/runtime/resources/occupation` 中专题特定 GPU 默认值和旧占卡逻辑不整体上移。等待 guardian、提交后观察和报告发布交给现有 launcher/tools 的所属边界；本提案不把训练内部调度扩展成外部集群调度。

## 4. 无兼容迁移：明确删除什么

所有删除项都要先列活动消费者，再原子更新；不增加旧格式转换器、弃用 wrapper、别名入口或静默 fallback。旧运行保持原始字节与冻结工具，当前代码遇到旧合同明确拒绝。

| 当前路径/模式                                                 | 拟议唯一合同与删除内容                                                                            |
| ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| `distillation/hidden_io.py` 的 sample/full_vocab 双字段       | 统一 sample 字段；同步 anchor 准备及所有 producer，删除旧字段探测与排除分支                       |
| `prefix_weighting.exact_prefix_weights` 包装                  | 统一显式 mode 的 `prefix_weights`；删除旧函数和支持旧入口的测试                                   |
| `evaluation/reload.py` 的 `source_bank` 别名及缺元数据回退    | 参数只用 `generation_bank`，当前元数据必填；实际 source-history bank 语义不按同名误删             |
| `progress.legacy_metrics` → schema 再转名                     | producer 直接产 canonical 名；逐个核对 role-qualified 指标再删 legacy cases，不直接删整个语义映射 |
| worker 旧 batch totals、缺 position bins 回退                 | 当前合同显式给出必要字段或 capability；缺失报错，不补造统计                                       |
| `VERL_PREFIX_TRACE_DIR`                                       | 显式观测配置和本次调用上下文；删除环境变量暗开关                                                  |
| `profile/summarize_confirmation.py` 的 `fused_candidate` 回退 | 只接受当前测量 schema，删除旧键分支                                                               |
| flat worker/source 别名、runpy 与 worker monkeypatch          | canonical 模块执行和显式实验参数                                                                  |
| vLLM 历史签名/版本兼容路线                                    | 按项目固定的 v0.28 V2 接口；保留当前能力校验，不再探测旧签名                                      |
| full resume 缺 trainer state 后猜进度                         | 完整恢复要求当前元数据；weights-only import 是显式另一操作，无自动降级                            |

`None=未知` 若是当前执行 ABI 的明确事实仍应保留；“不兼容”不能把未知 applied updates 编成 0，也不能把未记录 ESS 变成 coverage。其他尚未列出的兼容分支在 P0 全仓盘点后纳入同一清单，不能声称此表已穷尽整个 verl 的所有历史接口。

## 5. Infra 与未来 Chunk 的硬边界

结构重构的目标是让后续在线停止有唯一接入点，不在本轮结构验收中顺带承诺线上吞吐提升。

- 生成 session 拥有请求、KV、亲和性和版本；scorer 拥有增量评分及 collective；预算状态仅拥有统计累计与停止决定。概念上的 open/next/close 与 score-to 是后续接口要求，尚非当前可用 API。
- generated、scored、retained 分别计数；越界位置排除，已经生成的尾部计入浪费。停止规则和多久检查一次分开，保留无停止、离线裁剪、真正在线停止三种模式。
- 一个请求最多一个未评分 chunk，还要限制全局 in-flight tokens/KV bytes。只把小批停止决定送回控制面，不逐 token `.item()`、不经 RPC 传 full logits。
- 一次 collection 内固定 placement；不每个 chunk load/offload teacher，不临时重建 process group。Actor 仍按原八卡组更新，scorer 决定所有 rank 的 collective 顺序。
- 仅 closed/drained 的完整样本向 trainer/TQ 发布一次；超时、取消与异常均走明确 drain/fail-stop。未确定 writer 所有权时不能直接清空对象宣布成功。
- 零保留 token 的 rank 仍参与 collective；全局为空时跳过 optimizer 并记录 applied=False，不靠 clamp、重采样或伪造 denominator 掩盖问题。
- hidden capture、pooling、CPUAlias/private apply 仍属于实验能力。配对 action、版本、支持集、TP 限制及精度通过后再选择提升；已观察到 cut 偏移的 pooling 路径不能直接替代基准。

性能比较固定 workload、精度与统计合同。当前 trial seed 依赖 slot/offset，改 chunk 会改变随机请求序列；相同工作量的 infra 对比使用 replay，自然采样的端到端质量另报。FP32 head 捕获也不能和 BF16 native head 当成仅调度不同的公平比较。

## 6. 分阶段执行与验收

下列阶段按用户授权执行。每阶段形成可独立审查的变更，不能先改完所有目录再验证。

| 阶段                        | 改动与依赖                                                                   | 完成标准                                                                                                   |
| --------------------------- | ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| P0：锁定基线                | 导出 tracked/untracked 清单、活动消费者、配置与运行源码身份；补全删除表      | 每个拟删入口有调用方去向；已有实现、实验原型、未部署补丁分别标注；保留当前活动任务                         |
| P1：收敛实验执行            | 基于 P0 调整 benchmark 职责、复用 source freeze、删除平铺与 monkeypatch 入口 | 所有新入口可从冻结源码启动；原工作区不可用时仍解析完整依赖；analysis 无 GPU 启动副作用；不存在旧入口转发   |
| P2：收敛停止数学            | 接入 PrefixBudgetState 到 replay/训练 mask，保留独立 oracle                  | 整条/任意 chunk 切分一致；预算相等、首位置越界、零预算、空段、已停止续段、offset/版本错误及非有限值有测试  |
| P3：明确主线所有权          | 迁出 engine writer；显式 optimizer-batch finalize；迁出跨层中性合同          | 重放不重复落盘；异常可清理；统计驻留有界；DP/梯度累积/空 rank 正确；原 objective/VJP 回归通过              |
| P4：清除兼容与规范日志      | 按 P0 清单更新配置、调用者、schema 和恢复路径；依赖相关 P1–P3                | 旧输入明确失败；无双写/适配器；canonical 指标直出；缺更新事实不伪造；旧实验产物未改写                      |
| P5：真实 GPU 验收与文档归位 | 相关阶段通过后，用户授权资源上的固定小实验                                   | CUDA/FSDP2 梯度、applied 更新、checkpoint、遥测与资源回收有证据；当前合同更新架构文档，Note 保留取舍与缺口 |

复用现有测试：`tests/trainer/distillation/test_prefix_budget.py`、prefix statistics/normalization 测试、evaluation artifacts/coverage、`tests/examples/test_benchmark_runtime_on_cpu.py`、prefix training、hidden alignment/transport、训练 handoff 与 exit hook 测试。修改时先确认这些工作区文件已完整纳入交付，不重复写等价测试。

新增验证聚焦缺口：跨 chunk 边界数值 cut、真实 behavior 身份拒绝、checkpoint 重放下恰好一次观测、统计写盘失败、跨 microbatch/DP 归一化、全局空更新和冻结源码隔离。Python 修改逐文件运行 Ruff 与 Ruff-format；同时执行相关测试、依赖方向检查和文档检查。

GPU 验收分别记录阶段 wall time、load/sync/offload、rollout/scoring/update、真实 tokens/s、保留/浪费 token、显存峰值和采样 util；kernel/event/NVML 口径分开报告。结构重构先要求同输入的数值/更新语义等价、无新增模型 forward、无无界缓冲和可解释的开销，再独立评估优化。CPU 测试不能证明八卡 collective、显存或吞吐。

在线多 outer、chunk 闭环与调参训练是后续门控工作，继续受 Signal/Chunk 提案验收条件约束。不能通过把它们删出文档宣布在线停止已经完成。TQ priority 和 accelerator RoPE 等独立正确性修复保持独立审查，避免与目录移动混成一项因果不清的变更。

## 已实施范围与验收边界

本轮实现将资源 owner、数值 primitive 与调用级 IO 分开，保留已有七类 full-vocab 执行策略。它没有把实验 session 变成正式 trainer 的在线 collection，也没有提升 pooling/hidden 私有能力为生产默认。原始差异、未跟踪文件 hash 和评测取消前快照保存在 `runs/infra-refactor-20261130/`；基线提交 `d83c02141` 保存既有 benchmark，后续提交不把原有实验能力全部归为此次新增。

| 阶段 | 当前证据                                                                                                                                          | 尚未覆盖或保留的门控                                                                                                    |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| P0   | 保存 tracked patch、untracked hash、运行身份；旧产物未搬移                                                                                        | 工作区其他研究与文档改动仍保持独立，不以本次提交覆盖                                                                    |
| P1   | `255ebfa53` 收敛 harness/studies/analysis、显式 roles、canonical 子进程；从真实冻结源码完成八卡两 case                                            | 不保证任意外部环境/模型组合；旧 plan 缺 roles 明确拒绝                                                                  |
| P2   | `f14925029` 统一 GPU 状态；13 项预算边界与训练 mask 回归；GPU whole/chunk cut、76 项 CUDA 回归通过                                                | 这是受测输入/切分的数值证据，不声称浮点任意重结合逐位一致；独立 NumPy oracle 继续保留                                   |
| P3   | `b20ec709c` 下沉中性 lifecycle/client；worker scope 拥有写盘；optimizer-batch finalize；联合回归 478 项通过后修复旧合同测试，另 71 项定向回归通过 | 全局空训练 batch 当前仍明确拒绝；后续在线裁剪必须验收 skip/applied=False，不能把该条件当成已支持                        |
| P4   | 删除双字段、exact wrapper、reload 别名、环境 trace 开关与进度旧转名；完整 resume 缺状态即失败；Ruff/format、当前文档检查通过                      | 未穷尽整个上游 verl 的历史接口；清理限于本提案活动链路                                                                  |
| P5   | job101：数值探针、冻结源码八卡 collection、full/budget128 各 2 次非零 LR 更新、全 rank 权重变化和 checkpoint；guardian 均完成回收                 | job102 另验收首次更新的八卡 GPU→Parquet：16 shard、40 条无重复轨迹、81920 token；两步冻结批实验不证明训练质量或生产加速 |

完整实验条件、结果和失败环境记录归 [GPU 验收](../../../../docs/infra/performance/prefix-execution.md#结构重构的基础-gpu-验收)，当前合同归 [Prefix 执行](../../../../docs/archive/engineering/architecture-snapshots/prefix-execution.md) 与 [Prefix 统计](../../../../docs/infra/architecture/prefix-statistics.md)。本 Note 仍为 proposed：未覆盖的全局空更新及后续生产 chunk 验收条件保留，不通过目录整理宣布完成。

## 7. 真实备选、代价与 Review 重点

保留兼容适配可以降低旧工具短期迁移成本，但会维持双字段、双 reader 和隐式回退，不符合本项目当前要求；选择原子迁移活动调用者，历史结果依赖冻结环境复算。

整体把实验 harness 提升到 `verl/` 可以快速共享，却会带入实验模型装载、私有 backend 接口和专题编排。选择只提升通过验收的数值合同、状态和生命周期接线；实验/生产 transport 暂时不同，其共同正确性通过共享 primitive 与独立验算维护。

统一成一个通用 scheduler/workflow 可以表达更多拓扑，但现在已有 trainer、rollout service、scorer 和组执行边界。选择有限策略和具体组合，新增状态只覆盖真实缺口；若后续出现多个无法用相同所有者表达的生产拓扑，再讨论扩展，而非提前设计框架。

本提案建议 review 的核心决定有四项：

1. 接受以现有主线为唯一公共计算和生命周期来源，benchmark 只保留实验编排与测量。
2. 接受删除全部相关兼容入口，旧产物仅由冻结版本读取；P0 再补全消费者清单。
3. 接受先完成结构与数值一致性验收，再将 GPU 性能优化和在线停止逐项接入，避免一次变更同时改变数学、采样、调度和产物合同。
4. 接受只按真实职责拆分 benchmark，保持已有专题名称；不以目录文件数作为架构目标。

上述选择追求的是更少的重复所有者和可验证的扩展边界。当前证据尚不足以断言某种 GPU placement 对所有模型 pair 最优，也不足以宣称在线预算必然提升训练质量；这些结论仍需独立实验。
