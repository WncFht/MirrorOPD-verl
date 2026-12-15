# Agent Note: Signal 停止与 Chunk 资源边界

Status: proposed

跨主线与 benchmark 的结构整理由[主线与 Benchmark 无兼容重构](2026-11-30-主线与Benchmark无兼容重构.md)细化，并替代原先保留旧 CLI/schema/reader 的迁移选择。本文继续拥有在线停止、请求、KV 和 GPU 生命周期及其验收条件；实验与生产 transport 的区别不属于向后兼容。

选择：统计、停止状态、生成 session 和 GPU 作业所有权分开。公共 paired-statistics 与连续 chunk 的预算状态已实现；真实在线 session 调度、KV 续写和训练裁剪仍待独立验收，因此本篇保持 proposed。当前接口与 GPU 数值结果见 [架构参考](../../../../docs/infra/architecture/prefix-statistics.md)，外部实现比较见 [调研](../../../../docs/literature/infra/signal-stopping.md)。

## 训练内部的边界

Ray/现有 rollout executor 编排模型阶段；vLLM scheduler 决定 token 请求的连续批处理；session coordinator 决定哪些轨迹可以继续生成。HQ 与 guardian 是外部作业生命周期，与 chunk、teacher 评分和动态判停无关，不进入这套训练内部接口。

首版不引入新的通用 scheduler、插件 registry 或跨版本 continuation 协议。既有 session/collector 拥有请求，配对统计只返回 O(T) 标量；`PrefixBudgetState` 拥有一个 trajectory/measure 的累计证据。它不持有模型、KV、TQ、optimizer 或 guardian。

## 本机拓扑的真实选择

当前 8×H800 80 GiB，Qwen3-1.7B student（28 层、8 KV heads、head_dim128）、4B teacher（36 层、8 KV heads、head_dim128）。BF16 KV 的理论存储分别约 112/144 KiB 每个上下文 token；两个模型合计 256 KiB。每 GPU 8 条 16k response 的双 KV 已约 32 GiB；加 4k prompt 约 40 GiB，尚未计权重、workspace、图和碎片。另加独立 student scorer 会再引入一份 student 权重和约 17.5 GiB KV（8×20k）。这些是按配置推算的容量，不是实际峰值承诺。

初始候选包括生成阶段七个 TP1 student 加一个 scorer、更新恢复八卡 actor，以及八卡共驻 rollout/scoring replica。后续测量在已测 dense pair 中支持共享八卡作为起点，不能继续把 7+1 写成默认推荐；大 teacher/MoE 仍按完整权重、KV 和实测容量决定，详见[执行结果](../../../../docs/experiments/rollout-policy/gpu-scheduling/measurements.md)。不能保留采样端分布时，需要同版本 student scorer；将其开销计入总成本，而不是声称无额外前向。chunk 大小必须比较有效保留 token/s、超额生成和重算，不先指定最优值。

已有 native 双模型 fusion 能在一个 request 中运行两个模型、分别管理 attention/KV，两个 head 在同一执行位置可见。这是消除重复 student scoring 和获取真实 sampling distribution 的长期候选，但其 teacher 每 token decode，可能比 chunk prefill 慢；还要把 signal 挂到 sampler 变换之后。不能以 alpha=0 的混合配置冒充已实现的 signal 控制或拿 component debug logits 做高流量传输。

7+1 不应变成 actor 永久只有七卡：当前 batch64 的 DP 分片不能直接整除七。Teacher 卡在生成阶段借用既有 actor rank 的物理卡，scoring session 全部结束后卸载，八卡 actor process group 保持不变。Scorer 的 KV 容量限制整个生成侧 admission；单卡 teacher 的 64 条×16k KV 已约 144 GiB，不可能无限排队。若 scorer 还放 student 重算，容量更紧。应传 compact hidden/标量，不传每位置整词表概率；真实 behavior 与采样变换仍需校验。训练参数、optimizer 与 KV 同时常驻未作容量验收；默认在整个生成阶段结束后才切回训练。6+2 / 4+4 仅在单 scorer 饱和后作为比较，不预先固定。

不推荐每 chunk sleep/load teacher/wake 的 shared-sync 交替。单次实测 sleep/wake 约 2.42 s，KV 也丢失；小 chunk 的固定开销和长 prefix 重算会迅速吃掉截断收益。

## 在线状态与调度合同

每个 session 持有 trajectory ID、request ID、replica affinity、actor/teacher 版本、完整 sampling contract、scored offset、累计 $P,R,G$ 与最终 stop reason。完整轨迹离线重放和在线 chunk 使用同一个 `advance`。重复、缺失、乱序或版本变化的 chunk 直接失败，不能悄悄重置预算。保留位置满足 $R_{i-1}+\rho_i\le B$；越界 token 不进入训练，分段末尾已生成的多余 token 单独计费。

coordinator 维护有界 ready / waiting-score / finished 状态，不等待全 batch 最长请求才能评分，也不无限预取。scorer 按新增 token 数组批并设置最大等待时间；每请求最多一个未评分 chunk。背压仅暂停对应 session 的推进，不能每次对整个 replica 做全局 pause。CPU streaming reader 先保存收到的 token/logprob，再确认 checkpoint；取消时仍必须等待引擎确认该 request 结束和 TQ writer drain。

本机 vLLM 0.28 已有 streaming input/resumable 请求，优先验证其 `WAITING_FOR_STREAMING_REQ` 与 chunk 边界 handoff。它续写时丢弃尚未前向的末 token，需补回输入并严格维护业务轨迹、评分 offset 和输出归属，不能直接空输入续写。若 native session 未通过契约验收，再用 request-boundary chunk + prefix cache，明确重算与 RNG 差异。不要引入未经验收的内部 scheduler patch 来伪造 pause。EOS、max_length、signal_budget、cancelled、error 分开记录，人工停止不伪造 EOS；信号停止的后缀不参与当前及后续 reuse16。

## 验收门槛

1. 固定轨迹的 whole/chunk 决策一致；越界 token 排除；identity/offset 错误失败；空 prefix 与全截断的全局 loss denominator 有明确处理。
2. 验证真实 behavior 分布、support、temperature/top-p/top-k 和版本；action logprob 一致只能作为探针，不能证明全分布完全一致。
3. 同一 retained batch 上的 loss/梯度对照；八卡 coverage、mask 和归一化一致；追加 chunk 不读取已被删除的 teacher hidden。
4. 分离生成、teacher/scorer、head reduction、D2H、写盘、队列等待、重算及模型切换的 profile；和完整 rollout 比较墙钟与准确率。
5. 不同长度、不同停止位置的连续批处理，取消/异常后的 drain、KV 清理和 guardian 八卡收据；共享 GPU 上不打断其他作业。

公共统计已有 GPU 数值、实际 pair head、loss/VJP 不变、预算 chunk 等价验收；独立实验还覆盖八卡 chunk/session、LR0 交接及非零 LR 冻结批训练。它们的实际条件分别归[实验导航](../../../../docs/infra/performance/prefix-execution.md)。正式 trainer 尚未接入在线 coordinator，完整多 outer 和精确 behavior 校验仍未完成，不能把观察模式标记为已经在线省生成。

## 最小架构与迁移顺序

选择已有 Trainer、RolloutService、teacher lifecycle、TQ 和 TrainingWorker 作为骨架，只增加请求级 continuation 与增量 scorer adapter，不新增通用工作流系统、scheduler registry 或一套替代 trainer。现状与工作树改动见[实现地图](../../../../docs/archive/engineering/architecture-snapshots/prefix-execution.md)。

### 四个职责和两个明确的扩展点

| 职责                   | 归属与拟议最小接口                                                                                                                                                                   | 不承担的职责                                            |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------- |
| 统计 primitive         | 继续用 `distillation/prefix_statistics{,_triton}.py`；collector 接收已存在的 logits，输出八字段及可选 RKL                                                                            | 不拥有模型、请求、预算或文件                            |
| 单轨迹停止状态         | 继续用 `PrefixBudgetState.advance`；绑定 measure、offset、预算、首次越界；以后新信号增加独立纯状态，先不建 registry                                                                  | 不操作 CUDA engine、KV、TQ 或 GPU 作业                  |
| 生成与增量评分 adapter | 生成 adapter 属于现有 `vllm_rollout` server/client；`open/next(C)/close` 封装 vLLM 私有接口。增量 teacher scorer 由既有 teacher owner 创建，`score_to(end)` 返回新状态统计及监督引用 | 不创建第二个 Trainer；不把完整 logits 通过 RPC 往返     |
| Session coordinator    | 属于 rollout 编排层，维护有限状态和背压，调用 adapter 与停止状态，结束后交回既有批次流程                                                                                             | 不直接操作 FSDP shard 或 optimizer，不决定外部 GPU 排队 |

两个扩展点分别是**是否保留/停止的纯信号**与**何时再次检查的成本策略**。后者只改变下一段长度和组批，不得改变前者的边界。Teacher FSDP/replica/TP 是 scorer adapter 的执行能力，不成为三个新的 rollout 算法。先只保留已验收的 FSDP 路径；TP、pooling 和 native hidden 是显式实验能力。

```mermaid
flowchart LR
    T["现有 Trainer<br/>固定模型版本与采样合同"] --> C["Session coordinator"]
    C --> G["现有 rollout server<br/>有界 next(C)"]
    G --> S["增量 scorer<br/>新位置统计 + 监督引用"]
    S --> B["纯停止状态 advance"]
    B --> D{"继续？"}
    D -->|是：策略选 C| C
    D -->|否：关闭并确认| F["裁齐 token / mask / hidden<br/>一次发布最终 TQ 样本"]
    F --> A["既有八卡 TrainingWorker<br/>reuse / checkpoint / weight sync"]
    A --> T
```

**GPU 调度归属。** Trainer/worker 阶段 owner 管理 rollout、teacher 和 actor 驻留；coordinator 只在该阶段已分配的资源里调度请求，不申请或释放外部 GPU 作业。默认先保持整个收集阶段的固定放置，结束并 drain 后交还八卡 actor；以后有数据支持时再加入阶段间放置选择。禁止 chunk 内反复重建 FSDP process group。共享八卡仍允许 round 与请求流水对照，不先承诺并发 CUDA stream 更快。

### 三类产物、一个身份合同

1. **轨迹与统计。** token、实际 action logprob、八字段和 trajectory hash 写紧凑不可变 shard；producer 绑定 actor/teacher 版本、采样变换、support 和 scored offset。不能把 actor 更新后的分布改名为 behavior，也不能用同 token ID 掩盖不同词表坐标。
2. **训练监督。** teacher hidden/head 通过已有 hidden IO/TQ 所有权发布，保留位置与 response/mask 一起裁齐。`close` 等待引擎停止、writer 完成后才发布最终样本；chunk 级暂存属于 coordinator/scorer，不让 trainer 看到未完成样本。监督已缓存不代表需要再持久化全部 hidden 到磁盘。
3. **执行观测。** 更新事实、阶段事件与本地完整指标仍走现有观测；云端筛选少量 `train/`、`prefix/`、`perf/`、`eval/` 字段，identity/配置进入 manifest。累计曲线、每预算每分位数不全部上传。

现有 engine 直接调用 `evaluation.prefix_statistics` 的 writer/观测，混合了数值与产物职责。后续将 engine 输出的 detached compact readout 交给 TrainingWorker 的调用级 sink，由 sink 复用现有 ArtifactStore；不为此再建一套 artifact 系统。Sink 是显式调用上下文，不是全局 singleton，worker 在成功返回前 flush，写入失败沿原异常路径传播。是否需要复用跨后端 sink，等第二个实际消费者出现再抽象。

### 保留、下沉与暂缓

**继续保留在主线。** 已有数值 primitive、纯预算状态、head hook、严格配置约束、priority 修复、RoPE 修复和 SwanLab 适配器。后两项是一般执行问题，应与新停止方法分开验证及提交。原 `surprisal.py` 继续提供 teacher-only T+1 读出；paired collector 提供 T 个动作前状态，两者不因名称近似而强行合并。

**优先下沉的是合同与生命周期。** 将实验中验证过的 chunk session/增量评分接到现有 server 和 teacher owner；统一在线/离线选择使用预算状态。将统计 reader/聚合和紧凑 schema 做成公共消费边界；独立 NumPy 参考保留在测试/验收端。Decoder hidden adapter 只有在 action、版本、位置和真实采样变换验收通过后才变成正式能力，不以文件位于 `verl/` 为依据。

**继续留在 benchmark。** 放置矩阵、plot/report、硬编码八卡实验 broker、LR0 actor harness、冻结批 pilot 和 `FrozenCPUImage` 的私有 `_apply`/alias 变体不整体迁入生产。若冻结 teacher 的镜像优化值得接入，应在现有 teacher/offload owner 上提供只读且模型版本绑定的策略，经 FSDP/buffer/重复恢复验收；不改变通用 actor offload 默认行为。Pooling 当前未通过严格停止点一致，也不默认启用。

### 逐步迁移与完成标准

1. **结构整理。** 固定代码/证据地图，解除通用测量对 CLI driver 的依赖；按上述无兼容重构提案原子迁移活动调用者，历史 run 使用冻结源码复算。已完成 common 支持、driver 的 RPC/组批/case 拆分及 worker 的 Decoder/Scorer 组合，新运行冻结 benchmark 包依赖。正式 trainer 接线和公共停止状态迁移仍待实施。
2. **统一选择语义。** 用公共预算状态替换 driver/pilot 的重复选择，强制 measure/offset/shape 健康检查；冻结旧累计结果，核对整个轨迹和任意 chunk 分割的停止位置。GPU 上累计，CPU 只做紧凑控制；不能以逐 token `.item()` 统一逻辑。若 FP64 scan 与旧 Python 累加顺序导致临界变化，显式版本化，不修改旧结果。
3. **接入 session/scorer。** server/client 添加有界 continuation；teacher scorer 持有每请求 cache，独立释放 owner，不因另一请求结束清空幸存 cache。按新增 token 和 KV 字节限制队列；FSDP 由 scorer owner 维持一致 collective，coordinator 不向各 rank 任意独立发波。异常、EOS、signal、cap、取消统一进入可确认的 close/drain。
4. **接回训练。** 最终保留轨迹复用原 TQ、HiddenBatchIO、LossContext 和 optimizer；固定输入对照 loss/gradient、八 rank coverage、零 token 的明确处置及实际 applied update。阶段交接后执行原权重同步，旧 KV 随版本失效。这里完成才可以说主线支持在线停止。
5. **再做性能实验。** 前四步通过后，才在同 token/保留边界下比较执行成本，再跑多 outer 质量—完整墙钟。CPU 合同测试不作性能结论，局部 Nsight/NVML 结果不代替完整训练测量。

这一路径选择先复用现有框架、后引入必要的新状态，代价是短期保留实验与生产两套 transport；通过共享 primitive、停止状态和 schema 收敛差异，而不是一次性搬迁 6.5K 行实验包。只有实现正确和已有原生缓存对照仍留有瓶颈时，再考虑更复杂的自适应调度。
