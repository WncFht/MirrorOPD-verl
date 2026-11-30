# 八卡调度：流程、停止规则与测量协议

本页定义模型角色、各调度的 Mermaid、response 长度、停止信号和可比计时边界。当前选择见[研究总览](../gpu-scheduling.md)，实测图与逐项解释见[实验结果](measurements.md)。

## Preliminaries：学习问题与执行问题的边界

一次收集期间冻结 behavior student μ 和 teacher q，状态为 $h_i=(x,y_{<i})$，$Y_i\sim\mu(\cdot\mid h_i)$；μ 必须包含 temperature、top-p/top-k 等真实采样变换。更新阶段的 student 为 $p_\theta$，reuse 后通常已不等于 μ。当前 full-vocab 蒸馏使用状态上的 reverse KL：

$$
\ell_i(\theta)=D_{\mathrm{KL}}\!\left(p_\theta(\cdot\mid h_i)\Vert q(\cdot\mid h_i)\right),\qquad
\widehat L_{\mathrm{ret}}(\theta)
=\frac{\sum_{b,i}I_{b,i}\ell_{b,i}(\theta)}{\sum_{b,i}I_{b,i}}.
$$

这里展示所保留位置的 token-mean surrogate，具体运行的归约与配置仍以冻结源码为准。采样状态和保留 mask 不反传，不能把该更新直接等同于对完整 on-policy 状态分布求导。改变 $I_{b,i}$ 或分母会改变训练信号；本实验不声明与完整 OPD 无偏等价。等 token 固定长度控制只能排除一部分长度混淆，不能自动保证相同的状态难度或梯度方差。

主文优化的 π 产生保留 mask，𝒮 控制执行；两者作用不同。固定 token、模型版本和停止点比较 𝒮，是执行消融；改变 π 比较的是另一个监督分配方案，需要共同留出读出和任务质量。阶段可能重叠，完整时间取实际墙钟，不能把重叠 RPC 时长简单相加。为检验达到同质量的总时间，还需包括真实多 outer 的 rollout 权重同步，当前冻结 batch 与 LR0 生命周期实验不能代替这一项。

### R 的条件期望解释及其限制

后文 R 以收集时 μ 的分布为 $p_i$，不是每次 reuse 后的 $p_\theta$。设 $u_i(v)=[-\log q_i(v)-H_i]_+$，$a_i=\mathbb E_{p_i}u_i$、$b_i=\mathbb E_{q_i}u_i$。若有限 cap 内各项可积、两个分布在同 token 空间，且保留指标 $I_i$ 只依赖采样 $Y_i$ 之前的历史与分布，则条件期望给出：

$$
\mathbb E\sum_i I_i\big(u_i(Y_i)-b_i\big)
=\mathbb E\sum_i I_i(a_i-b_i)
\le\mathbb E\sum_i I_i[a_i-b_i]_+.
$$

若越界位置不保留，右侧的路径累计至多为预算 B，便得到保留部分的期望正 excess 相对局部 teacher 背景不超过 B。这个保证控制定义的代理成本，不控制 KL、梯度偏差、teacher 正确性或下游误差；它也不保证 μ=q，反向亦不能由 R=0 推出分布相同。若 p 是 HF 重算近似而不是真实 behavior，必须改为描述性统计，不能直接引用上述采样解释。这是标准条件期望应用，不是新的 OPD 收敛定理。

### 检查正确性与可争取的系统界

给定同一固定 token 序列、冻结模型、逐位置一致的非负增量和严格相同的越界约定，分 chunk 累计并在 chunk 内定位首次越界，与离线扫描得到同一保留位置。若每条请求最多一个未评分 chunk、其宽度不超过 C、没有提前续写，触发预算时 `generated−retained≤C`；因为越界 token 也丢弃，上界是 C 而不是 C−1。这不包含 EOS/cap 的不同约定，也不是墙钟延迟界，排队与评分时间仍需计入。

这些条件不会自动在真实 GPU 组批中成立。缓存重组可能改变数值，随机采样调用顺序可能改变轨迹；所以分别验收 action 对齐、逐字段漂移和停止点，而不以数学恒等式替代 GPU 对照。上述界不保证某个调度最优，Flash 也已有同类精确边界论证；新的理论若要成为主要贡献，还需处理实际检查、通信或交接成本，而不是再次证明首次越界的基本性质。

## 比较的方案是什么

### 一个完整周期包含哪些工作

这里的 **rollout student** 是负责生成的 vLLM 实例，**actor** 是负责反向传播和优化器更新的同一个 student；teacher 只做前向，不更新参数。一次 outer 是一批轨迹的收集及其后续 reuse 更新：

1. 生成 student response，并取得 teacher 的监督信息。
2. 释放生成缓存、切换模型显存与 GPU 角色，把数据交给 actor。
3. 对同一批保留 token 更新多次；例如 reuse16 表示重复更新 16 次。
4. 恢复生成状态，进入下一 outer；生产训练还需把新 student 权重同步给 decoder。

**无停止**可以完整生成后只计算 teacher hidden，student 分布在 actor forward 时复用。**在线停止**要在每个检查点同时取得师生分布，决定继续还是结束；新增的 student forward、词表统计、缓存和通信都有成本。因此“生成长度变短”和“周期变快”是两件需要分别测量的事。

```mermaid
flowchart LR
    P["一批 prompts"] --> G["vLLM student 生成"]
    G --> Q["teacher 评分"]
    Q --> C{"启用在线停止？"}
    C -->|否：整条轨迹| H["准备 teacher hidden"]
    C -->|是：当前 chunk| R["重算 student 分布<br/>累计 R 并检查预算"]
    R --> D{"继续该轨迹？"}
    D -->|继续| G
    D -->|停止或 EOS 或 cap| K["保留可用 prefix<br/>释放本条 KV"]
    H --> A["批次完成后交给 actor<br/>同一批数据 reuse 多次"]
    K --> A
    A --> W["生产训练：同步新权重<br/>恢复 decoder，下一 outer"]
    W --> P
```

**流程图说明。** 每条轨迹可独立停止，但当前实验会等本批收集完成后再进入 actor 更新。Teacher 监督来自 student 轨迹上的 forward，不需要另生成 teacher 回答。无停止时可只导出 hidden；在线停止时必须提前计算师生分布。最后的权重同步是生产闭环的一部分，本轮 LR=0 性能实验未测其成本。

### 八张卡怎么分

硬件为同一台主机上的 8×H800，单卡约 80GiB，GPU 间为 NVLink；GPU0–3、4–7 分属两个 NUMA 区域，实验使用本地 CPU 绑定。

| 方案                         | 生成与评分怎样执行                                         | 更新时的选择                               | 主要代价                                   |
| ---------------------------- | ---------------------------------------------------------- | ------------------------------------------ | ------------------------------------------ |
| 分阶段八卡 `phased`          | 八卡生成；sleep decoder 后加载 scorer；下一 chunk 再切回   | 八卡 actor                                 | 重复上下卡；不能保留跨切换的活跃 KV        |
| 共享八卡 `resident_round`    | decoder 与 scorer 同时放在八卡上，每轮先生成、再评分       | 可交还八卡 actor                           | 轮间等待、共用显存；模型常驻不等于算子重叠 |
| 共享八卡 `resident_pipeline` | 一条轨迹等待评分时，其他轨迹继续生成                       | 可交还八卡 actor                           | 多请求调度与 scorer 组批，仍受共享资源约束 |
| 分卡流水线 `split_pipeline`  | 7+1、6+2、4+4；前一项是 rollout 卡数，后一项是 scorer 卡数 | 永久少卡 actor，或评分结束后恢复八卡 actor | 少卡更新变慢；恢复八卡又需计交接开销       |

Scorer 默认用 FSDP 分片；另比较每张评分卡放完整 teacher 的独立副本队列，以及 HF 自动 TP。完整副本减少评分 collective，但增加每卡权重占用。30B-A3B 的完整 BF16 权重约 61GB，不能用激活参数量估计驻留显存；长序列还会叠加 teacher 与重算 student 的两套 KV。

“交给 actor”也有不同终态：全部卸载、保留 teacher、或保留更多模型。**比较必须保持交接终态一致。** 永久留两卡给 teacher、让 actor 只用六卡，与收集时 6+2、更新时恢复八卡，是两种独立方案。

### 各调度的执行顺序与 GPU 角色

以下 Mermaid 是**逻辑调度图，不按时长比例绘制**。实测时间与逐卡利用率见[阶段时间与 GPU 占用](measurements.md#阶段时间与-gpu-占用)。在线停止的“续写”箭头只针对仍活跃的轨迹；无停止时生成一整条再评分，没有 chunk 循环。

#### A. 分阶段八卡：每轮切换模型

```mermaid
flowchart LR
    G["GPU0–7：student 生成<br/>本 chunk / 整条回答"] --> S["sleep decoder<br/>释放其活跃 KV"]
    S --> L["GPU0–7：加载 scorer"]
    L --> Q["teacher forward<br/>停止时加 student forward 与 R"]
    Q --> D{"仍有轨迹需续写？"}
    D -->|有| O["卸载 scorer<br/>wake decoder，重建 prefix"]
    O --> G
    D -->|无| A["卸载 scorer<br/>GPU0–7：actor 更新"]
```

**怎么占卡：** 八卡先生成、后评分、再更新，角色依次切换。在线停止每个 chunk 都可能支付 sleep/load/offload/wake；活跃生成 KV 和评分 KV 不跨切换保留，因此它是切换成本基线。

#### B. 共享八卡 round：模型常驻，整轮交替

```mermaid
flowchart LR
    L["GPU0–7 共存<br/>decoder + scorer"] --> G["全体活跃轨迹生成一段"]
    G --> Q["全体本轮轨迹评分<br/>计算停止条件"]
    Q --> D{"还有活跃轨迹？"}
    D -->|有：保留 KV| G
    D -->|无| H["sleep decoder，释放 KV<br/>按 handoff 策略释放 scorer"]
    H --> A["GPU0–7：actor 更新"]
```

**怎么占卡：** 生成和评分模型同时占显存，但计算按轮交替；一条慢轨迹会影响本轮进入下一阶段的时间。该方案可保留两侧 KV，避免逐 chunk 上下卡，但要容纳 decoder 显存池与 scorer 状态。

#### C. 共享八卡 pipeline：按轨迹推进

```mermaid
sequenceDiagram
    participant A as 轨迹 A
    participant G as GPU0–7 decoder
    participant T as GPU0–7 scorer
    participant B as 轨迹 B
    A->>G: 生成 chunk A
    G-->>T: A 的 token 与 prefix
    par A 等评分
        T->>T: teacher / student forward，检查 A
    and 其他请求可前进
        B->>G: 生成 chunk B
    end
    T-->>A: 停止，或继续下一 chunk
    G-->>T: B 的 token 与 prefix
    Note over G,T: 相同八卡共享显存与计算资源；允许请求流水不保证 kernel 重叠
```

**怎么占卡：** 某条轨迹等评分时，其他轨迹可以继续生成，不再等整轮完成。Teacher 批处理、FSDP collective 或 GPU 资源竞争仍可能串行化工作，所以必须用实测时间线验证，而不能把逻辑并行当作已消除 bubble。

#### D. 永久分卡：收集和更新都保持分区

```mermaid
flowchart LR
    subgraph COL["收集阶段：以 6+2 为例"]
        G["GPU0–5：decoder<br/>生成当前 chunk"] --> T["GPU6–7：scorer<br/>teacher + 重算 student + R"]
        T --> D{"该轨迹继续？"}
        D -->|是| G
    end
    D -->|否：全批结束| A["GPU0–5：actor 更新<br/>teacher 继续驻留 GPU6–7"]
    A --> N["更新期间 GPU6–7<br/>占显存，但本批不再评分"]
```

**怎么占卡：** 可取 7+1、6+2、4+4，更新分别只有 7/6/4 张卡。Teacher 卡在收集阶段评分，在本批 reuse 更新阶段通常不做有效评分，却继续占显存。它可能减少生成/评分争用，也可能因更新少卡而损失完整周期吞吐。

#### E. 分卡收集、恢复八卡更新：阶段之间换角色

```mermaid
flowchart LR
    G["收集：GPU0–5 decoder"] --> T["收集：GPU6–7 scorer"]
    T --> D{"仍需续写？"}
    D -->|是| G
    D -->|全批完成| H["释放所有生成与评分 KV<br/>sleep decoder，交接监督数据"]
    H --> A["GPU0–7：actor reuse 更新<br/>若容量允许，teacher仍驻留原评分卡"]
    A --> W["同步新 student 权重<br/>恢复收集时的 6+2 分工"]
    W --> G
```

**怎么占卡：** 与永久分卡相比，actor 恢复八卡；当前 hybrid 实验尝试保留 teacher，同时在这几张卡上加载 actor 分片，只有显存能容纳时才可行。容量不足时需要卸载 teacher，切换成本也要重新测。它不是“额外得到两张卡”：更新时模型共享原来的八卡，付出交接、恢复与潜在同步开销。

#### F. Teacher 分片、TP 与完整副本：改变评分组内部

```mermaid
flowchart TB
    Q["待评分请求队列"] --> F["FSDP 分片组<br/>不同 rank 处理各自请求<br/>forward 按波次对齐 collective"]
    Q --> T["TP 组<br/>同一批请求分布到组内各卡<br/>一起完成一次 forward"]
    Q --> R["完整副本的独立队列"]
    R --> R0["评分卡 A：完整 teacher<br/>独立组批与 forward"]
    R --> R1["评分卡 B：完整 teacher<br/>独立组批与 forward"]
```

这是评分后端维度，与共享/分卡维度组合比较。完整副本减少跨卡评分同步，但每卡都要容纳整套权重；FSDP/TP 可能降低权重驻留，却引入 collective，且 TP 的数值与停止位置另需验收。在线 R 仍需要同 prefix 上的 student 分布，并不是只放 teacher 就能省掉它。

### 停止信号与 chunk 的含义

同一个 student prefix 上，记 student、teacher 分布为 $p_i,q_i$。本轮使用期望正 excess 预算：

$$
H_i=-\sum_v q_i(v)\log q_i(v),\qquad
u_i(v)=[-\log q_i(v)-H_i]_+,
$$

$$
a_i=\sum_v p_i(v)u_i(v),\qquad b_i=\sum_v q_i(v)u_i(v),\qquad
R_t=\sum_{i=1}^{t}[a_i-b_i]_+.
$$

当 $R_t>B$ 时，越界位置及其后缀不保留。这里 $B$ 是预算；**chunk 是两次检查之间生成的 token 数**，不是停止长度。chunk 内可以定位精确越界位置，但已经多生成的 token 无法收回计算成本，需单独计为废弃量。

固定 chunk 为 128/512/2048。预算速率调度则首块 128，按最近 128 个位置的 $[a_i-b_i]_+$ 均值估计剩余长度，乘 0.8 后限制在 128–2048；预测只决定下次何时检查，停止仍取精确累计 R。缓存另比较整段 prefix replay 与保留 scorer KV；cohort KV 指固定一组轨迹一起评分，组员改变可能触发重算。

**当前信号实验的边界：** scorer 重算的是 HF 原始分布，尚未证明与 vLLM 实际 behavior distribution 完全相同。Greedy、温度和采样截断都可能改变 behavior。本轮可判断执行成本，不能据此宣称真实 student 采样下的严格预算保证。信号也不是 Flash-OPD 原论文的 top-k controller；相同预算数值不能跨信号解释。

### Response cap、生成长度与保留长度

Response 长度只计回答 token，不含 prompt。以下三个量不能混用：

| 长度      | 含义                           | 在什么情况下变小                                              |
| --------- | ------------------------------ | ------------------------------------------------------------- |
| cap $L$   | 单条回答最多允许生成多少 token | 实验配置决定；不是 batch 总量                                 |
| generated | 实际生成出的回答长度           | EOS、在线停止或达到 cap；chunk 越大可能越界生成越多           |
| retained  | 最终用于训练的 prefix 长度     | 精确预算越界后丢弃当前越界位置及 suffix；永远不大于 generated |

例如 cap2048、chunk512，假设第 700 个 token 第一次越过预算，系统在生成至 1024 后评分才能发现它；于是 generated=1024、retained=699、废弃 325 tokens。699 是这个例子的精确边界，512 只是检查间隔。没有触发预算且忽略 EOS 时，每条固定生成 2048；有 EOS 时，cap 即使 12288 或 16384，实际回答也可能短得多。

![图 1：实际生成长度、保留长度与 cap 的分布](../data/gpu-scheduling/lengths.png)

**图 1 说明。** 横轴为单条 response 的 token 数，纵轴为累计轨迹比例；青色实线为 retained，蓝灰虚线为 generated，红色点线为 cap。前五个面板是 G1 的 64 条轨迹，最后一个是 Qwen 扩展的 48 条轨迹，不能跨 pair 直接比较预算大小。左上和中上在 2048 处竖直，表示所有回答都顶到 cap；右上改成 B128 后出现截断，实线与虚线的间隔体现多生成的 chunk 后缀。下排分别展示 G1 的自然 EOS、自然 EOS 加预算停止，以及 4B 扩展的停止结果；纵轴 0.5 对应长度中位数。这些面板的 chunk、cap 和预算各自标在标题，前三个控制实验忽略 EOS，下排 G1 允许 EOS；最后一个 Qwen 控制实验忽略 EOS。

| 条件                         | 平均生成长度 | 平均保留长度 | 保留长度中位数 | signal / EOS / cap 条数 |
| ---------------------------- | -----------: | -----------: | -------------: | ----------------------: |
| G1 固定 2K，无停止           |       2048.0 |       2048.0 |         2048.0 |              0 / 0 / 64 |
| G1 固定 2K，B512/c512        |       2048.0 |       2048.0 |         2048.0 |              0 / 0 / 64 |
| G1 固定 2K，B128/c128        |       1478.0 |       1427.2 |         1422.0 |             50 / 0 / 14 |
| G1 自然 EOS，cap12288        |       9139.6 |       9139.6 |        12288.0 |             0 / 27 / 37 |
| G1 自然 EOS+ 停止，B512/c512 |       6906.7 |       6828.6 |         5249.5 |            21 / 22 / 21 |
| Qwen 扩展，B512/c512         |       1290.7 |       1084.9 |          888.0 |              40 / 0 / 8 |

G1 允许 EOS 的无停止对照仍有 37/64 条顶到 12288，因此“允许 EOS”不等于“生成较短”。在线停止与否会改变批次推进和数值组批，不能把两批 EOS 条数差异都解释为停止信号的因果效果。

逐轨迹长度和统计见[流程图配套数据](../data/gpu-scheduling/illustrations.json)。

## 实验设置与计时

### 模型与工作量

| Pair     | Student                       | Teacher                     | 论文 response cap | 本实验的特殊条件                                                     |
| -------- | ----------------------------- | --------------------------- | ----------------: | -------------------------------------------------------------------- |
| G1       | DeepSeek-R1-Distill-Qwen-1.5B | JustRL-DeepSeek-1.5B        |             12288 | 使用 R1 原始模板                                                     |
| G2       | DeepSeek-R1-Distill-Qwen-1.5B | DeepSeek-R1-Distill-Qwen-7B |             12288 | head 宽度不同；保留完整 teacher 支持集；actor 关闭异宽 head 统计采集 |
| G3       | Qwen3-1.7B-Base               | Qwen3-4B，non-thinking      |              8192 | teacher 关闭 thinking；student 使用显式 ChatML                       |
| G4       | Qwen3-4B-Base                 | Qwen3-4B，non-thinking      |             12288 | 官方 Base，revision 906bfd4b                                         |
| 4B 扩展  | Qwen3-1.7B-Base               | Qwen3-4B-Instruct-2507      |                 — | 用于已完成的后端、缓存、交接和更新对照                               |
| MoE 扩展 | Qwen3-1.7B-Base               | Qwen3-30B-A3B-Instruct-2507 |                 — | 长序列 cap16384，检验大 teacher 的权重、KV 与通信约束                |

G3/G4 的原始 Qwen3-4B 关闭 thinking，不等于 4B-Instruct-2507。模型及 Flash-OPD 原实现的[来源核验](../../../literature/infra/signal-stopping.md#flash-opd共享八卡轮流生成与验证)单独维护；本实验没有复现论文的 203-step accuracy。

调度矩阵以 batch64×2048、greedy、忽略 EOS 控制生成 token 工作量，另测论文 cap 下的固定长序列与自然 EOS 长尾。共享八卡和 6+2 另有温度 1、无 top-p/top-k 截断的采样对照。各 student 用自身 tokenizer 重编码相同数学问题，师生 token-ID 对应关系另行检查。固定生成量并不保证组批变化后回答逐位相同，数值等价使用冻结轨迹验收。

真实更新比较 batch48 的 actor8/6/4，以及 batch56 的 actor8/7；每个 block 执行 18 次实际应用的 LR=0 更新，前两次预热，支持等宽 head 的 pair 交替开关统计，G2 关闭统计。LR=0 用于保持策略、隔离性能；它不是学习质量实验。连续两个 outer 检查 teacher 驻留与 decoder 恢复。

### 本文的时间与 GPU 指标怎么读

| 读数                  | 包含什么                                                                                          | 用来判断什么                                         |
| --------------------- | ------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| 收集时间 `collection` | 生成、评分及最终交接，不含前置 activation                                                         | 本次收集花了多久                                     |
| 恢复 + 收集 + 交接    | 在上项之前加模型 activation                                                                       | 相同起点、相同终态下的执行成本                       |
| 热 reuse16 周期估计   | 恢复 + 收集 + 交接，加一次 actor/optimizer block 上下卡，再加 1 次统计开启、15 次统计关闭的热更新 | 重复更新是否抵消收集收益；**不是生产 outer 实测**    |
| NVML util / 显存峰值  | collection+handoff 窗口的时间加权利用率、逐设备采样峰值；冷 setup 显存另存                        | 活跃程度与容量；不能单凭高 util 证明有效计算         |
| 低活跃 GPU·s          | 各卡 NVML util≤10% 的时间相加                                                                     | GPU 空闲的近似代理，不能称为精确 kernel bubble       |
| Nsight 活动分解       | 非 NCCL kernel、NCCL-only、DMA-only、无设备活动                                                   | 区分计算、通信与设备空隙；profile 运行不参加吞吐排名 |

早就绪的 rank 在 NCCL barrier 等待时也可能显示高 util；多条流水请求的时间相互重叠，不能逐条相加当总时间。NVML 峰值还受采样间隔影响，不能与单进程 PyTorch allocator 峰值直接相加。

两项历史计时限制集中说明如下。早期 activation 混入 rank 间冷构造等待，不能用首次 activation 排名；后续版本在冷构造完成后同步再开始计时。本文早期 actor pilot 还把首次冻结 head H2D 包在被排除的预热更新中，因此其热周期估计未单列这项成本；新版本提前加载，并记录 `head_activation_seconds`。这些估计均排除冷 actor 构造、实验文件/TQ 传输和未测的生产 weight sync。
