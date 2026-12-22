# 累计信号如何分配训练 token：定义、等量截断与相关性

[专题入口](README.md) · [Qwen 逐轨迹诊断](trajectory-diagnostics.md) · [软权重预览](soft-weight-preview.md)

本页比较同一条完整 student rollout 上的累计 teacher NLL（S）、正 excess（P）、扣背景路径量（Z/C）、预期异常偏移（R）、全分布 KL 和 Top-K 低重合计数。核心问题是：**控制总保留 token 数后，这些规则是否仍会选择不同的监督位置？** 所有信号比较均为既有轨迹的离线重放，训练效果另见[硬预算](qwen-hard-budget.md)与[软权重结果](reweight-analysis.md)。

当前证据的主线是：**P/C 最接近，S/P 也接近；Qwen 的 R/KL 接近，Top16 分配差异更大。JustRL 与 Qwen 的相似性结构不同。** 高相关只能说明排序接近，不能证明截点、训练梯度或数学准确率相同。

| 要回答的问题             | 看什么证据                        | 主要观察                                                              |
| ------------------------ | --------------------------------- | --------------------------------------------------------------------- |
| 哪些信号互相接近？       | 两两截点相关、MAE 与 mask Jaccard | P/C 的组内相关约 0.993 / 0.996（JustRL / Qwen）；S/P 约 0.983 / 0.978 |
| S 能否替代 R？           | 各 checkpoint 独立等量匹配        | Qwen S/R 截点相关 0.810–0.973；JustRL 为 0.725，不能按统一比例互换    |
| entropy 只是改变尺度吗？ | 同 B 与同总量两种比较             | 同 B 差异很大，匹配总量后差异缩小，但仍有位置重分配                   |
| Top16 的不同来自哪里？   | 固定事件预算与匹配 R 总量分开比较 | 固定 B100/200 主要改变截断强度；匹配总量后仍改变分配                  |
| 高相关是否来自长度？     | 组内统计、长度残差与原始累计终值  | 完整累计量的高相关不能代替预算边界附近的比较                          |

阅读顺序：[定义与理论](#信号参数与截断约定) → [比较方法](#怎样比较接近尺度排序与监督位置) → [数据设置](#实际-setting-与数据来源) → [逐-checkpoint-与两两相关](#等总保留量后的相关性逐-checkpoint-与合并) → [entropy 消融](#p-减不减-entropy真实同轨迹比较) → [Qwen 实际差距](#直接比较pzr-与-top-k-的截断到底差多少) → [复算](#复算与证据)。

## 信号、参数与截断约定

### 一个位置上究竟在测什么

令实际 prefix 为 $h_i=(x,y_{<i})$，teacher 分布为 $q_i$，student 的真实 rollout 分布为 $r_i$。本文实际可用的是更新前 HF 重算分布 $p_i$；数值表中的期望都在 $p_i$ 下计算。只有行为采样口径一致时，才能把 $p_i$ 当作 $r_i$。本页保留 `behavior_verified=false`，不把重算近似写成精确行为分布。

定义实际 token surprisal 与 teacher 的正异常函数：

\[
s_i=-\log q_i(y_i),\qquad
H_i=-\sum_v q_i(v)\log q_i(v),\qquad
u_i(v)=[-\log q_i(v)-H_i]_+,
\]
\[
a_i=\mathbb E_{p_i}u_i(V),\qquad b_i=\mathbb E_{q_i}u_i(V),\qquad d_i=a_i-b_i.
\]

所有累计量都直接对位置求和，不按 token 数取平均。“累积 PPL”在此具体指累计 NLL／log-PPL，即 S；不是逐 token 的 $\exp(s_i)$ 相加，也不是 $\exp(S_t/t)$。

| 信号  | 前缀累计量                                   | 是否直接依赖实际抽中的 token | 含义与性质                                                                                  |
| ----- | -------------------------------------------- | ---------------------------- | ------------------------------------------------------------------------------------------- |
| S     | $\sum_{i\le t}s_i$                           | 是                           | 总 teacher surprisal；含正常不确定性，单调，单位 nats                                       |
| P     | $\sum_{i\le t}u_i(y_i)$                      | 是                           | entropy-centered 正异常；单调，但仍有 teacher 自采样背景                                    |
| Z     | $\sum_{i\le t}(u_i(y_i)-b_i)$                | 是                           | 扣背景的实际路径量；允许负增量和历史抵消                                                    |
| C     | $\sum_{i\le t}[u_i(y_i)-b_i]_+$              | 是                           | 扣背景后逐项取正；单调，但重新引入正部背景                                                  |
| R     | $\sum_{i\le t}[a_i-b_i]_+$                   | 否                           | 一个异常函数的正向预期偏移；单调，不允许负信用                                              |
| KL    | $\sum_{i\le t}D_{\mathrm{KL}}(p_i\Vert q_i)$ | 否                           | 全分布失配；单调，单位 nats；本文方向是 student→teacher                                     |
| Top-K | $\sum_{i\le t}\mathbf{1}[o_i(k)<\eta]$       | 否                           | $o_i(k)=\lvert\operatorname{TopK}(p_i)\cap\operatorname{TopK}(q_i)\rvert/k$；单位为事件个数 |

“否”表示给定当前位置的 prefix 后，不再依赖本次抽中的 $y_i$；这些分布本身仍沿随机生成的 prefix 计算。C 是本页的缩写，与其他 teacher-surprisal 文档的 C 无关；$b_i$ 是每位置背景，B 才是累计预算。

### 为什么某些信号会接近，但不是同一个东西

**S/P/C 属于直接相关的路径异常族。** 对每个实际位置有精确恒等式：

\[
S_t-P_t=\sum_{i\le t}\min(s_i,H_i),\qquad
P_t-C_t=\sum_{i\le t}\min(u_i(y_i),b_i),\qquad
Z_t=P_t-\sum_{i\le t}b_i.
\]

因此 P≤S、C≤P，但这不意味着校准总量后每条截点保持相同顺序。若背景累计量在各回答之间大致成比例，改 B 就能吸收很多尺度变化；若 entropy／背景随回答和位置变化，剩余差异就表现为截点重新分配。这是 S/P、P/C 高相关的一个机制解释，不能把相关性全归因于这一个机制。

**Z/R 的差别同时来自取期望和禁止抵消。** 若 $a_i$ 使用的确实是实际采样分布，则

\[
Z_t=\underbrace{\sum_{i\le t}(a_i-b_i)}_{D_t\text{：有符号预期漂移}}
+\underbrace{\sum_{i\le t}(u_i(y_i)-a_i)}_{M_t\text{：抽样波动}},
\qquad R_t=D_t+\sum_{i\le t}[b_i-a_i]_+.
\]

$M_t$ 在相应可积条件下是鞅差累积；它不是每条实际轨迹上都为零。R 去掉了当前实际 token 的抽样波动，同时把负向漂移清零；因此 R 不是 Z 的确定缩放，也不是无噪声曲线。使用 HF 重算分布时，这个鞅解释还受行为分布近似限制。

**R/KL 都比较分布，但只在特定方向上相关。** R 只看 $u_i$ 这一个函数的期望差，KL 检查完整分布。即使 $p_i\ne q_i$，仍可能 $a_i\le b_i$，令 R 增量为 0 而 KL>0。对于有限共同支持，若 $0\le u_i\le U_i$，可由总变差与 Pinsker 不等式得到

\[
[a_i-b_i]_+\le U_i\,\operatorname{TV}(p_i,q_i)
\le U_i\sqrt{D_{\mathrm{KL}}(p_i\Vert q_i)/2}.
\]

这个单侧界没有反向等价，$U_i$ 还会随 prefix 改变；不能由它推导一个固定的 KL/R 换算倍率。Qwen 的高相关是本文 setting 下的观测，不是这个界保证的结论。

**Top-K 丢弃了概率幅度。** 集合相同也可能存在很大的概率质量差；边界附近很小的 logit 变化也可能改变集合。因此 Top-K 与 R/KL 都使用两侧分布，却可能给出不同分配，不能把“都比较分布”理解为同一指标。

### 一个必要的自洽检验：student 等于 teacher 时

假设实际 rollout 分布、重算分布与 teacher 完全相同。在同一个 prefix 上，R、KL 都严格为 0；Z 的每步条件期望为 0；S 的每步期望是 $H_i$；P 和 C 的期望一般仍为正。q 在 K 个 token 上均匀时，S 每步增加 $\log K$，P 则为 0，这是特殊退化例，不代表一般 teacher 分布。

这说明 S、P 并不是无偏的师生失配指标。反过来，R/KL=0 也不能识别 self-sampling 中偶然抽中的异常实际 token。若参考改为旧 student，或采样有温度／top-p 等变换，实际 rollout 与参考不再相同，不能沿用零值结论。teacher 的模型概率也不直接等于监督效用，本页没有证明异常累计越大就一定越不值得学习。

### 硬截断与软加权是信号的两种用法

对任意累计信号 $F_t$，硬截断取第一次严格越界 $j=\inf\{t:F_t>B\}$，保留 $1,\ldots,j-1$；未越界则保留完整回答。Z 用 running maximum 查找首次越界，后来降回阈值也不恢复，不能用逐点 $Z_t\le B$ 拼出不连续 mask。固定 cap 对照直接取 $\min(\text{完整长度},L)$。

对非负、单调累计的 S/P/C/R/KL，可用 $w_t=\exp(-F_{t-1}/B)$ 软加权。这里排除当前 token 的成本，首个 response token 权重为 1。Z 允许负累计，直接套指数可能得到大于 1 的权重，必须另行定义，不能声称沿用同一折扣规则。

硬保留量 $\sum_j l_j$ 与软权重总量 $\sum_{j,t}w_{j,t}$ 是不同的匹配目标。硬 mask 接近并不保证软权重在各位置接近；全局归一化只能去掉整批总尺度，不能恢复被改变的相对权重。软权重曲线见[预览](soft-weight-preview.md)，归一化与训练结果见[结果分析](reweight-analysis.md)。

### Top16 的参数含义

k 只用于比较分布排名，**不是 rollout 的 top_k 解码参数**。η 是单个位置的 overlap 阈值，B 是整条回答允许的低重合事件数。k16 的 overlap 只能取 0,1/16,…,1；严格 overlap<0.7 等价于交集≤11，也与严格 overlap<0.75 等价，这两档不是不同规则。

固定 Top16/η0.7/B100/200 是用户给定的补测候选，不表述为已核验文献的通用默认。B100 在第 101 个低重合位置越界并排除该 token。边界并列按 `torch.topk` 处理，另报第 k/k+1 名是否相等；交集不按概率质量加权。

## 怎样比较接近：尺度、排序与监督位置

### 先控制强度，再比较分配

相同数值 B 回答“原始尺度下截多少”，不同信号各自匹配一个共享 B 才回答“同样多的训练 token 分给谁”。同叫 nats 不代表背景相同；Top-K 更是事件个数，不能直接把它的 B512 与 R512 看作等强度。

对一个 checkpoint 的 N 条完整回答，令 $T_R=\sum_j l_j^R(512)$。对每种信号 F，在全批上选单个非负阈值 $B_F$，使 $|\sum_j l_j^F(B_F)-T_R|$ 最小。禁止逐回答拟合、随机补删 token 或拆开并列事件；报告整数阶梯带来的残差。R128/256/1024 与固定 Top16 的反向匹配用于强度敏感性分析。R512 目标是当前同一批轨迹上重放出的 mask，不是另一条 R512 训练运行保存的历史 mask。

各 checkpoint 独立校准，随后才合并其截点。若先合并所有 checkpoint 拟合一个 B，模型阶段和生成长度差异会改变各批承担的预算，回答的是另一个问题。

### 相似性至少要看三个层次

| 层次         | 统计量                                           | 它能回答什么，不能回答什么                                                                |
| ------------ | ------------------------------------------------ | ----------------------------------------------------------------------------------------- |
| 累计规模     | 每条完整回答最终累计量的 Pearson / Spearman      | 长回答可能令所有总量一起变大；不能替代预算边界比较                                        |
| 逐回答分配   | 等总量截点的 Pearson / Spearman；保留比例相关    | Pearson 看线性关系，Spearman 看排序；高相关不保证截点相同；保留比例共享长度分母会制造相关 |
| 实际监督位置 | 截点 MAE、prefix-token Jaccard、长度 ECDF 与散点 | 直接量化两套 prefix mask 的差异；仍不能证明 token 的训练效用                              |

对于两套保留长度 $l_j^A,l_j^B$：

\[
\mathrm{MAE}=\frac1N\sum_j|l_j^A-l_j^B|,\qquad
J=\frac{\sum_j\min(l_j^A,l_j^B)}{\sum_j\max(l_j^A,l_j^B)}.
\]

J 比较带回答身份的 token 位置集合，不比较词面 token ID。mask 对称差是 $\sum_j|l_j^A-l_j^B|$；若总量严格相同，移出原 mask 与新增 token 各占其一半。平均保留长度或净差接近，只能证明总量接近。

统计观测单位是一条完整回答，不把各 token 当独立样本，也不以 token 平均替换累计信号。组内 rank 相关先在 checkpoint 内取秩、再去组均值；partial Pearson 用组别指示变量和 log 完整长度做线性残差诊断。合并仍按回答数加权，All 混合 pair 只作描述。没有重复 seed 或同问题跨 checkpoint 配对，组内统计也不提供因果识别。

### 训练与计时边界

当前 R 训练先完整生成、teacher 评分，再于每批首次更新前选一次 prefix，reuse16 固定 mask；heldout 始终完整。匹配 token 数不等于匹配 FLOPs、墙钟或实际参数步长。后处理截断不能收回已花掉的 rollout 时间；本页完整未来曲线只用于离线分析。

## 实际 setting 与数据来源

### JustRL：同一批初始模型轨迹，已完成重评分

| 项目        | 本文实际设置                                                                                                    |
| ----------- | --------------------------------------------------------------------------------------------------------------- |
| Student p   | 原始 DeepSeek-R1-Distill-Qwen-1.5B，revision `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`                         |
| Teacher q   | JustRL-DeepSeek-1.5B，revision `0637e4096c789c67f9eecbe8355e0bdeddede1c2`                                       |
| 数据        | 原有冻结采集批 `runs/justrl-prefix-offline-cap16k-20261130/collection/data/complete-natural-cap16k`             |
| Prompt 身份 | `collection/data/plan.json` 保存冻结 prompt token IDs；逐行轨迹未保存独立 dataset/source_id，不据此作跨领域推断 |
| Batch       | 48 条完整回答，424,364 response tokens；历史 pilot 为 40 train+8 heldout，本文合并作描述分析                    |
| 生成        | temperature=1、top_p=1、无 top_k；单条 cap=16,384，44 条 EOS、4 条到 cap                                        |
| 模型版本    | 所有位置均是初始权重；不是长训练 160-update 中的某个 outer                                                      |
| 对齐        | 每个 action 前的实际 prefix；student HF BF16+FlashAttention2 重算，teacher 使用保存的同轨迹 BF16 hidden         |
| Head 与归约 | BF16 hidden/weight 投影输出 FP32 logits；256-position 分块；八列/KL 使用已有 collector                          |
| 采样身份    | `behavior_verified=false`：重算分布未证明逐位置等于真实 vLLM behavior                                           |
| 扫描网格    | k=8/16/32/128，η=0.25/0.5/0.7/0.75；重点设置为 k16、η0.7、B100/200                                              |
| 学习与资源  | 本批重评分不生成、不更新权重；单卡 guarded GPU 重评分，绘图/截点扫描用 CPU                                      |

原 `scores.json` 只有八列：teacher/student action logprob、teacher entropy、varentropy、a、b、直接归约 delta=a−b、student 下 u 的 sampling variance；原始 KL 仅有每条总量。本次利用完整 token IDs 与 `labels/row-*.pt` teacher hidden 重评分，补齐逐位置 full-vocab KL、四档 Top-K 交集及边界并列标记。重算八列相对原产物的逐元素最大绝对差为 0；原片段 offset 连续、每条回答完整覆盖、数值有限，delta 与 a−b 的误差小于 2e-5。

对照 P/Z/C/R 继续使用原始八列，KL 和 Top-K 使用补采数据；来源 SHA、重评分误差、全部截点和分位数见[扩展证据](data/signal-topk-comparison.json)，旧四信号证据见[原始分析](data/signal-comparison.json)。原始采集的 student 重算 action logprob 与真实 rollout 的平均绝对差约 0.0145 nats、最大约 8.37 nats；同权重重算一致不能消除这个采样器边界。

### Qwen：独立 full5 诊断，五个 outer 已完成

| 项目         | 诊断设置                                                                                                               |
| ------------ | ---------------------------------------------------------------------------------------------------------------------- |
| 模型对       | Qwen3-1.7B student → Qwen3-4B-Instruct-2507 teacher                                                                    |
| 初始化与更新 | 原始权重独立启动，5 outer×reuse16=80 次实际 optimizer 更新；不从预算实验续训                                           |
| 训练         | 每 outer 64 条完整回答，cap16,384；AdamW、lr=1e-6、seed42；full 不做训练 prefix 裁剪                                   |
| 采集时点     | 每个新 outer 的首次更新前，完整保存 64 条回答的八列、逐 token KL、k8/16/32/128 交集和边界并列                          |
| Provenance   | 完整 prompt/response token IDs、rollout action logprob、outer 和 optimizer_step_before                                 |
| Heldout      | 同 Qwen 预算实验的固定 initial256+teacher64；SHA256 `87abc87c75e21f4e77503b28a6bf7d72b0e5abf172087d8da13057042c6a35ff` |
| 汇总单位     | 每个 outer 单独校准和绘图，不混合不同 student 版本；不把 JustRL 的数值当作 Qwen 结论                                   |

已完成 80 次实际更新、81 个 fixed-bank readout、5 个 outer checkpoint，以及 320 条完整轨迹，共 1,465,259 个生成 token。采集使用更新前的 student，五批的 optimizer_step_before 分别为 0/16/32/48/64；训练结果则取 outer 末的 16/32/48/64/80 次更新，不能把两组坐标混为一谈。81 次 readout 均覆盖 initial256+teacher64，标量指标有限。Qwen 同样使用 HF 重算分布，`behavior_verified=false`。

运行输出为 `runs/prefix-budget-followup-20261201/qwen4bi-full5-signals-top16`。诊断排序/统计增加的时间计入墙钟，不能当作未插桩 full 的速度。原有预算长训练未开启逐 token 落盘，不能从它们的 outer 汇总反推这些曲线。此处的轨迹分析集也不是 fixed heldout bank，两者用途不同。

<!-- signal-correlations:start -->

## 等总保留量后的相关性：逐 checkpoint 与合并

本节将每个信号分别校准到同批 R512 总量，比较逐回答截点；符号与匹配方法见前文。

每个 capture batch 各自用同轨迹 R512 的 token 总量拟合共享非负阈值；128/1024 敏感性结果保存在 JSON。没有逐回答拟合或拆分并列事件，离散阈值的实际匹配残差也保留。统计单位是一条完整回答，信号在位置方向始终求和。

### 各 checkpoint：哪些信号接近 R

| 模型 / capture 前 update |   n | R512 保留率 | S 匹配 B | ρ(S,R) 长度 | ρ(P,R) 长度 | ρ(Z,R) 长度 | ρ(KL,R) 长度 | ρ(Top16,R) 长度 | ρ(S,R) 保留比例 | S−R 截点 MAE |
| ------------------------ | --: | ----------: | -------: | ----------: | ----------: | ----------: | -----------: | --------------: | --------------: | -----------: |
| JustRL initial           |  48 |      42.89% |   3357.0 |       0.725 |       0.787 |       0.835 |        0.822 |           0.108 |           0.942 |        554.5 |
| Qwen u00                 |  64 |      68.52% |    919.7 |       0.973 |       0.971 |       0.958 |        0.986 |           0.783 |           0.972 |         74.8 |
| Qwen u16                 |  64 |      28.86% |   1065.0 |       0.920 |       0.970 |       0.957 |        0.958 |           0.566 |           0.979 |        164.5 |
| Qwen u32                 |  64 |      33.49% |   1157.7 |       0.951 |       0.976 |       0.929 |        0.979 |           0.813 |           0.983 |        150.1 |
| Qwen u48                 |  64 |      36.06% |   1221.0 |       0.939 |       0.971 |       0.965 |        0.968 |           0.799 |           0.982 |        163.1 |
| Qwen u64                 |  64 |      37.49% |   1139.6 |       0.810 |       0.891 |       0.928 |        0.931 |           0.757 |           0.968 |        227.4 |

### 合并时点：去除组间变化后还剩多少相关性

| 合并范围 |   n | S/R 长度 Pearson / Spearman | 组内 rank 相关 | 控制 checkpoint 与 log 完整长度的 partial Pearson | S/R 保留比例 Spearman |
| -------- | --: | --------------------------: | -------------: | ------------------------------------------------: | --------------------: |
| JustRL   |  48 |               0.695 / 0.725 |          0.725 |                                             0.655 |                 0.942 |
| Qwen     | 320 |               0.947 / 0.940 |          0.919 |                                             0.924 |                 0.983 |
| All      | 368 |               0.942 / 0.954 |          0.904 |                                             0.859 |                 0.980 |

### 两两比较：排序接近是否意味着监督位置相同

下表的 ρ 是各 checkpoint 内取秩再去组均值的相关性；Jaccard 和 MAE 使用实际 mask。Qwen 合并保持各批独立校准，Jaccard 按 token 集合汇总，MAE 按回答汇总。

| 信号对    | JustRL 组内 ρ | JustRL Jaccard | JustRL MAE | Qwen 组内 ρ | Qwen Jaccard | Qwen MAE |
| --------- | ------------: | -------------: | ---------: | ----------: | -----------: | -------: |
| P / C     |         0.993 |         98.30% |       65.1 |       0.996 |       98.55% |     24.3 |
| S / P     |         0.983 |         95.61% |      170.2 |       0.978 |       95.22% |     81.5 |
| R / KL    |         0.822 |         91.85% |      322.3 |       0.964 |       94.88% |     87.4 |
| Z / R     |         0.835 |         92.03% |      314.8 |       0.947 |       93.64% |    109.4 |
| S / R     |         0.725 |         86.37% |      554.5 |       0.919 |       91.05% |    156.0 |
| Top16 / R |         0.108 |         77.64% |      954.8 |       0.744 |       84.92% |    271.4 |

等总量后，Qwen 的 S/R 长度排序高度相关，但 update64 降到 0.810；P 和 KL 多数时点更接近 R。JustRL 的 S/R 长度相关仅 0.725，不能套用 Qwen 的结论。S/R 截点 MAE 在 Qwen 为 75–227 tokens，JustRL 为 555 tokens；高相关仍有分配差异。保留比例相关性更高，但共享完整长度分母本身也会制造相关，因此它不能单独作为去长度混杂的证据。

组内 rank 相关先在各 checkpoint 内取秩再去组均值，合并仍按回答数加权。partial Pearson 是线性残差诊断，不证明因果。相关高不代表截点相同，因此同时保留 MAE 和 prefix Jaccard；完整回答长度限制可能造成共同饱和。没有把两个 pair 混为同一模型的训练轨迹，All 仅作描述。

### 图解：先看截点，再看累计总量

长度矩阵回答哪些规则会把相同回答排在前面；散点显示它们是否接近相同截点。

![各 checkpoint 与组内合并的等量截断长度相关矩阵](figures/signal-correlations-length.png)

![实际保留位置的 Jaccard 矩阵](figures/signal-correlations-overlap.png)

Jaccard 直接比较同一回答的 token 位置集合，比相关系数更直接地衡量两套训练 mask 是否相同。

![保留比例相关矩阵](figures/signal-correlations-fraction.png)

完整累计终值可能主要反映回答长度；Qwen S/R 终值 Spearman 为 0.982–0.993，明显高于若干时点的截点相关。这不能代替对预算边界的比较。

![完整回答累计终值的相关矩阵，未做截断](figures/signal-correlations-totals.png)

![相同回答的截点散点](figures/signal-correlations-scatter.png)

![Qwen 不同 checkpoint 的相关性与截点差异](figures/signal-correlations-checkpoints.png)

现有逐 token 数据只覆盖 JustRL 初始 48 条回答和 Qwen 独立 full5 诊断的五批各 64 条。Qwen 的 checkpoint 时点是采集前 update 0/16/32/48/64，不是这些 outer 更新后的 16/32/48/64/80。各批不是相同问题的重复测量，不能把趋势完全归因于模型更新，也不能由相关性推出最终数学准确率。

[完整相关矩阵与逐回答截点](data/signal-correlations.json)另含累计终值 Pearson / Spearman、保留比例、去 checkpoint 均值、控制 log 长度、三档预算及全部匹配残差。复算：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-vllm028/bin/python -m examples.mirroropd.research.studies.rkl_optimizers.signal_correlation_report
```

<!-- signal-correlations:end -->

<!-- entropy-centering:start -->

## P 减不减 entropy：真实同轨迹比较

**同一个数值预算下，减 entropy 明显推迟截断、增加软权重总量；校准到相同硬保留量后，截点差距小得多，但并不完全相同。** 使用本文已有的 JustRL 初始 48 条轨迹（424,364 tokens）与 Qwen full5 每批 64 条轨迹（五批共 1,465,259 tokens）；不重新生成、不训练，不把它们写成当前 R512 软权重运行的轨迹。Qwen outer1–5 是分别在 update0/16/32/48/64 采到的新回答，不是同一批回答的纵向因果对照。

令 $s_i=-\log q_i(y_i)$，对比 $S_t=\sum_{i\le t}s_i$ 与 $P_t=\sum_{i\le t}[s_i-H(q_i)]_+$。不对 token 成本取平均。硬截断均排除首次严格越界的 token；软权重均用当前位置之前的累计量。下列保留率是保留 tokens 总量/生成 tokens 总量，权重比例是权重总量/有效 tokens 数；它们是汇总比例，不是将累计信号替换成 token 均值。

本节的等量目标是 P512，而前节相关性分析匹配 R512。两种目标保留量不同，对应的 S 预算与相关系数不能直接混用。

### 相同 B512：实际影响有多大

| 数据           | 全轨迹 P/S 成本比 | 不减 H 保留率 | 减 H 保留率 | 不减 H 训练均长 | 减 H 训练均长 | 不减 H 权重总量比例 | 减 H 权重总量比例 |
| -------------- | ----------------: | ------------: | ----------: | --------------: | ------------: | ------------------: | ----------------: |
| JustRL initial |            39.25% |         8.25% |      18.58% |             729 |          1643 |               8.13% |            17.32% |
| Qwen outer1    |            66.29% |        44.70% |      59.74% |             738 |           987 |              37.56% |            47.05% |
| Qwen outer2    |            66.16% |        15.38% |      22.60% |             866 |          1272 |              14.25% |            20.21% |
| Qwen outer3    |            62.53% |        17.59% |      26.60% |             963 |          1457 |              15.57% |            23.07% |
| Qwen outer4    |            59.43% |        18.29% |      27.93% |             903 |          1379 |              16.65% |            24.78% |
| Qwen outer5    |            59.68% |        20.12% |      29.69% |            1047 |          1545 |              17.73% |            25.77% |

JustRL 的 B512 硬保留量增加约 2.25 倍，软权重总量增加约 2.13 倍；Qwen 第 5 批对应约 1.48 倍和 1.45 倍。B1024 仍有明显差异：JustRL 硬保留率从 15.54% 变为 34.14%，Qwen 第 5 批从 34.78% 变为 50.89%。这些是同完整轨迹离线计算，不能据此声称数学准确率提高。

### 相同保留总量：不只是换一个 B，但尺度解释了很多

每批单独校准不减 entropy 的一个共享 S 预算，匹配该批 P512 的保留总量；不为每条回答单独调预算。逐回答截点绝对差保留多留/少留的差异，不用净差抵消。

| 数据           | 匹配 P512 的 S 预算 | 逐回答截点平均绝对差 | 截点差 P90 | 截点 Spearman | mask 对称差/完整 tokens |
| -------------- | ------------------: | -------------------: | ---------: | ------------: | ----------------------: |
| JustRL initial |              1239.4 |                104.7 |      212.6 |         0.957 |                   1.18% |
| Qwen outer1    |               746.9 |                 39.2 |      135.3 |         0.978 |                   2.37% |
| Qwen outer2    |               794.0 |                 60.3 |      141.4 |         0.980 |                   1.07% |
| Qwen outer3    |               881.9 |                 83.4 |      212.4 |         0.958 |                   1.52% |
| Qwen outer4    |               857.5 |                 72.0 |      162.7 |         0.971 |                   1.46% |
| Qwen outer5    |               837.4 |                 78.6 |      212.4 |         0.969 |                   1.51% |

匹配残差：JustRL 与 Qwen 前四批为 0，第 5 批为−1 token，保留数阶梯导致不强行补删。JustRL S≈1239 对齐 P512 后，每条截点平均相差 105 tokens；Qwen 需要 S≈747–882，每条平均相差 39–83 tokens。mask 对称差约占 P512 已保留总量的 4.0–6.4%。这些数据表明分配高度相关，但不存在跨 pair、跨 batch 都正确的一个固定倍率；也没有验证两个信号的训练梯度或最终 performance 等价。

### entropy 实际扣掉什么

逐位置有恒等式 $s_i-[s_i-H_i]_+=\min(s_i,H_i)$，因此 $S_t-P_t=\sum_{i\le t}\min(s_i,H_i)$，不能写成 $\sum H_i$。取正操作使低于 teacher 自身平均 surprisal 的位置成本归零；JustRL 有 80.80% 的 token P 成本为 0，Qwen 五批为 84.28–86.33%。少数高 surprisal token 仍承担主要成本，所以成本下降幅度不能从归零 token 比例直接推算。JustRL 全轨迹 P/S=39.25%，Qwen 为 59.43–66.29%。

不减 H 时，teacher 自己的正常不确定性也会消耗预算；例如 q 在 K 个 token 上均匀，正常采样每步的 S 增量是 log K，而 P 增量为 0。减 H 更接近衡量相对 teacher 当前不确定性的异常，但取正后 P 仍不是无偏失配：一般分布即使 student=teacher，P 的期望通常仍大于 0。R 额外扣除的是同一异常函数在 teacher 下的背景期望，再将预期差取正；这与 P 里减 entropy 是不同层次。

对指数权重，同一历史有 $w_t^S/w_t^P=\exp[-\sum_{i<t}\min(s_i,H_i)/B]$。差异沿 prefix 累积，尾部可以被进一步压低；全局归一化仅消除整批总尺度，不能恢复被改变的前后位置相对权重。是否应该移除 entropy，应同时匹配监督量和比较下游表现，不能直接删去 H 还沿用原 B512，再将结果全部归因于筛选质量。

![真实轨迹成本、等预算与等量匹配截点、软权重总量，坐标自适应](figures/entropy-centering.png)

图中每行依次为整条回答累计成本 ECDF、逐回答截点、软权重总量比例；JustRL、Qwen 第 1/5 批分别展示，全部五批和 B128/512/1024 见[逐回答结构化证据与输入 SHA256](data/entropy-centering.json)。图不将累计成本除以长度，不从 0 固定纵轴范围。

CPU 复算：`.venv-vllm028/bin/python -m examples.mirroropd.research.studies.rkl_optimizers.entropy_centering_report`。
<!-- entropy-centering:end -->

## 直接比较：P、Z、R 与 Top-K 的截断到底差多少

**Qwen 上，同样保留总量时，P/Z 与 R 的截点比较接近；Top16 改变的分配更多，但相对完整 rollout 仍是局部变化。** 以下数字来自已有 full5 的五个完整 batch，每批 64 条回答，均为同轨迹离线比较。这里的“R512 目标”由每批 full5 轨迹重放得到，不是另一条 R512 训练运行的历史 mask。

### 规则为何会截在不同位置

| 规则  | 什么会推高累计量           | 截断差异的来源                                                             |
| ----- | -------------------------- | -------------------------------------------------------------------------- |
| P     | 实际 token 的正异常 u(y)   | 不扣正常背景；正常采样也持续消耗预算，受实际 token 波动影响                |
| Z     | 实际 token 的 u(y)−b       | 可正可负；越界前的负增量可抵消正增量，让部分回答留得更长                   |
| R     | 分布期望的 [a−b]₊          | 平均掉实际 token 的抽样波动；负方向清零，因此无法抵消此前累计量            |
| Top16 | overlap<0.7 的位置每次加 1 | 只数低重合事件，不区分事件的概率差幅度；高排名集合接近阈值时也可能改变计数 |

Z 仍在第一次严格越界时永久截断，不会因后续累计量下降而重新保留。P、Z、R 的单位为 nats，Top16 是事件数；即使都叫预算 B，也不能用相同数值来声称相同截断强度。P 与 R 都单调，不代表其截点有固定先后关系；校准阈值后更不能由原始曲线高度直接排序。

### 相同保留总量下，Qwen 的实际差距

每种信号各用一个全 batch 共享阈值，匹配该批 R512 的总保留 tokens。表中是相对 R 的**逐回答截点平均绝对差**，不是平均长度的净差；总量相近时，一些回答多留、另一些少留，净差会互相抵消。

| 采集 outer   | R 平均保留长度 | P 与 R 差 | Z 与 R 差 | Top16 与 R 差 |
| ------------ | -------------: | --------: | --------: | ------------: |
| 1，更新前 0  |         1131.5 |      60.2 |      64.8 |         158.7 |
| 2，更新前 16 |         1623.8 |      95.8 |      93.4 |         352.8 |
| 3，更新前 32 |         1834.3 |      84.5 |     127.6 |         289.9 |
| 4，更新前 48 |         1781.0 |      93.3 |     138.1 |         294.2 |
| 5，更新前 64 |         1950.1 |     145.6 |     123.0 |         261.3 |

长度单位均为 tokens。五批中，P 与 R 的 prefix-token Jaccard 为 **92.80%–95.49%**，Z 为 **92.53%–94.43%**，Top16 为 **80.40%–87.44%**。补充的 KL 与 R 平均差 39–108 tokens，Jaccard 为 93.55%–96.58%。Jaccard 按带回答身份的 token 位置集合计算，定义见下文。

**159–353 tokens 相对完整 rollout 确实不大。** Top16 的截点平均绝对差相当于该批平均完整生成长度的 **5.02%–9.61%**，但相当于平均保留训练长度的 **13.40%–21.73%**。所以它对全部生成内容的改动有限，对实际参与训练的前缀分配有可见影响；不能只报绝对 token 差就说变化巨大，也不能由分配差异推断准确率收益。

这个比例计算的是两套 mask 的对称差；在总量完全相等时，被从原 R mask 中移走的 token 数与新增 token 数各占对称差的一半。它也不是每条回答截点误差比例的等权平均。五批改变了模型和 batch，不能把它们当作五次相同条件的重复试验。

![五批 Qwen 在同 R512 总量下的截点差和重合度](figures/qwen-signal-evolution.png)

### 平均差不代表分布相同

以 outer5 为例，同 R512 总量下，R 的保留长度 p10/p50/p90 为 **1318/1886/2653**，Top16 为 **1485/2012/2304**。Top16 在该批减少较长前缀、补给部分较短前缀，长度标准差从 R 的约 **557** 降到 **363**，分配更集中；这不是所有 batch 的保证，也不代表更集中就更好。逐回答 ECDF 和截点见[同一批的累计形状、长度分布与截点](trajectory-diagnostics.md#同一批的累计形状长度分布与截点)。

同样的规则在 JustRL 上差得更多：匹配 R512 时，P/Z/Top16 与 R 的平均截点差为 **421/315/955** tokens，Jaccard 为 **89.48%/92.03%/77.64%**。因此不能把 Qwen 的接近程度推广到另一个模型对。

### 固定 Top16 B100/200 与匹配预算，是两个问题

在 Qwen 五批中，固定 B100 只留平均 **141–165** tokens，B200 只留 **295–336** tokens；对应保留率为 **2.71%–8.54% / 5.69%–17.86%**。这远比匹配 R512 的约 1132–1950 tokens 激进。要达到 R512 总量，Top16 的共享事件预算实际需要 **851–1228**，不是 100/200。

所以，固定 B100/200 对照主要反映“截断强度不同”；匹配总量对照才主要反映“把训练 tokens 分给谁不同”。P/Z 目前较接近 R，Top16 值得作为分配消融，但谁更有效仍须看训练后的 heldout 和数学分数。Top16 matched-R512 训练已完成，其数学评测结果和覆盖见[checkpoint 准确率](../checkpoint-accuracy/README.md)；P/Z/KL 在此仍只有离线截断证据。

## 固定 R 的四档总保留量：联合比较 KL、R、P、Z 与 Top16

另一组对照沿用 R 的预算 128/256/512/1024，分别产生目标 51,177 / 98,391 / 182,027 / 288,025 tokens（12.06% / 23.19% / 42.89% / 67.87%）。每种规则使用一个共享非负阈值，使整批保留量最近；EOS、首次越界与离散平台保留，不逐回答拟合，不随机补删。

| 规则，匹配 R512 |          阈值 | 保留 tokens（与目标差值） | 与 R 截点平均绝对差 | 与 R 的 prefix token Jaccard |
| --------------- | ------------: | ------------------------: | ------------------: | ---------------------------: |
| P               |     1345.0638 |             182,025（-2） |               421.2 |                       89.48% |
| Z               |      393.0056 |             182,022（-5） |               314.8 |                       92.03% |
| R               |      512.0000 |             182,027（+0） |                 0.0 |                      100.00% |
| KL              |      412.5643 |             182,027（+0） |               322.3 |                       91.85% |
| Top16 η=.7      |      522.0000 |           182,134（+107） |               954.8 |                       77.64% |
| C               |     1066.9271 |             182,028（+1） |               380.1 |                       90.46% |
| 固定 cap        | L=3989 tokens |            182,015（−12） |               439.8 |                       89.04% |

Jaccard=sum min(两规则每条保留长度)/sum max(两规则每条保留长度)，比较带回答身份的 token 位置集合，不是词面 token ID。匹配的是 token 数，不是相同 FLOPs 或墙钟时间。若每条长度都强制相同，prefix mask 就相同，信号没有可比较的分配差异。

### Batch 内截断长度的分布

平均长度接近只说明总量接近，不能代替分布。R512 同总量下：

| 规则       |    p10 |    p50 |    p90 | 标准差 | 完整保留条数 |
| ---------- | -----: | -----: | -----: | -----: | -----------: |
| P          | 2534.2 | 3687.5 | 5012.9 |  942.2 |        11/48 |
| Z          | 2690.5 | 3777.0 | 5181.4 |  967.2 |        11/48 |
| R          | 2698.2 | 3867.5 | 4701.7 |  817.1 |        11/48 |
| KL         | 2753.7 | 3807.0 | 4835.1 |  810.3 |        10/48 |
| Top16 η=.7 | 2673.0 | 3703.5 | 5170.6 |  961.4 |        11/48 |

![同 R128/R512 总量下的 batch 长度分布](figures/signal-batch-lengths.png)

上、下行分别匹配 R128/R512。左图为绝对保留长度 ECDF，中图为每条保留比例 ECDF，右图按完整长度排序看逐条分配；虚线为原始完整长度，所有截点均不超过它。R512 下 R/KL 的绝对长度标准差约 817/810 token，P/Z/Top16 约 942/967/961；这描述该批分布，不能解释为更小方差带来更好训练。

在 R128 的更短目标，旧 P/Z/C 与 R 的重合度为 86.12%/80.57%/86.95%；Z 在 R512 较接近 R 的关系不能推广到所有强度。旧四信号和 fixed cap 的逐回答对照仍见下图：

![P/Z/C/R 与固定 cap 的逐回答截点](figures/signal-matched-cuts.png)

## 固定 Top16/η=0.7，B=100 与 200 实际截多短

在 424,364 个位置上，Top16 平均 overlap=80.33%，18.27% 位置 overlap<0.7。这个全批 token 比例不直接等于每条回答前半段的事件率，因此不能只用 B/18.27% 猜实际截点。

| 计数预算 B | 保留 token 总数 | 保留率 | 平均保留长度 | p10 / p50 / p90          | min / max  | 完整保留 |
| ---------- | --------------: | -----: | -----------: | ------------------------ | ---------- | -------: |
| 100        |          41,694 |  9.83% |        868.6 | 579.0 / 850.0 / 1260.6   | 424 / 1392 |     0/48 |
| 200        |          78,187 | 18.42% |       1628.9 | 1129.5 / 1559.5 / 2198.3 | 755 / 2861 |     0/48 |

两档均将全部 48 条回答截短，没有空 prefix。B 翻倍后总保留量约变为 1.88 倍，不严格翻倍，反映事件率随 prefix 位置变化。

![Top16 固定阈值的长度分布和累计次数](figures/signal-top16-fixed.png)

左图为保留长度的经验累计分布 ECDF，纵轴是长度≤横轴值的回答比例，每条回答等权；中图按完整生成长度排序展示每条截点；右图将每条完整回答位置映到 0…1，再计算累计次数的跨回答中位数与 25%–75% 区间。右图每条回答等权，横轴不是相同的绝对 token 位置，也不表示中位回答沿单一路径经历的计数。

### 让 KL、R、P、Z 匹配同样的两档总保留量

以刚才固定 Top16 的 41,694 / 78,187 tokens 为目标，对其余规则各选一个全 batch 共享阈值：

| 规则 | 匹配 B100 的阈值 | 保留 tokens（与目标差值） | 匹配 B200 的阈值 | 保留 tokens（与目标差值） |
| ---- | ---------------: | ------------------------: | ---------------: | ------------------------: |
| P    |         251.0420 |              41,701（+7） |         508.0284 |              78,183（-4） |
| Z    |          72.8369 |             41,761（+67） |         152.4782 |             78,132（-55） |
| R    |         101.3836 |              41,695（+1） |         197.8989 |              78,187（+0） |
| KL   |          88.7909 |              41,694（+0） |         172.1114 |              78,187（+0） |

![以 Top16 B100/200 总量为目标的统一比较](figures/signal-top16-matched.png)

每行对应一个固定 Top16 目标。左侧 ECDF 比较 batch 内长度分布，右侧展示每条回答相对该 Top16 截点多留或少留多少 token。总量匹配不会迫使每条回答的截点相同，右图保留了这部分分配差异。

## Cumulative：同一回答的曲线与整个 batch 的分布

![KL/R/P/Z 与 Top16 的累计信号](figures/signal-joint-cumulative.png)

两行分别选完整长度上中位数 row-26，以及 R512 匹配下 Top16 与 R 截点差最大的回答；第二行是明确选出的极端例，不代表平均。左列直接画 P/Z/R/KL 的原始累计 nats；中列单独画 Top16 的累计事件数与 100/200 水平线，避免混合单位；右列将各信号除以各自在 batch R512 对照中校准的阈值，1 为严格越界边界，竖线为第一个被排除位置。曲线未平滑，归一化仅用来比较越界位置，不构成相同风险尺度。未截断完整回答的竖线在其末尾 +1。

![Batch 内累计信号的中位数和四分位区间](figures/signal-batch-cumulative.png)

各面板分别保留原始单位。每条完整回答的相对位置插值到共同 201 点网格，再对 48 条回答等权取中位数与 IQR；不会把长回答或到 cap 后的不存在 token 当作后续样本。不同面板纵轴不强行相同，跨信号读数值大小时仍需注意单位与背景。单条路径 raw 图负责显示真实尖峰，batch 图负责展示跨回答差异，二者不能互相替代。

## 局部原语与信号解释

![两条完整轨迹的 u、a、b 与四种累计信号](figures/signal-paths.png)

图 1：左列为连续 64-token 块内的 u(y)、a、b 均值，中列为未归一化的累计信号，右列除以各规则在全 batch 校准的阈值，水平线 1 为越界边界，竖虚线为保留长度。归一化用于比较截点，不代表四种规则有相同单位成本或风险保证。曲线仍画完整生成路径，阈值之后的部分不参与对应的截断训练。

第一条 row-26 按完整长度排序取上中位数（8612 tokens），第二条 row-42 是同总量 R512 对照下 Z 与 R 截点差最大的回答（14782 tokens）；后者是明确的极端案例，不代表平均情况。同一总保留量下，row-26 的 P/Z/C/R 截点为 3238/3325/3244/3473；row-42 为 4557/5516/4591/3921。Z 的负增量抵消让第二条比 R 多保留 1595 tokens，但不能据此说这些额外 token 更有用。

![R512 截点附近逐 action 的原始量](figures/signal-local.png)

图 2：row-42 的 R512 越界位置附近约 192 tokens，未经块平均。左图展示实际 token 的 u、参考背景 b 和 student 期望 a；中图展示实际 u−b 与分布期望 a−b 及其正部；右图为局部累计量除以全 batch 各自阈值。红色竖线标记 R 的第一个被排除 token，位置为保留长度 +1。离线图展示“若使用该规则会保留什么”，没有在此处实际重新生成或训练。

全部 424,364 个 token 的均值为 u=0.43166、a=0.43189、b=0.30928、delta=0.12260、[delta]₊=0.15661 nats。约 35.45% 位置 delta<0；R 丢掉这些负方向，而 Z 允许它们在条件期望上抵消。约 15.25% 位置实际 u>b，少数较大正值与许多负值一起构成 Z；仅看平均 u≈a 不能证明逐位置采样器匹配，相关数据也不能当作独立同分布样本。

## Top-K 敏感性与适用边界

补采后的网格为 k=8/16/32/128，η=0.25/0.5/0.7/0.75；完整结果保存在扩展证据。此前 k8/32/128 的平均 overlap 约 79.87%/80.31%/80.64%，η0.25 低重合位置仅占 0.203%/0.139%/0.089%。即使 B=0、第一次触发就停，仍保留 300,522 / 409,713 / 416,968 tokens，达不到 R512；k128、η0.5 最少也保留 202,384。因此图中不同 η 曲线必须连同总量残差解读，不能全部称为同截断量。

此前 η0.75 匹配 R512 时，k8/32/128 的 token 残差为 +51/−114/−69，截点平均绝对差为 789/1258/1625 token。Top16 η0.7 的 955 位于其间，但这不是训练效果的排名。四档 k 的边界同分率单独记录；本批最高约 0.0031%，并列边界较少。

![不同 k 与 η 的重合及截点敏感性](figures/signal-topk-matched.png)

上行只为显示变化做 64-token 块平均，所有阈值事件仍在原始逐位置数据上判定；下行相对 R512 的截点差必须结合残差。补充的累计计数图如下：

![不同 k 与 η 的累计次数](figures/signal-topk-counts.png)

Top-K 不按概率质量加权，分布差异可以很大而集合相同。其 c、R、KL 都是在实际路径上比较分布；P/Z 才直接依赖抽中的 yᵢ。不能把它们一律称为实际 token 异常。

## 这些比较能支持什么

**最接近的一组是 P/C，其次是 S/P；它们不是独立的“全新失配指标”。** 两个 pair 都显示这两对截点排序很接近，与前述逐位置恒等式一致。尽管如此，只要背景随回答变化，总量校准后仍可能改变监督位置；本页用 Jaccard 和 MAE 检查这一点，不将接近直接写成等价。

**如果目标是近似 R，Qwen 的 KL 更接近，JustRL 的 Z 和 KL 相对较近。** Qwen 组内截点 rank 相关 R/KL≈0.964、R/P≈0.956、R/Z≈0.947、R/S≈0.919；JustRL 对应 R/Z≈0.835、R/KL≈0.822、R/P≈0.787、R/S≈0.725。这个排序随模型对、预算和时点变化：JustRL 的 Z 在更短 R128 目标下没有保持 R512 的重合优势，不能宣布某个替代信号普遍最佳。

**Top16 是分配上更不同的消融。** 其与 R 的组内截点相关在 JustRL 约 0.108，Qwen 约 0.743；不同不自动意味着更好，也可能来自排名边界、忽略概率幅度或阈值饱和。固定 Top16 B100/200 与 matched-R512 必须作为不同强度问题报告。

R 的优势是单调且去掉 teacher 自采样背景；弱点是只看一个正向期望差。Z 更直接反映实际路径，但受抽样波动、负信用和首次越界影响。C 通过取正保持单调，却重新引入正常背景。S 最简单，但惩罚正常不确定性。选择要先明确想限制的是实际路径异常、分布偏移，还是训练监督总量，不能仅凭曲线平滑或相关系数选定“可靠 teacher”位置。

下一步有判别力的训练对照是：S 硬截断匹配同批 R512 的硬保留量；S 软加权匹配同批 R512 的原始权重总量，保持原目标分母；初始化、optimizer 更新数与 fixed heldout 分别在各 pair 内一致。它检验去掉 entropy／teacher 背景后筛选机制是否仍有效。硬、软两个目标不能混用；具体执行状态不由本页离线统计代替。

还可比较 Z/C、KL 与固定 cap 的等量训练，但它们在本页只有离线证据，不能写成已完成实验。正式 Qwen 截断、Top16 训练与结束行为见[Qwen 硬截断](qwen-hard-budget.md)；已有软权重训练见[结果分析](reweight-analysis.md)；数学准确率见[checkpoint 评测](../checkpoint-accuracy/README.md)。非连续 token mask 的方法另见[梯度筛选调研](../../../literature/learning-signal/token-gradient-selection.md)和[算法推导](../../../theory/token-gradient-mask.md)，本页这些标量不能直接恢复参数梯度对齐。

## 复算与证据

Teacher-P 指数权重的预览只读取保存数组，不加载模型：

```bash
.venv-vllm028/bin/python -m examples.mirroropd.research.studies.rkl_optimizers.teacher_excess_weight_report \
  --root runs/prefix-budget-followup-20261201 \
  --output examples/mirroropd/docs/experiments/reuse-budget/prefix-budget/figures/teacher-excess
```

逐回答 R 路径分析不加载模型，使用 PyArrow 24.0.0 读取保存的 Parquet，在 CPU 上生成全部图册：

```bash
.venv-vllm028/bin/python -m examples.mirroropd.research.studies.reuse_budget.signal_path_trends \
  --source runs/prefix-budget-followup-20261201/qwen4bi-full5-signals-top16/checkpoints/prefix-statistics \
  --output examples/mirroropd/docs/experiments/reuse-budget/prefix-budget/figures/individual-r
```

`signal_path_trends.py` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/signal_path_trends.py`) 检查每批 64 条唯一完整轨迹、数值有限性和固定窗口总量守恒。分析没有重新生成或更新模型，也没有用 token 均值替代累计量。

CPU 复算联合图、ECDF、四档 R 总量以及 Top16 固定 100/200 的对照：

```bash
.venv-vllm028/bin/python -m examples.mirroropd.research.studies.reuse_budget.topk_signal_report analyze \
  --source runs/prefix-budget-followup-20261201/top16-signal-priority/justrl-replay \
  --output runs/prefix-budget-followup-20261201/top16-signal-priority/justrl-report-v2 \
  --expected-batches 1
```

`topk_signal_report.py` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/topk_signal_report.py`) 的 collect 需要受调度保护的 GPU；analyze 不加载模型。Qwen 使用其 `checkpoints/prefix-statistics` 为 source，`--expected-batches 5` 检查五个 outer，每个 outer 必须有 64 条不重复完整回答。来源、label SHA 和补采一致性在[扩展证据](data/signal-topk-comparison.json)；图中的选样及所有逐回答截点同样可查，不把完整逐 token 明细复制到 Git。

Qwen 五批离线分析与本文图表可在 CPU 上复算：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv-vllm028/bin/python -m examples.mirroropd.research.studies.reuse_budget.topk_signal_report analyze \
  --source runs/prefix-budget-followup-20261201/qwen4bi-full5-signals-top16/checkpoints/prefix-statistics \
  --output runs/prefix-budget-followup-20261201/top16-match-priority/qwen5-report-published \
  --expected-batches 5
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv-vllm028/bin/python -m examples.mirroropd.research.studies.reuse_budget.qwen_signal_summary \
  --root runs/prefix-budget-followup-20261201 \
  --analysis runs/prefix-budget-followup-20261201/top16-match-priority/qwen5-report-published \
  --output examples/mirroropd/docs/experiments/reuse-budget/prefix-budget
```

`Qwen 发布脚本` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/qwen_signal_summary.py`) 核对完成状态、五批来源 SHA、固定 heldout 身份和已完成 outer 后生成图表；[Qwen 证据](data/qwen-signal-comparison.json)包含各 arm 的五个共同观察点与完整离线截点数据。

旧八列图可用 `prefix_signal_report.py` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/prefix_signal_report.py`) 按原入口复算。当前接口与数值合同见[配对统计架构](../../../infra/architecture/prefix-statistics.md)和[训练前缀执行](../../../archive/engineering/architecture-snapshots/prefix-execution.md)。

后续非连续监督选择的文献依据见[梯度选择调研](../../../literature/learning-signal/token-gradient-selection.md)，算法定义见[任意 token mask](../../../theory/token-gradient-mask.md)。已有标量信号不能直接恢复参数梯度对齐，新方法尚无本页模型上的训练结果。

R 权重预览复算：

```bash
.venv-vllm028/bin/python examples/mirroropd/research/legacy/rkl_optimizers/teacher_excess_weight_report.py \
  --root runs/prefix-budget-followup-20261201 \
  --output examples/mirroropd/docs/experiments/reuse-budget/prefix-budget/figures/teacher-excess \
  --signal r --budget 512
```
