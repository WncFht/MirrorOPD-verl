# 从预训练 token 选择到梯度对齐蒸馏

本文先梳理外部研究，再界定任意 token mask 的研究空间。**按梯度对齐选择训练单元、对任意位置施加 loss mask、用低维梯度特征降低成本，都有明确先例。** 对 MirrorOPD 更具体的问题是：在固定学生轨迹的 full-vocab reverse-KL 下，能否用可承受的梯度效用估计，选出比相同 token 预算的前缀更有效的监督位置？数学建模见[任意 token mask 的梯度效用](../../theory/token-gradient-mask.md)，仓库接入取舍见[实施提案](../../../.agents/notes/proposed/architecture/2026-12-02-梯度效用TokenMask.md)。

调研日期为 2026-12-02。下文覆盖 19 篇一手论文；[来源清单](data/token-gradient-selection-sources.json)记录实际读取的版本、URL 和原始 HTML 哈希。ADWIN 阅读正文、算法和附录 A/B；Ren、Grad-Match、GLISTER、CRAIG、LESS、Rho-1、RHO-LOSS、DoReMi、DoGE 阅读核心方法章节；TracIn 阅读一阶推导与投影附录；PCGrad、GEM、SelecTKD、ToDi、NAT、TSD-KD 阅读相应更新或选择方法。TRAK 和 FastOPD 主要核对摘要、框架及相关段落，未逐条复核全部理论证明。没有复现这些论文的代码、吞吐或结果；这也不是穷尽检索。

阅读顺序：[ADWIN](#adwin-究竟保证什么) → [早期梯度选择](#梯度对齐与子集匹配的早期工作) → [预训练](#预训练已经怎样筛-token-和数据域) → [LLM-influence](#llm-中的-influence-与低成本近似) → [蒸馏及-rl](#蒸馏与-rl-中已有的-token-选择) → [方案取舍](#这些证据怎样约束我们的方案)。

## ADWIN 究竟保证什么

用户指定的 [ADWIN: Adaptive Windows for Horizon-Aware On-Policy Distillation](https://arxiv.org/abs/2605.28396)，所读 v1，研究的是**同步训练窗口的选择**。§4 的同步路径只生成并监督短前缀；异步路径把少量未完成前缀延伸为完整轨迹，返回后审计候选 prefix 与 full 方向的 cosine，选达到阈值的最短窗口。它没有对所有位置逐 token 挑选非连续 mask。

### 理论：方向效用，而不是“长位置一定坏”

§3.2 和附录 A.2 在局部二次模型中设目标梯度为 $g$、正定曲率近似为 $M$，把 $d$ 定义成参数变化 $-\alpha d$ 中的正向量。优化步长后，方向效用为

$$
U_M(d)=\frac{[g^\top d]_+^2}{2d^\top Md}.
$$

相对于最佳方向 $M^{-1}g$，效用是正部的 $M$-cosine 平方。只有当 full 方向近似 $M^{-1}g$ 时，才能进一步把 prefix/full 的 $M$-cosine 平方当作相对效用。**普通 SGD 梯度、自然梯度、实际 AdamW 位移不是同一个对象。** 这不是“对 full 原始梯度 cosine 高，就必然保留相同任务正确率”的定理。

§4.2 定义 $\mathrm{SNR}=\rho^2/(1-\rho^2)$，以 SNR≥1 得到 $\rho^*=\sqrt2/2$。这里的 SNR 是对方向分解的几何读法，并非估计出来的随机梯度信噪比；0.707 是其窗口判据，不是 token mask 的通用阈值。正文称经 forward 评估 probe 方向，但未充分说明精确参数梯度表示与获取方式，不能据此宣称完整梯度 cosine 只需一次普通前向。

### 估计目标与本项目的区别

§2/附录 A.1 使用 sampled-token log-ratio 与 score function，$\gamma=0$ 丢弃 future costs；附录明确承认这是 sequence-KL gradient 的有偏近似。本项目当前 Qwen 配置则在冻结采样历史上精确求和 full-vocab conditional RKL，见[固定前缀目标](../../theory/fixed-prefix.md)。消除当前动作抽样误差，不会自动补回状态访问分布的导数。

§3.1 的 top-k survival 检查**实际采样 token 在 teacher 下的排名**；我们已有 Top16 信号比较的是**学生和教师的 TopK 集合交集**。两个 top-k 不能混用。§6 指出 batch 聚合后的 micro alignment 通常高于逐样本 macro，附录还讨论 prefix 更新能改善后段；这些证据支持信号冗余，不支持“后段都不可学”。论文局限性也明确列出 final-answer、proof closure、代码可执行性等后段需求。

### 成本解释

ADWIN 声称的最高 4.1× 是论文设置中的端到端训练 FLOPs 加速，包含早停生成。异步 full probes 仍消耗 GPU，只是减少同步关键路径阻塞。我们若完整生成、完整评分后再挑 mask，不能回收已花掉的 rollout 成本；有关 horizon 方法的更完整对照见[生成与监督长度](rollout-horizons.md)。

## 梯度对齐与子集匹配的早期工作

下表的“训练单元”决定了其结论怎样迁移到 token：从样本变为位置在数学上可行，在计算图和分布权重上却不免费。

| 工作                                                                                              | 实际选择或修改什么                                                 | 对本问题最有用的区别                                                             |
| ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | -------------------------------------------------------------------------------- |
| [Ren et al., Learning to Reweight Examples, 2018](https://arxiv.org/abs/1803.09050)，v3，§3.1–3.3 | 用小型干净验证集的一步 meta-gradient，给训练样本分配非负归一化权重 | 一步近似直接产生训练/验证梯度内积的正部；验证方向是外部目标，不是当前 batch 共识 |
| [CRAIG, 2019/2020](https://arxiv.org/abs/1906.01827)，v3，§3                                      | 用有代表性的加权 coreset 近似 full gradient，优化梯度距离上界      | 梯度覆盖与代表性很重要；不等于把所有正对齐单元按大小排序                         |
| [GLISTER, 2020/2021](https://arxiv.org/abs/2012.10630)，v4，Online Meta Approximation             | 选使一步训练后验证损失改善的子集，使用 Taylor 和 greedy 近似       | 从目标改善推导选择，且子集边际效用随已选集合变化                                 |
| [Grad-Match, 2021](https://arxiv.org/abs/2103.00123)，v2，§2–4                                    | 用 OMP 找子集和权重以匹配训练或验证梯度                            | 直接约束聚合梯度误差；last-layer、按类、按 batch 近似降低代价                    |
| [GEM, 2017](https://arxiv.org/abs/1706.08840)，v6，§3                                             | 将当前梯度投影到不增加历史任务损失的一阶约束集合                   | 不是丢样本；说明多个保护目标需要多个约束，单一总梯度不保护每个任务               |
| [PCGrad, 2020](https://arxiv.org/abs/2001.06782)，v4，§3                                          | 对任务梯度做冲突投影                                               | 冲突、范数失衡和曲率共同影响优化；负内积本身不证明数据无价值                     |

Ren 的推导尤其直接。把候选权重暂置零，令 $\theta'(\epsilon)=\theta-\alpha\sum_i\epsilon_i g_i$、$G_v=\nabla L_v(\theta)$，则

$$
-\left.\frac{\partial L_v(\theta'(\epsilon))}{\partial\epsilon_i}\right|_{\epsilon=0}
=\alpha G_v^\top g_i.
$$

论文对其正部归一化。其自动微分实现需要额外 train/validation forward-backward 和 backward-on-backward；§3.3 估计约为普通训练的 3×，这个数字是作者的实现描述，不是我们栈上的测量。因此“把内积转为普通权重训练”有旧先例，但“便宜地得到所有 token 的精确分数”仍需独立解决。

Grad-Match 的目标示意为 $\min_{S,w}\|\sum_{i\in S}w_i g_i-G_{\mathrm{ref}}\|$，含正则和预算约束。若所有高分 token 都朝同一个窄方向，简单 top-K 会选得重复，而 gradient matching 会关心还没覆盖的残差方向。其凸优化收敛条件和误差界不能直接当作 Qwen 非凸训练保证。

## 预训练已经怎样筛 token 和数据域

### RHO-LOSS：先问“什么值得学”

[Prioritized Training on Points that are Learnable, Worth Learning, and Not Yet Learnt](https://arxiv.org/abs/2206.07137)，所读 v3，§3，通过目标 holdout loss 改善推导 reducible loss，实用近似是当前模型 loss 减去 reference/irreducible loss。它针对样本选择，明确反对只选最高 loss：高 loss 可能来自不可学噪声，也可能偏离目标分布。

这与梯度对齐在目标上相近，都试图预测“训练它能改善什么”；**loss 差并不是参数梯度内积的恒等式**。将我们的 P/R/KL 直接称作可学习性也缺少这一步验证。

### Rho-1：任意 token mask 已用于语言预训练

[Rho-1: Not All Tokens Are What You Need](https://arxiv.org/abs/2404.07965)，所读 v4，§2.2，以高质量数据训练 reference，逐 token 计算

$$
e_i=\ell_{\theta}(y_i\mid h_i)-\ell_{\mathrm{ref}}(y_i\mid h_i),
$$

再在 batch 中选择 excess loss 最大的一部分位置，只对这些位置计算 CLM loss。其公式 (4)–(5) 是**非连续的 token loss mask**，不是只保留一个 prefix。其 reference 用于指定期望数据分布，选择的是 sampled label 的 CE 差，不是 full-vocab RKL 的参数梯度效用。

这直接支持任意位置筛选的可训练性：保留完整上下文，mask 掉该位置的监督。它不支持按 mask 比例等比减少 Transformer FLOPs，也不保证适合我们 OPD 的最优筛选规则。

### DoReMi 与 DoGE：excess loss 和梯度对齐是两条不同路线

[DoReMi](https://arxiv.org/abs/2305.10429)，所读 v4，§2，先训练 reference，再以 proxy 和 Group DRO 更新数据域权重。它先算逐 token 正部 excess loss，再聚合为域分数，最后把平均域权重用于大模型。**它最终调节的是域采样比例，不是每个 token 的 mask，也不是梯度对齐算法。**

[DoGE: Domain Reweighting with Generalization Estimation](https://arxiv.org/abs/2310.15393)，所读 v2，§2，反而直接与用户设想同源。设域梯度为 $g_j$，其 generalization score 为

$$
W_j=\left\langle g_j,\sum_d g_d\right\rangle.
$$

一步 Taylor 近似加熵镜像正则得到乘法权重更新 $\alpha_j'\propto\alpha_j\exp(\eta W_j/\mu)$。目标既可以是所有域的等权平均，也可以是独立 OOD 域。论文用另一批均匀域样本估计目标总梯度，并讨论参数模块子集近似。

DoGE 公式 (6) 将 $W_j$ 拆成自身范数平方和跨域内积。自身项对优化含该域的总体 loss 有正当意义，但不能被解释成独立泛化证据。映射到我们的 token 时，应同时报告 in-batch 方向和按 prompt 分组的 out-of-fold 方向，避免用“梯度很大所以与含自身的总梯度很像”证明信号可迁移。

这三篇给出明确先例链：**Rho-1 证明 token mask 形式早已存在；DoGE 给出预训练中的总梯度对齐；两者组合的具体 OPD 估计器仍需研究。**

## LLM 中的 influence 与低成本近似

[TracIn](https://arxiv.org/abs/2002.08484)，所读 v3，§3.2–3.3，把训练点对目标点 loss 的影响近似为沿训练 checkpoint 累加的学习率加权梯度内积。实际参数位移可以替换 SGD 更新得到一阶 loss change，但不同 optimizer 的逐点 attribution 并不自动相同。附录 E/F 讨论随机投影，以及全连接层梯度的结构；这是做 compact gradient features 的早期依据。

[TRAK](https://arxiv.org/abs/2303.14186)，所读 v2，框架与算法使用随机投影梯度及核近似做 attribution。它关心模型输出由哪些训练数据造成，包含其自身的线性化和归因模型，不是原样拿 projected cosine 选择 token 的保证。本次仅作高效梯度特征的相邻路线，不将其结果当作在线筛选性能证据。

[LESS: Selecting Influential Data for Targeted Instruction Tuning](https://arxiv.org/abs/2402.04333)，所读 v3，是最需要仔细对照的 LLM 先例：

- §3.1 用训练点引起的 Adam 更新与目标梯度对齐，指出 SGD 内积不足以表征 Adam influence。
- **§3.2 明确提出更细粒度地选择 token 可能更好，但因逐 token influence 获取昂贵，实际选择序列。** 这一思想本身不能声称首次提出。
- 序列平均梯度随长度变化；它用 cosine 缓解长度偏好。我们若比较单位置的效用，dot 与 cosine 分别优化下降贡献和纯方向，不能无条件照搬长度校正。
- §4 用 LoRA warmup、随机投影梯度 datastore 和少量目标任务示例选择 instruction；不是零成本 forward-only，也不是训练途中每 outer 刷新非连续 token mask。

投影能减小**存储和比较**成本，不会自动消除**获取逐 token 全参数梯度**的成本。把每 token backward 得到的巨型梯度再压缩，对我们的长序列仍不可行。可行方向是利用解析输出头结构，或用 JVP 同时得到所有 token 的方向导数；二者的精确对象和栈支持不同，见[推导](../../theory/token-gradient-mask.md)。

## 蒸馏与 RL 中已有的 token 选择

| 工作                                                                                                      | 信号与实际操作                                                                                    | 和我们想做的区别                                                                       |
| --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| [SelecTKD](https://arxiv.org/abs/2510.24021)，v2，§4                                                      | student 提议 token，teacher 以 greedy Top-k 或 Spec-k 验证；验证权重 detach，拒绝位置 mask 或降权 | 已有任意位置的蒸馏 mask；依据相容性而非参数效用，Top-k 也不是集合交集                  |
| [ToDi](https://arxiv.org/abs/2505.16297)，v2，§4                                                          | 按师生概率比在每个**词表维度**混合 FKL/RKL，权重 detach                                           | “token-wise”主要指一个状态内的词表项；不是选择序列上哪些位置监督                       |
| [TSD-KD / Explain in Your Own Words](https://arxiv.org/abs/2603.13260)，v1，§3.1–3.3                      | 候选重排、师生不确定性差的软 gate，以及选择性熵正则                                               | 已有学生中心的选择性监督，但没有我们的全参数共识分数                                   |
| [NAT: Not All Tokens are Needed](https://arxiv.org/abs/2603.06619)，v1，§3–4                              | 对 GRPO token 随机保留，用 Horvitz–Thompson 逆保留率权重；随机 token 或随机 prefix                | 其主要目标是保持原梯度期望，不是有意删掉低效用方向；无偏 gradient 不等于无偏 Adam 更新 |
| [Fast and Effective On-policy Distillation from Reasoning Prefixes](https://arxiv.org/abs/2602.15260)，v1 | 短学生 prefix 上蒸馏，并提早结束生成                                                              | 是 prefix 与成本基线，不是任意 token mask；论文加速包含 rollout 节约                   |

NAT 明确指出任意 token mask 通常保留完整 causal forward；论文对 backward 节约的描述也需要结合实际 kernel 验证，普通 dense autograd 不会因为部分 loss 为零就按比例少跑所有层。我们已有 prefix 裁剪物理缩短输入，任意 mask 需要保留上下文，两者不是只换一列指标就能公平计时。

## 这些证据怎样约束我们的方案

从文献看，候选算法应先明确以下三个选择，而不是先堆 signal：

1. **目标是什么。** 逼近 full OPD gradient（CRAIG/Grad-Match），提高独立目标 batch 的 loss 改善（Ren/GLISTER/DoGE/LESS），或以 HT 抽样保持原梯度期望（NAT），是不同问题。若要有意删掉方向，不能同时声称无偏复现 full。
2. **效用算在哪个空间。** full parameter、某些层、输出头、logits 和随机 sketch 不等价。优先用全参数小样本诊断校准便宜 proxy；没有校准，head agreement 不能写成全模型 agreement。
3. **预算节约哪里。** 生成完整轨迹后做非连续 loss mask，最直接改变的是监督分配和词表输出头工作量；稀疏性不会自动消除长上下文 Transformer。要报告选择、评分和通信的额外成本，以及整个 outer 的净成本。

首个可检验命题可以收窄为：**在相同轨迹、相同实际保留 token 数和优化步数下，按跨 prompt 的梯度效用选任意位置，是否比 R512 prefix、相同位置分布的随机 mask、以及只按梯度范数选位置更有效？** 再分别检验是否改善自然结束和长回答截断，而不先假定 EOS 是现有结果差异的唯一原因。

这个具体组合尚未在上述核对的论文中确认被完整采用；不把有限调研当成 novelty 保证。现有 P/Z/R/KL/Top16 数据没有保存完整逐位置参数梯度、输出头梯度特征或训练位移下的 paired loss，因此不能仅凭这些标量复算对齐分数；保存的完整 token IDs、teacher hidden 和模型 checkpoint 使重新评分成为可能，仍需要新的模型计算。
