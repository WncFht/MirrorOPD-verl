# 条件梯度估计与控制变量

本篇汇集固定前缀下的 baseline、稀疏支持、头尾分解与离策略残差估计。基础目标由[OPD 目标篇](fixed-prefix.md#objectives)定义，完整词表的计算图由[Full-vocab 篇](fixed-prefix.md#graphs)维护。符号遵循[统一约定](符号约定.md)。

论文公式与数学边界从原[估计器对照](../literature/learning-signal/2026-10-21-OPD学习信号与梯度估计器对照.md)迁入；其固定版本源码审计、实验配方和资源比较保留在原文。以下方法表中的本项目定位是研究设计，不代表已经完成端到端效果验证。

## 1. 统一符号与比较轴

固定外层 $k$、内层 $n$，简写 $p=p_{k,n}=p_\theta$、$q=q_k$。$q$ 仅指冻结锚点，不再用于教师；$m_k$ 保留给 MirrorOPD 的目标教师。沿用固定前缀文档：$p_\theta$ 是当前 student，$T$ 是冻结 teacher，$\beta$ 是生成轨迹时的行为分布。给定前缀 $s$，定义成本、reward 与 score：

$$
\ell_i=\log\frac{p_\theta(i\mid s)}{T(i\mid s)},\qquad
r^{\rm cur}_i=-\ell_i,\qquad
\psi_i=\nabla_\theta\log p_\theta(i\mid s).
$$

本文的默认目标是条件 reverse KL；局部标量 $K(s)=K(p,T;s)$ 对应核心稿 $J_{0,\eta}(p;T)$。$g(s)$ 是参数梯度（即 $g_{k,n}$），不是核心稿概率空间中的 $g_k=-\mathcal A_k$：

$$
K(s)=\sum_i p_i \ell_i,\qquad
g(s)=\nabla_\theta K(s)=\sum_i p_i \ell_i \psi_i.
$$

最后一个等式利用 $\sum_i p_i \psi_i=0$；完整推导与 stop-gradient 写法见[OPD 目标篇](fixed-prefix.md#objectives)。以下“无偏”“零方差”均指固定 $s,\theta$ 时对 next-token 抽样而言，不包含前缀分布的导数，不表示整段训练没有数据噪声。Teacher/student 必须共享 token-ID 语义；相同词表大小本身不足以保证对应关系。

| 比较轴                  | 选项                                                   | 是否改变目标                                         |
| ----------------------- | ------------------------------------------------------ | ---------------------------------------------------- |
| 散度方向                | reverse KL、forward KL、JSD 或混合                     | 通常改变                                             |
| 动作维度的积分方式      | 一个 sampled token、多个局部候选、精确求和             | 合法估计器可保持同一目标                             |
| 稀疏支持集              | teacher top-k、student top-k、独立于本次动作的其他集合 | 用于截断 loss 时通常改变；用于完整无偏估计时未必改变 |
| 头尾处理                | 丢尾、支持内归一化、尾桶、随机尾部修正                 | 决定目标偏差与方差                                   |
| 控制变量                | 标量 KL baseline、向量尾桶控制、条件尾部 score 控制    | 正确构造时保持期望梯度                               |
| 轨迹复用                | 一次更新、多 epoch、离线缓存                           | 涉及行为 IS 和适应有限缓存的问题                     |
| 位置权重与 teacher 来源 | token 选择/加权、多 teacher、特权上下文、自蒸馏        | 是另一个实验因素，不能混成估计器效果                 |

GKD 可以在 student 轨迹上直接优化不同散度；MiniLLM 的单步分解也包含词表求和。因此“on-policy”描述轨迹来源，并不自动指定 reverse KL 或 sampled-token。[^gkd][^minillm]

## 2. 方法总表

下表固定 reverse-KL 参照，假定未截断的当前 student 抽样。需要 tail mass 或 sampled score 的稀疏方法仍需要完整归一化的 student 概率；仅支持内归一化 KL 是可省去全词表 normalizer 的特例，但它改变了目标。$O(K_{\rm head})$ 指保留的监督项或反馈宽度，不代表整个 transformer/LM head 的计算复杂度。

| 方法                   | Teacher 必需信息                            | 条件目标/梯度                                     | 动作抽样噪声                   | 本项目定位                       |
| ---------------------- | ------------------------------------------- | ------------------------------------------------- | ------------------------------ | -------------------------------- |
| Sampled-token          | $T_a$                                       | $\ell_a \psi_a$，期望为 $g$                       | 有                             | 最便宜的参照                     |
| vOPD，full baseline    | $T_a$ 与全词表 KL 所需信息                  | $(\ell_a-K)\psi_a$，期望为 $g$                    | 仍有                           | 判断精确 baseline 的效果         |
| vOPD，top-k baseline   | $T_a$、固定集合 $S$ 上的 $T_i$              | $(\ell_a-C_S)\psi_a$，期望为 $g$                  | 仍有                           | 低通信成本的优先候选             |
| 直接截断 top-k rKL     | $S$ 上的 $T_i$                              | 对 $\sum_{i\in S}p_i\ell_i$ 求导                  | 无动作抽样噪声，但偏离 $g$     | 有偏对照，需写清是否停止系数梯度 |
| 支持内归一化 top-k rKL | $S$ 上的 $T_i$                              | $\mathrm{KL}(p(\cdot\mid S)\Vert T(\cdot\mid S))$ | 同上                           | TA-OPD 的主要负对照              |
| TA-OPD                 | teacher top-k 的完整归一化概率              | top-k + tail 桶的粗粒度 rKL                       | 无动作抽样噪声，但偏离完整 rKL | 检查尾部总质量的作用             |
| HETS / 同类 TT-OPD     | $S$ 上的 $T_i$ 与 $T_a$                     | 头部精确梯度 + sampled 尾部梯度                   | 有，期望为 $g$                 | ResOPD 的必要结构对照            |
| ResOPD                 | teacher top-k 与 $T_a$                      | 粗粒度梯度 + 随机向量残差                         | 有，期望为 $g$                 | 尾部控制变量候选                 |
| SC-TA                  | teacher top-k 与 $T_a$                      | 粗粒度梯度 + 条件尾部 log-ratio 修正              | 有，期望为 $g$                 | 应与 ResOPD 并列比较             |
| Full-vocab rKL         | 全分布，或可精确重建的 hidden states + head | 直接计算 $K$ 与 $g$                               | 给定前缀时为零                 | 数学参照；应使用流式实现         |
| 多候选 Monte Carlo     | 每个候选的 $T_{a_j}$                        | 平均多个合法 sampled 梯度                         | 独立抽样时随候选数下降         | 预算匹配的补充对照               |

Teacher top-k 与 student top-k 不能混记为同一配方。原版 vOPD 使用 **student top-k**；ResOPD 的 payload-matched vOPD 使用 **teacher top-k**。TA-OPD 指用户给定仓库中的 **Tail-Aware** 方法；另有同名的 Teachability-Aware OPD，属于位置选择问题，不是这里的尾桶方法。[^vopd][^taopd][^resopd]

## 3. Sampled-token 与 KL baseline

### 3.1 Baseline 的符号与无偏性

使用成本形式，令 $C(s)$ 为与本次 sampled action 无关的标量，则

$$
\widehat g_C=(\ell_a-C(s))\psi_a,\qquad a\sim p.
$$

由于 $\mathbb E_p[\psi_a]=0$：

$$
\mathbb E_p[\widehat g_C]
=\sum_i p_i \ell_i \psi_i-C(s)\sum_i p_i \psi_i=g.
$$

vOPD 取 $C=K$。换回 reward 形式，baseline 是 $b_{\rm base}=-K$，advantage 是 **$r^{\rm cur}-b_{\rm base}=r^{\rm cur}+K$**，不是 $r^{\rm cur}-K$。在 $p=q_k$ 且 $\kappa=0$ 时，$K=K_T(q_k,T)$，$r^{\rm cur}+K=\mathcal A_k$。离开锚点后，当前 KL baseline 是 $K(p,T)$，不能继续记成整轮冻结的 $K_T$；其中心化算子是 $C_p$，不是 $C_q$。这里的“value”是当前前缀下单个 next-token reward 的期望，不是另外训练一个预测完整未来回报的 critic。实现时 baseline 与 reward 系数均 detach，只让梯度经过 sampled log-prob 或 ratio。[^vopd]

只要 baseline 不依赖本次动作，即使它近似不准，也不会改变上述期望。原版 top-k baseline 为

$$
C_S=\sum_{i\in S}\bar p_i\log\frac{\bar p_i}{\bar T_i},\qquad
\bar p_i=\frac{p_i}{\sum_{j\in S}p_j},\quad
\bar T_i=\frac{T_i}{\sum_{j\in S}T_j}.
$$

原论文的 $S=\mathrm{TopK}(p)$；为共享稀疏反馈，可以另做 $S=\mathrm{TopK}(T)$ 的实验，也可将 TA 的粗粒度 KL 仅作为 detached scalar baseline。它们保持该无偏身份，但不等于原版 student-top-k baseline，方差与效果需要重新测量。

不能用同一个 sampled token 的 $\ell_a$ 当作 $C(s)$，否则梯度直接归零。也不能将 sampled token 临时并入支持集后，未经推导就宣称 baseline 独立于动作。正确做法是固定 $S$，额外返回 $T_a$，但不让 $a$ 改变 baseline 的定义。

### 3.2 Baseline 不保证处处降低方差

对于给定参数空间中的梯度，最小化协方差迹的成本 baseline 是

$$
C^*(s)=\frac{\mathbb E_p[\ell_a\lVert \psi_a\rVert^2]}
{\mathbb E_p[\lVert \psi_a\rVert^2]}.
$$

推导是将 $\mathbb E[(\ell_a-C)^2\lVert \psi_a\rVert^2]-\lVert g\rVert^2$ 对 $C$ 求导并令其为零。$K=\mathbb E_p[\ell_a]$ 一般不等于 $C^*$；KL baseline 的收益是有条件的，不是逐前缀的普遍定理。我们的二分类 CPU 反例 $p=(0.9,0.1)$、$T=(0.5,0.5)$ 中，logit 梯度协方差迹从约 0.348 增至 0.556。该反例不否定论文的实测收益，只限定能作出的保证。

有行为 IS 时，$\widehat g=w_a(\ell_a-C)\psi_a$，$w_a=p_a/\beta_a$；baseline 项仍在期望下消失。此时最优 baseline 的权重变为 $\beta_aw_a^2\lVert \psi_a\rVert^2$，更不能直接声称精确 KL 是最优选择。PPO clip、ratio clamp、按动作筛选或 NoIS 会破坏这套简单的零均值论证。

## 4. Top-k、TA-OPD 与随机尾部修正

令 $S$ 是固定支持集，默认取 teacher top-k，定义

$$
p_S=\sum_{i\in S}p_i,\quad T_S=\sum_{i\in S}T_i,\quad
\tau_p=1-p_S,\quad\tau_T=1-T_S,\quad \ell_{\rm tail}=\log\frac{\tau_p}{\tau_T}.
$$

### 4.1 直接截断、归一化与 TA 是三个目标

直接截断 $\sum_{i\in S}p_i\ell_i$ 不一定非负；普通 autograd 还产生 $\sum_{i\in S}\nabla p_i$，因为子集质量不恒等于 1。因此它与 stopped-coefficient 的头部梯度 $g_{\rm head}=\sum_{i\in S}p_i\ell_i \psi_i$ 也不相同。

支持内归一化 KL 只比较头部条件分布，丢失 $p_S,T_S$ 的质量匹配。TA-OPD 保留真实 top-k 概率，并补一个 tail 类别：

$$
K_{\mathrm{TA}}=\sum_{i\in S}p_i\ell_i+\tau_p\log\frac{\tau_p}{\tau_T}.
$$

将尾部完整求和拆开可得

$$
K=K_{\mathrm{TA}}+
\tau_p\,\mathrm{KL}\bigl(p(\cdot\mid\bar S)\Vert T(\cdot\mid\bar S)\bigr).
$$

因此 TA 是完整 rKL 的下界，但忽略尾部内部的条件分布差异。它能纠正“头尾总质量不匹配”，并非完整梯度的无偏估计器；也不保证其梯度总比截断梯度更接近完整梯度。[^taopd]

### 4.2 HETS 与 TT-OPD：需要补入的对照

定义单动作梯度 $v_a=\ell_a \psi_a$，尾事件 $J_a=\mathbf1[a\notin S]$。HETS 为

$$
\widehat g_{\mathrm{HETS}}=g_{\rm head}+J_a v_a.
$$

其期望是头部精确项加完整尾部期望，等于 $g$。它使用和 ResOPD 相同的 top-k + sampled-token payload，因此是判断 ResOPD 控制变量收益的必要对照。EMA-PG 的 Top-k KL 提供了相关头尾混合实现；其 EMA anchor 是另一项机制，我们只参考估计器，不引入动态 teacher。[^ema][^ema-code]

TT-OPD 论文也给出了 stopped-coefficient 的精确头部加 sampled 尾部，在相同 $S$ 与采样条件下对应这一梯度结构。其默认实验使用 student top-k，不能与 teacher-top-k HETS 不加区分地比较。已读论文中未定位到作者明确链接的代码仓库，不将第三方复现当作作者实现。[^ttopd]

稀有 tail hit 的梯度可能很大；高 head coverage 不意味着 tail sampling 方差可以忽略。反过来，HETS 也不是对每个分布都必然优于完整 sampled-token estimator。

### 4.3 ResOPD：对尾事件使用向量控制变量

尾桶对应的条件 score 与向量控制为

$$
\bar \psi_{\mathrm{tail}}=\nabla\log\tau_p
=-\frac{1}{\tau_p}\sum_{i\in S}p_i \psi_i,
\qquad \mathbf b_{\rm tail}=\ell_{\rm tail}\bar \psi_{\mathrm{tail}}.
$$

TA 的梯度为 $g_{\mathrm{coarse}}=g_{\rm head}+\tau_p\mathbf b_{\rm tail}$。ResOPD 构造

$$
\widehat g_{\mathrm{Res}}=g_{\rm head}+\tau_p\mathbf b_{\rm tail}+J_a(v_a-\mathbf b_{\rm tail}).
$$

因为 $\mathbb E[J_a]=\tau_p$，向量控制在期望中抵消，得到 $g$。它不是简单把 TA loss 和 sampled loss 相加：尾部修正必须减去 $\mathbf b_{\rm tail}$，否则重复计算粗尾部信号。[^resopd]

### 4.4 SC-TA 与 ResOPD 不是同一个估计器

SC-TA 的梯度为

$$
\widehat g_{\mathrm{SC}}=g_{\mathrm{coarse}}+J_a(\ell_a-\ell_{\rm tail})\psi_a.
$$

与 ResOPD 的逐动作差异为

$$
\widehat g_{\mathrm{SC}}-\widehat g_{\mathrm{Res}}
=J_a \ell_{\rm tail}(\bar \psi_{\mathrm{tail}}-\psi_a).
$$

该差异的条件尾部期望为零，所以两者具有相同目标，但有限样本方差不同。ResOPD 论文给出的统一族可写为

$$
\widehat g_\gamma=g_{\rm head}+\tau_p \mathbf b_{\rm tail}+
J_a\left[v_a-\mathbf b_{\rm tail}-\gamma \ell_{\rm tail}(\psi_a-\bar \psi_{\mathrm{tail}})\right].
$$

$\gamma=0$ 是 ResOPD，$\gamma=1$ 是 SC-TA。它们是可组合控制变量的两个端点，不存在无需条件的方差排序。我们独立枚举 64 组有限动作案例，验证两者期望均等于完整 rKL 梯度，但逐动作向量确实不同。[^resopd][^taopd]

### 4.5 多次更新时，IS 只放在随机残差上

对 $a\sim\beta$，正确的固定前缀 ResOPD 扩展是

$$
\widehat g_{\mathrm{Res,IS}}
=g_{\rm head}+\tau_p\mathbf b_{\rm tail}+J_aw_a(v_a-\mathbf b_{\rm tail}),\qquad w_a=p_a/\beta_a.
$$

HETS 的随机尾项和 SC-TA 的随机尾项也分别乘 $w_a$。头部与粗尾部已在当前 $p$ 下精确求和，不应机械套入一个 sampled PPO ratio。每次 forward 都要重算当前 $p_i,p_S,\tau_p,\mathbf b_{\rm tail}$；teacher 值和固定支持集可以复用。

直接 full-vocab 或 TA 的条件散度已经显式积分 next-token，没有 sampled action 的 IS 校正需求，但轨迹前缀分布仍可能变旧。E1–E6 的 fixed/current、NoIS/PPO 开关不能原封不动地套在这些直接散度上。

### 4.6 k1/k2/k3 名称不能代替梯度定义

还应把“KL 标量估计器”与“KL 梯度估计器”分开。令 $\ell=\log(p_a/T_a)$，常见 $k_1=\ell$、$k_2=\ell^2/2$、$k_3=e^{-\ell}-1+\ell$。在 $a\sim p$ 时 $k_3$ 的数值期望是 reverse KL，但固定样本后直接求导得到 $(1-T_a/p_a)\psi_a$；其当前分布期望为 $-\mathbb E_T[\psi_a]$，不是本文的 reverse-KL score 梯度。数值无偏不自动意味着所写计算图的梯度无偏。

所以把当前 `loss_mode=k1` 换成 k3、再把它当作 reward，并不等于加 KL baseline。需要连同采样分布、IS、detach 与 backward 路径一起审计；[OPD 目标篇第 3.3 节](fixed-prefix.md#objectives-33-普通标量目标与控制变量)给出了能逐样本抵消额外导数项的修正标量。

## 5. 验算与实现证据

`verify_reward_estimators.py` (`ff7b2ecd0:examples/mirroropd/research/checks/objectives/verify_reward_estimators.py`) 与[保存结果](../literature/learning-signal/data/reward-research-20261021/estimator-audit.json)覆盖 baseline、HETS、TA、ResOPD 与 SC-TA 的有限词表比较。源码审计与论文效果边界见[原估计器文档](../literature/learning-signal/2026-10-21-OPD学习信号与梯度估计器对照.md)；后续稀疏扩展应先固定本篇的采样测度、支持集与控制变量独立性条件。

### 参考文献

[^gkd]: Agarwal et al. On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. ICLR 2024, arXiv:2306.13649v3。[论文](https://arxiv.org/abs/2306.13649v3)。

[^minillm]: Gu et al. MiniLLM: On-Policy Distillation of Large Language Models. ICLR 2024, arXiv:2306.08543v6。[论文](https://arxiv.org/abs/2306.08543v6)。

[^vopd]: Oh et al. KL for a KL: On-Policy Distillation with Control Variate Baseline. arXiv:2605.07865v1, 2026，第 3 节及效率实验。[论文](https://arxiv.org/html/2605.07865v1)。用户提供的 hjfy 页面对应此论文。

[^taopd]: Huang and Wei. Tail-Aware Top-k On-Policy Distillation. arXiv:2608.14728v1, 2026。[论文](https://arxiv.org/abs/2608.14728v1)。

[^resopd]: Yang et al. ResOPD: Tail Residualization for Sparse On-Policy Distillation. arXiv:2610.04882v1, 2026，第 3 节、统一控制变量分析及实验采样边界。[论文](https://arxiv.org/html/2610.04882v1)。原数学实验部分使用截断采样；理论身份、full-support 审计与跨域实验的条件需分别看待。

[^ema]: Zhang and Ba. EMA Policy Gradient: Taming Reinforcement Learning for LLMs with EMA Anchor and Top-k KL. arXiv:2602.04417v1, 2026。[论文](https://arxiv.org/abs/2602.04417v1)。

[^ema-code]: LunjunZhang. EMA-PG，`f9b977632ad948ce935432a517c22291bfaba562`。[compute_memory_efficient_kl](https://github.com/LunjunZhang/ema-pg/blob/f9b977632ad948ce935432a517c22291bfaba562/search/verl/trainer/ppo/core_algos.py#L460)。

[^ttopd]: Meng et al. Unbiased Top-k Estimation for On-Policy Distillation. arXiv:2609.34447v2, 2026，第 4 节。[论文](https://arxiv.org/html/2609.34447v2)。文中的 $O(K_{\rm head}+1)$ 项数和 $O(V)$ 项数不用于推算本项目整步耗时倍率。
