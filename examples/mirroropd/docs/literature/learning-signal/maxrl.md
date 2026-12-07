# MaxRL：按成功轨迹归一化，以及与 R token 权重的关系

核对论文 [Maximum Likelihood Reinforcement Learning](https://arxiv.org/abs/2602.02710)，本页依据 [HTML 全文 v3](https://arxiv.org/html/2602.02710v3)（2026-08-21），重点为 §3–5、表 1、算法 1 及附录 D 的估计器说明。以下是论文目标和估计器的核对，没有重跑其结果或审计公开训练代码。本文讨论的 maximum likelihood 是**正确答案事件的似然**，不是把一条 teacher 轨迹当作唯一标签。

## 论文究竟给什么加权

对输入 x，令 pθ(x) 为当前模型完整轨迹最终通过二元 verifier 的概率。通常 RL 最大化 Ex pθ(x)，论文希望最大化 Ex log pθ(x)。两者梯度分别为 Ex ∇p 与 Ex (1/p)∇p；区别是跨题目分配，低成功率题目的概率改进在 log 目标中权重更大。

论文的有限阶目标（式 6）为

\[
J_T(x)=-\sum_{k=1}^{T}\frac{(1-p_\theta(x))^k}{k},\qquad
\nabla J_T(x)=\frac{1-(1-p_\theta(x))^T}{p_\theta(x)}\nabla p_\theta(x).
\]

T=1 恢复 expected reward（相差常数），T→∞ 在 p>0 时趋于 log p。有限 T 的权重在 p→0 时趋于 T，不是无限放大。这里的 T 是成功事件展开阶数，由每题采样数支撑，与 OPD 的异常预算 B 不是同一个参数。

对**同一道题**采样 N 条独立同分布、on-policy 完整轨迹，二元结果 ri∈{0,1}，K=Σi ri，Si=∇θ log mθ(zi|x)。原始条件估计器（式 9）是

\[
\widehat g_N(x)=\begin{cases}
\frac1K\sum_{i=1}^{N}r_iS_i,&K>0,\\
0,&K=0.
\end{cases}
\]

成功条件下 score 的期望为 ∇log p。故 E ĝN=[1−(1−p)^N]∇log p，恰为 ∇JN，而不是有限 N 就无偏估计完整 log p 梯度。与 REINFORCE 的 `(1/N)ΣrS` 相比，分母从总轨迹数变为成功轨迹数，改变不同题目的相对权重。

论文式 10 还减去无条件 score 平均作为控制变量；**实际算法 1 在 K=0 时把两项全部丢弃**，其期望对应阶数 N−1，作者在正文和附录 D 特别区分。因此引用时不能把原始式 9 与实际算法笼统称为同一个无偏估计器。其 GRPO 的 `1/sqrt(p(1−p))` 对照是 population 视角，不能当作任意有限 group 的逐样本恒等式。

## 与当前 OPD 的联系

| 维度     | MaxRL                                              | 当前 R 指数软权重                                    |
| -------- | -------------------------------------------------- | ---------------------------------------------------- |
| 原始信号 | 最终答案的二元正确性                               | teacher 异常函数在 rollout 与 teacher 下的正向期望差 |
| 粒度     | 同一道题的多条完整轨迹                             | 每条实际 prefix 上的位置                             |
| 权重     | population 中由题目成功率决定                      | exp(−历史累计 R / B)                                 |
| 分母     | 原始条件估计器按该题成功轨迹数 K                   | 当前实现按全局有效 response token 数 Nvalid          |
| 基础梯度 | 完整轨迹 score-function                            | 固定历史状态上的 full-vocab OPD 梯度                 |
| 成立条件 | 二元 verifier、同题 iid on-policy 样本及零成功处理 | R 为额外异常代理；没有证明它是监督正确概率           |

可以借鉴的是“权重分配和归一化共同决定优化什么”。对 OPD，原目标 `Σwℓ/Nvalid` 与新候选 `Σwℓ/Σw` 在同一冻结 batch 上只差标量；全局归一化不会改变这个 batch 内的相对位置分配。若改成每回答或每题分别归一化，则会改变回答之间的相对影响。

但不能把 exp(−R/B) 当作 pass rate，把 token 当作独立成功轨迹，或照搬论文零均值 score 基线到 full-vocab OPD。OPD 的 token loss 梯度一般不满足 E∇ℓ=0；训练有 reuse16、权重冻结和近似 behavior 重算，也不同于论文的 on-policy iid 推导。加权 OPD 不自动变成最大化正确率似然。

如果确实要直接应用 MaxRL，需要训练题的正确性 verifier、同题多 rollout、明确轨迹求和与跨题平均，并重新定义与 OPD 的联合目标、采样预算和 reuse 校正；不能用 heldout/测试集答案做训练权重。这会是另一项实验。

当前最有辨识力的迁移是先对比**全局归一化 R512**与原始 R512，再单独扩大 B，分别检查尺度和尾部覆盖；具体候选、全局分布式归约与验收见[Qwen 软权重改进分析](../../experiments/reuse-budget/prefix-budget/reweight-analysis.md#qwen-应先改归一化还是改-r)。
