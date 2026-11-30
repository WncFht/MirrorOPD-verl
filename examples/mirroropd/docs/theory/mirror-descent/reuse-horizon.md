# 同批 reuse 中逐步缩短更新前缀

同一批完整轨迹先做 full-length update，再逐次缩短参与更新的前缀，是一个可分析的 reuse 策略。它有机会降低旧状态造成的偏差和训练计算量，但会同时丢失后段独有的监督；因此不能从“误差随位置累计”直接推出“越用越短一定更好”。长度应由可信状态范围、更新方向和实际耗时共同决定。本文分析 full-vocab 条件 KL 的固定前缀训练，记号与[reuse 残差](reuse-residuals.md)一致。

相关论文已经研究固定、渐增、自适应和随机 horizon；尤其 ADWIN 已用 prefix/full 梯度对齐控制长度。本文讨论的额外问题是**同一行为批次内部，随参数偏离行为策略而调整更新前缀及刷新时机**，不主张一般的 prefix truncation 是新方法。逐篇信号见[长度控制文献](../../literature/learning-signal/rollout-horizons.md)，时间证据见[actor 成本分析](../../infra/performance/full-vocab/training.md#更新-token-数与-actor-耗时)。

## 1. 被截断的目标是什么

设行为策略为 μ，当前学生为 πθ，教师为 T。第 i 条轨迹的 response 长度是 Li，状态 sit=(xi,yi,<t)。给定这批固定状态，定义

$$
\ell_\theta(s)=D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s)\Vert T(\cdot\mid s)),\qquad
\widehat F_h(\theta)=\frac1{N_0}\sum_i\sum_{t\le\min(h,L_i)}\ell_\theta(s_{it}),
\quad N_0=\sum_iL_i.
$$

这里保留原始分母 N0，便于分离“删监督”和“改变步长”。若实际使用保留 token 的均值，目标变为 N0/Nh 倍，前缀相对权重与有效步长随 h 改变；Adam 的响应不能简单按该比例推算。实验必须同时记录分母约定、学习率和实际参数位移。

对 causal decoder，在参数、位置编码及随机状态相同的条件下，删除后缀不会改变前缀 logits，也不会改变保留 loss 的数学梯度。Dropout 随机数、packing 排序、浮点执行和按长度定义的额外目标可能使两个实现不逐位相同。截断处不补造 EOS，也不把原本完整的轨迹改标为自然结束。

只把 suffix 的 loss mask 置零，不等于缩短输入。当前 full-vocab 路径按 loss mask 选取 head 的预测位置，但 backbone 使用 input_ids 的实际 packed 长度；teacher hidden 的位置也有一致性检查。真正裁短需要同步处理 input/position/response、teacher hidden/positions、anchor 和 token budget 分批，具体计时边界见性能报告。

## 2. 为什么旧批次的可信范围可能由前向后收缩

对相同 prompt 分布，把 EOS 后视为吸收状态，以固定位置 t 定义前缀访问分布 dμ,t 与 dπ,t。不能用“仍未结束的样本均值”替代下述无条件分布，否则 survivor selection 改变对象。KL 链式法则给出

$$
D_k(t):=D_{\mathrm{KL}}(d_{\mu,t}\Vert d_{\pi_{\theta_k},t})
=\sum_{j<t}\mathbb E_{s\sim d_{\mu,j}}
 D_{\mathrm{KL}}(\mu(\cdot\mid s)\Vert\pi_{\theta_k}(\cdot\mid s)).
$$

这是**行为／当前学生**的差异，不是教师／学生差异。对同一 k，Dk(t) 随 t 非减。因此即使单 token 的策略漂移不大，后段状态也可能已经明显偏离当前学生实际会访问的分布。这个结论不要求后段 teacher KL 更大。

令 vθ(s)=∇θℓθ(s)，假定在所讨论邻域中 ‖vθ(s)‖≤Gt。Pinsker 不等式与有界向量期望之差给出

$$
\left\|\mathbb E_{d_{\mu,t}}v_\theta-
\mathbb E_{d_{\pi_\theta,t}}v_\theta\right\|
\le 2G_t\operatorname{TV}(d_{\mu,t},d_{\pi_\theta,t})
\le G_t\sqrt{2D_k(t)}.
$$

因此控制累计 prefix KL，确实能控制**该位置固定状态梯度的访问偏差上界**。有界性是分析假设，KL loss 或神经网络本身不会自动保证它；经验 batch 均值也不是总体 KL 的高概率上界。

一个自然候选是最大可信前缀：

$$
h_k^{\mathrm{drift}}=\max\{h:D_k(h)\le\delta\}.
$$

Dk 随位置单调，不保证随 reuse 次数 k 单调：策略可能回到 μ 附近。若强制 hk≤hk−1，那是保守的设计约束，而不是定理要求。仅靠 Dk 也不能保证选出的前缀还有足够可学习信号。

### 为什么可以想到随 reuse 次数缩短

设局部参数位移 Δθk≈kαu，条件 KL 的局部二阶近似为

$$
D_{\mathrm{KL}}(\mu\Vert\pi_{\theta_k}\mid s)
\approx\tfrac12\Delta\theta_k^\top I_\mu(s)\Delta\theta_k.
$$

若各位置的方向曲率近似恒定 c，且连续更新方向近似一致，则 Dk(h)≈(h−1)k²α²c/2。固定漂移预算给出 hk−1≈2δ/(k²α²c)。这只是**局部、同向更新模型下的尺度关系**，不是建议把长度硬设成 1/k²；方向抵消、Adam 动量、teacher 的拉回以及不同位置曲率都会破坏该近似。实际累计漂移优于仅根据 reuse 序号安排长度。

## 3. 缩短前缀能保证下降吗

先区分目标：OPD 常用的状态冻结 semi-gradient，不包含对状态访问分布求导。以下分析对这个方向成立，不能冒充完整 on-policy 序列目标的无偏梯度证明。

固定最大长度 H 和统一分母 H，定义当前学生状态下的 full-horizon semi-gradient，以及旧状态上的 prefix 方向：

$$
g_*=\frac1H\sum_{t=1}^H\mathbb E_{d_{\pi,t}}v_\theta,
\qquad g_h^\mu=\frac1H\sum_{t=1}^h\mathbb E_{d_{\mu,t}}v_\theta.
$$

对有限 batch 估计 ĝh，三角不等式给出

$$
\|g_*-\widehat g_h\|\le
\underbrace{\frac1H\sum_{t\le h}G_t\sqrt{2D_k(t)}}_{\text{旧状态偏差}}
+\underbrace{\frac1H\sum_{t>h}\|\mathbb E_{d_{\pi,t}}v_\theta\|}_{\text{丢弃后段方向}}
+\underbrace{\|g_h^\mu-\widehat g_h\|}_{\text{有限批次误差}}
=: \epsilon_h.
$$

前缀缩短使第一个上界减少，却增加第二项，第三项也可能因样本减少而增大。**只有偏差项，没有后段遗漏项的证明不完整。** 反例很直接：前段已与教师一致、只有后段含有任务关键监督时，prefix update 为零，full update 仍有用；若前后段梯度相互抵消，截断还可能改变方向。

为了陈述局部下降，冻结当前 π 的访问分布，构造光滑 surrogate F，使 ∇F(θ)=g*，假设其梯度 L-smooth。沿 −αĝh 更新，有

$$
F(\theta-\alpha\widehat g_h)-F(\theta)
\le-\alpha\Big[(1-L\alpha/2)\|\widehat g_h\|^2
-\epsilon_h\|\widehat g_h\|\Big].
$$

所以 εh<(1−Lα/2)‖ĝh‖ 是充分下降条件。这解释了为什么应同时检查漂移和方向保真；它不保证 held-out RKL 不 rebound，因为 held-out 状态、有限样本和后续访问分布都没有被自动控制。

ADWIN 的 cosine 思路直接针对方向。对固定目标的真实梯度 g 和 prefix 方向 gh，cos(g,gh)>0 在足够小步长下是下降条件；cos² 对应其局部二次模型中的方向效用。阈值 0.707 来自作者的 SNR≥1 约定，不是一般优化安全常数。完整梯度探针本身也有成本。

对 Adam，应使用实际候选位移 Δθ 检查 gᵀΔθ，而非把原始梯度 cosine 当成完整判据。类似地，沿已缓存 teacher-bank 方向的预测下降，只能说明该 bank 的局部响应，不能独自证明新 rollout 上的收益。

## 4. 哪些便宜信号与这个理论对应

| 信号                              | 对应对象                   | 用途与限制                                                                       |
| --------------------------------- | -------------------------- | -------------------------------------------------------------------------------- |
| 累计 conditional KL(μ‖πθ)         | 旧／新 prefix 访问漂移     | 与链式界最直接；若没有旧分布缓存，需要额外 old-policy 计算，不能默认免费         |
| sampled log μ−log πθ 的累计均值   | 上式的 Monte Carlo 估计    | 已有行为 logprob 和当前 sampled logprob 时增量低；单条轨迹可为负、噪声大         |
| k3：exp(z)−1−z，z=log πθ−log μ    | 非负的 conditional KL 估计 | 在动作确实按 μ 采样且同支持集时期望等于 KL(μ‖πθ)；非线性尾部方差和截断会改变性质 |
| prefix ESS                        | prefix 重要性权重退化      | 跨轨迹计算；对稀有大权重不敏感时会虚高，没有通用安全阈值                         |
| teacher/student overlap、KL、残差 | 监督相容性和剩余可学信号   | 可判断任务信号，不度量行为／当前漂移；拟合旧轨迹时可能一直改善而 held-out 恶化   |
| prefix/full 梯度或候选位移对齐    | 后段遗漏是否损伤下降方向   | 最贴近第 3 节，但 full probe 和 backward 需计入成本，可低频审计                  |

对 prefix 权重 w=πθ(y<t|x)/μ(y<t|x)，在精确支持及二阶矩存在时，Eμw=1，ESS/n 的总体极限为 1/Eμw²=exp(−D₂(πprefix‖μprefix))。它控制的方向和阶数与 KL(μ‖πθ) 不同，不能用 ESS 数值直接替换上述 KL 界。Top-p、temperature、tokenizer 和 logprob 的行为策略口径必须一致。

实践上可按位置块累计行为／当前漂移，得到候选 h，再以剩余信号和低频方向审计筛选。若还使用 suffix 统计来决定下一次是否缩短，必须计入读 suffix 的额外计算；真正裁短后，未读取的尾部不能继续假装有当步新观测。

[现有 rebound 预测分析](../../experiments/reuse-budget/inner-bank/stopping-signals/training-predictors.md)中，固定 inner8 的部分方法分支里 prefix128 ESS 的 AUROC 为 0.788，relative grad-norm 为 0.877；只有三个共享 rollout 起点，换 inner4 后变弱。完整 anchor KL 在普通 OPD 路径缺记录。这些结果用于候选排序，尚不支持把它们作为确定停止规则。

## 5. 曝光偏置和停止条件

若同批依次使用 h1≥h2≥…≥hK，在固定分母下，位置 t 的累计曝光权重为 wt=Σk 1[t≤hk]。因此该策略明确增加前段相对权重；它不是保持原目标不变的计算捷径。若希望所有位置长期仍被覆盖，可在新 batch 重置全长，并保留少量随机长 horizon 或周期性 full probe。SH-OPD 的 block 实验也显示后段仍可学习，不能把其作用一概删除。

长度降到 hmin 只说明已触及工程下限，不能充分说明应该刷新。更完整的决策比较

$$
\frac{\widehat{\mathrm{gain}}_{\mathrm{reuse}}(h)}{T_{\mathrm{update}}(h)+T_{\mathrm{controller}}}
\quad\text{与}\quad
\frac{\widehat{\mathrm{gain}}_{\mathrm{fresh}}}{T_{\mathrm{rollout}}+T_{\mathrm{teacher}}+T_{\mathrm{update,fresh}}}.
$$

若考虑新批次后续多次更新，分子分母都应按同一规划范围累计或摊销。漂移超预算、前缀方向效用耗尽、以及 fresh 具有更高预期收益率，是不同的刷新理由。完整 rollout 已经支付的生成和 teacher 成本不会被后续裁短追回。

## 6. 可检验的主张

应先用同批固定输入比较 full、mask-only、实际 prefix crop，测出 update 的成本曲线，再比较 fixed16/fixed32、提前刷新、渐缩和等 token 预算随机 horizon。固定模型、offload、batch、token budget、缓存与诊断口径；分别计 actor RPC、forward/backward、optimizer/offload、controller 和 end-to-end GPU-hours。纯 loss-mask baseline 必不可少，因为它将监督选择效应与主干计算节约分开。

科学上待验证的是：在相同 held-out／下游质量下，漂移感知的同批前缀调度是否优于固定次数 reuse 和同预算随机截断。现有日志没有动态 prefix intervention，也没有沿训练 checkpoint 保存 per-position 参数梯度，因而不能从当前相关性报告这项因果收益。
