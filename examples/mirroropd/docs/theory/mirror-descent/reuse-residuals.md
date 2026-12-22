# 同批 reuse 的镜像残差与训练侧停止信号

同一批 rollout 上的多次 OPD 更新可以解释为有限步求解镜像子问题；这个解释给出训练侧可测的最优性残差，但不自动给出最佳刷新时机。本文区分局部拟合剩余量、实际 optimizer 的下降效率和状态陈旧程度。控制只使用训练批与优化器信息；held-out RKL 仅用于离线检验假设，不进入在线停止决定。本文没有改变训练目标或启动 GPU 实验。

## 1. 固定状态下，原 OPD 为什么也是一个 MD 子问题

沿用[统一符号](../符号约定.md)：$T$ 为原教师，$q$ 为本批冻结学生 anchor，$p=p_\theta$ 为当前学生，$\beta$ 为实际 rollout 行为策略，$m$ 为镜像目标。理想同步时 $q=\beta$；实际生成与评分后端可能使二者不同。外层下标省略，内层更新记为 $n$。所有动作分布先假定在同一有限支持上严格为正，训练状态及其权重 $d$ 在一个 outer 内冻结。

记

$$
D(p\Vert u)=\mathbb E_{s\sim d}\mathrm{KL}(p_s\Vert u_s),
\qquad F(p)=D(p\Vert T),\qquad
r=\log(T/q),\quad U=\log(p/q).
$$

原 fixed16 实验的 $\kappa=0,\eta=1$，每次优化 $F(p_\theta)$。$\eta$ 是镜像目标参数，区别于 Adam 的参数学习率 $\alpha_{\rm opt}=10^{-6}$。概率坐标下 $\nabla F(q)=\log(q/T)+1$；归一化约束消去动作无关的常数。负熵 MD 子问题可写为

$$
\Phi_\eta(p)
=-\mathbb E_d\mathbb E_p r+\frac1\eta D(p\Vert q).
$$

利用 $-\mathbb E_p r=\mathrm{KL}(p\Vert T)-\mathrm{KL}(p\Vert q)$，逐状态得到精确恒等式

$$
\boxed{\Phi_\eta(p)=F(p)+\left(\frac1\eta-1\right)D(p\Vert q).}
$$

因此 **$\eta=1$ 时，MD 子问题恰好就是原来的 reverse KL**。$q$ 在动作目标中相消，但本批状态仍来自旧 rollout；继续拟合原教师与冻结了一个 MD 子问题并不矛盾。reuse16 是用 16 次 Adam 更新近似求解一个外层子问题，不是执行 16 个已精确求解、且分别刷新状态的外层 MD 步。

令 $c=1/\eta$、$\lambda=c-1\ge0$，则 $\Phi_\eta=F+\lambda D(p\Vert q)$ 也可解释为 KL 近端点目标。本例的目标等价依赖 reverse KL 的特殊分解；近端系数 $\lambda$ 与 MD 步长 $\eta=1/(1+\lambda)$ 必须换算。原 $\eta=1$ 对应 $\lambda=0$，没有额外 anchor 惩罚，不能从“MD”这个名称推断原训练具有非零信赖域约束。完整 current/frozen 对应关系见[目标推导](objectives.md#logarithmic-md-solution)。

## 2. 最优目标、精确 gap 与一阶残差

### 2.1 自由策略空间的最优解

对每个状态引入归一化乘子，最优性要求

$$
-r_a+c(U_a+1)+\nu_s=0.
$$

所以

$$
Z_\eta(s)=\sum_aq_a^{1-\eta}T_a^\eta,\qquad
m_a=\frac{q_a^{1-\eta}T_a^\eta}{Z_\eta(s)}.
$$

代入原目标得到

$$
\Phi_\eta(p)=cD(p\Vert m)-c\mathbb E_d\log Z_\eta(s),
$$

$$
\boxed{\Phi_\eta(p)-\Phi_\eta(m)=cD(p\Vert m).}
$$

这是固定状态上的精确 primal gap。在原 $\eta=1$ 设置，$m=T$，gap 就是同批 training RKL。当前训练已经测量这个 gap；称它为 MD gap 不会使它新增预测刷新价值的能力。共享神经参数未必能同时实现所有状态上的 $m_s$，所以它是对自由策略最优解的 gap，不等于距离神经网络可达到的最优值。

### 2.2 归一化约束要求中心化

定义逐状态最优性残差

$$
\boxed{e_s(a)=C_{p_s}[cU_s(a)-r_s(a)]
=c\,C_{p_s}\log\frac{p_s(a)}{m_s(a)},}
\qquad C_ph=h-\mathbb E_ph.
$$

$e=0$ 消除了 simplex 乘子，在严格正分布中等价于 $p=m$。不能将未经中心化的 $\log(p/T)$ 均方直接称为该 KKT 残差。记

$$
a_s=C_{p_s}\log(p_s/m_s),\qquad
\boxed{R^2(p)=\mathbb E_d\mathbb E_{p_s}a_s^2
=\mathbb E_d\operatorname{Var}_{p_s}\log(p_s/m_s).}
$$

于是 $e=ca$。对独立自由 logits $z_s$，

$$
\boxed{\nabla_{z_s}\Phi_\eta=c\,p_s\odot a_s.}
$$

整体梯度还需乘状态权重。这里的 Fisher 对偶残差为 $cR$：在概率切空间度量 $\|v\|_p^2=\sum_av_a^2/p_a$ 下，常数商空间的对偶范数正好是当前策略加权方差。它不同于欧氏 logit 梯度范数，因为后者平方含 $p_a^2$；也不同于整个神经网络的参数梯度范数。

原 OPD 中可直接计算

$$
\boxed{R_n^2=\mathbb E_d\left[
\sum_a p_{n,a}\left(\log\frac{p_{n,a}}{T_a}
-\mathrm{KL}(p_n\Vert T)\right)^2\right].}
$$

这个量只需要当前 training forward 已经使用的 student/teacher 词表投影。可在同一词表分块里额外累积中心二阶矩；无需额外开发集 forward，但需要修改统计与全局归约，开销尚未实测。稳定实现应先中心化再求平方，避免直接用两个接近的量 $E\ell^2-(E\ell)^2$ 相减；已有[原生 logit VJP](../../../../../verl/trainer/distillation/numerics.py)正使用 $p\,C_p\ell$，可复用相同的中心化语义。不能将动作采样自 $\beta$ 的普通均方当成当前 $p$ 测度的方差。

### 2.3 Fisher 残差小不总意味着 gap 小

取 $m=(1/2,1/2)$、$p=(1-\varepsilon,\varepsilon)$，有

$$
D(p\Vert m)\longrightarrow\log2,\qquad
R^2=\varepsilon(1-\varepsilon)
\log^2\frac{1-\varepsilon}{\varepsilon}\longrightarrow0.
$$

错误概率饱和也能使 Fisher/logit 残差很小。只有在固定正的 $m$ 附近作局部展开，才有 $R^2=2D(p\Vert m)+O(\|p-m\|^3)$。因此同时记录 gap 与残差，比单独记录残差更可解释；必要时可计算 $D(p\Vert m)+D(m\Vert p)$，它上界 primal gap 除以 $c$，并可暴露当前 $p$ 忽略的目标概率质量。后一个方向仍属于训练状态上的统计，不是访问分布校正。

上述公式假定共同归一化支持。若 teacher 词表更大而 student 仅支持 $S$，应将可达目标写成 $T_S=T/T(S)$：原生 RKL 等于 $\mathrm{KL}(p\Vert T_S)-\log T(S)$。中心化残差不受这个状态常数影响，但训练 loss 含有不可通过拟合消掉的支持集常数。不能混用原生、合法动作条件分布与终止等价动作的 gap。

## 3. 三点恒等式：残差如何修正 MD 的下降关系

内积包含固定状态平均。对任意正分布 $u$，KL 三点式为

$$
\left\langle\log(p/q),p-u\right\rangle
=D(p\Vert q)+D(u\Vert p)-D(u\Vert q).
$$

利用 $\nabla\Phi_\eta$ 与 $e$ 仅差逐状态常数，得到线性 MD 的精确关系

$$
\boxed{
\langle\nabla F(q),p-u\rangle
=c[D(u\Vert q)-D(u\Vert p)-D(p\Vert q)]
+\langle e,p-u\rangle.
}
$$

又因为

$$
F(p)-F(u)=\langle\nabla F(p),p-u\rangle-D(u\Vert p),
$$

可得非线性目标的等价三点式

$$
\boxed{
F(p)-F(u)
=\lambda[D(u\Vert q)-D(p\Vert q)]
-cD(u\Vert p)+\langle e,p-u\rangle.
}
$$

特别地，令 $u=q$：

$$
\boxed{
F(q)-F(p)
=\lambda D(p\Vert q)+cD(q\Vert p)
-\langle e,p-q\rangle.
}
$$

右边前两项是精确求解时的下降量，最后一项是有限内层求解误差。原 $\eta=1$ 时为 $F(q)-F(p)=D(q\Vert p)-\langle e,p-q\rangle$。这是对实际策略端点成立的身份，不要求 Adam 是精确 MD；它也只比较同一批冻结状态上的目标。

残差项满足

$$
|\langle e,p-u\rangle|
\le cR(p)\sqrt{\mathbb E_d\chi^2(u_s\Vert p_s)}.
$$

证明是将内积写成 $E_dE_p[e(1-u/p)]$ 后用 Cauchy–Schwarz。若右边在 $u=q$ 时不超过 $\sigma[\lambda D(p\Vert q)+cD(q\Vert p)]$，$0\le\sigma<1$，便保证至少获得前两项的 $1-\sigma$ 倍下降。长尾下 $\chi^2$ 可很大，所以这个充分条件可能很保守；不能把它改写成不带分布条件的 $R$ 小阈值。

## 4. 相邻 inner 更新：残差是否被实际 optimizer 有效消耗

固定 $q,T,m,d$，记一次真实更新后的策略为 $p^+$。因为 $\Phi_\eta$ 的 Bregman 散度恰为 $cD(p^+\Vert p)$，有

$$
\boxed{
\Phi_\eta(p^+)-\Phi_\eta(p)
=c\left[D(p^+\Vert p)+\mathbb E_d\mathbb E_{p^+}a\right].
}
$$

其中 $a$ 用更新前的 $p$ 中心化。故训练目标下降当且仅当

$$
-\mathbb E_d\mathbb E_{p^+}a>D(p^+\Vert p).
$$

这把“剩余残差”“真实位移”“实际下降”连在一起。小 logit 位移 $\delta z=z^+-z$ 下，

$$
\Phi_\eta(p^+)-\Phi_\eta(p)
=c\mathbb E_d\mathbb E_p[a\,\delta z]+O(\|\delta z\|^2),
$$

$$
D(p^+\Vert p)=\tfrac12\mathbb E_d\operatorname{Var}_p(\delta z)
+O(\|\delta z\|^3).
$$

理想 Fisher 自然梯度流取 $\dot z=-ca$，于是

$$
\boxed{\frac{d\Phi_\eta}{dt}=-c^2R^2.}
$$

它解释了 $R^2$ 为何是局部可下降能力，但 **Adam 不满足这个流方程**。参数空间可以测实际更新 $\Delta\theta_n$ 的一阶预测下降

$$
A_n=-g_n^\top\Delta\theta_n,\qquad
 g_n=\nabla_\theta\Phi_\eta(\theta_n),
$$

并在 $A_n>0$ 时比较

$$
\rho_n=\frac{\Phi_\eta(\theta_n)-\Phi_\eta(\theta_{n+1})}{A_n}.
$$

$A_n\le0$ 表示真实更新与当前原始 loss 负梯度不对齐；$A_n>0$ 但 $\rho_n$ 很小或为负，表示一阶预测未兑现，可能涉及曲率、动量或数值误差。它们不能单独证明换新 rollout 能修复问题。计算必须包含实际 Adam 预条件、动量、clipping 和 weight decay 的最终参数位移；不能将 $\alpha_{\rm opt}\|g_n\|^2$ 当成 Adam 的预测下降。可以在 optimizer 分片上累积点积与范数，但需要实现，且原日志没有这些量。

## 5. 访问分布陈旧程度与残差是不同的量

所有前述身份都在固定 $d$ 上成立。外层刷新会把 $d_\beta$ 换成 $d_p$，这部分不包含在内层 KKT 残差里。

固定同一 prompt 分布、同一生成协议，记 $P_\beta^{<t}$ 与 $P_p^{<t}$ 为到位置 $t$ 前的 prefix 分布。使用真实生成动作支持和概率时，链式法则给出

$$
\boxed{
\mathrm{KL}(P_\beta^{<t}\Vert P_p^{<t})
=\mathbb E_{\tau\sim\beta}\sum_{j<t}
\mathrm{KL}(\beta(\cdot\mid s_j)\Vert p(\cdot\mid s_j)).
}
$$

若位置 $t$ 的代价 $f(s_t)$ 有界于 $[0,M]$，则

$$
\left|\mathbb E_{P_p^{<t}}f-\mathbb E_{P_\beta^{<t}}f\right|
\le M\sqrt{\tfrac12\mathrm{KL}(P_\beta^{<t}\Vert P_p^{<t})}.
$$

因此，累计 **$\beta\Vert p$ 方向的条件 KL** 有明确的状态偏移含义。原生 $p\Vert q$ anchor KL 可测位移，但不能直接替代该链式量；$q\ne\beta$ 时还必须区分 TIM 与参数更新。界在真实总体期望上成立，可能很松，且 KL 代价的有效 $M$ 未必小。变长回答应固定位置或使用吸收终止状态再平均，不能直接将存活子集的 token mean 当成无条件 prefix 测度。

操作上有两档成本：完整条件 KL 需要冻结的行为/anchor 分布或相应投影缓存；若只保存每个已采样 token 的 $\log p_0(a_j\mid s_j)$，则训练时可以记录同评分器的 sampled log-ratio、ratio deviation、分位数及固定长度累计量。后者是较便宜的漂移代理，并不等于 full-vocab 条件 KL 或可靠的长程 IS 权重。模型已经自适应拟合这些轨迹，经验平均也不能自动获得独立样本的高概率保证。历史[长 prefix 诊断](../../experiments/reuse-budget/inner-bank/policy-drift/README.md)表明，长权重连乘本身不适合作为未经校准的单一停止阈值。

## 6. 另一种训练侧精度尺度：跨 prompt 的梯度一致性

将一个 training batch 的 $B$ 个独立 prompt 梯度记为 $g_i$，$\bar g=B^{-1}\sum_i g_i$。固定一个正定预条件矩阵 $P$，所有量在同一 $\theta$ 计算，定义

$$
G=\|\bar g\|_P^2,\qquad
\widehat N=\frac{1}{B(B-1)}\sum_i\|g_i-\bar g\|_P^2.
$$

$\widehat N$ 是均值梯度噪声的估计，$G/\widehat N$ 可作为“当前 batch 内的拟合精度是否已接近跨 prompt 分辨率”的候选尺度。另一种写法是将训练题分成两组，都参与训练，检查 $\langle g_A,Pg_B\rangle$ 与组内范数。在 $\theta,P$ 独立于当前抽样、两组独立时，交叉内积期望等于总体梯度的 $P$ 范数平方；同批 reuse 后这些独立性不再成立，所以只能保留为经验信号。

这不需要外部 held-out 题，也不能被解释为无偏泛化判据。长回答的相关 token 不应当作独立样本，应按 prompt 聚合；若用 microbatch，应按实际有效权重重写方差估计。现有 FSDP 梯度累积会掩盖逐 prompt 范数，额外测量有内存、通信和计算成本。它与概率空间 $R^2$ 也不在同一度量中，不能直接比较二者数值大小。

## 7. 原日志能验证什么，下一步应记录什么

[训练代理分析](../../experiments/reuse-budget/inner-bank/stopping-signals/data/training-signals.json)与`复算脚本` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/reuse_training_signals.py`) 检查原 fixed16 全日志。after8 的决定仅使用已完成 8 次更新中产生的 pre-update 记录，即 $\theta_0,\ldots,\theta_7$；离线对照为主 Math 的 $K_{16}-K_8$。该对照只用于事后验证，不参与控制。

| 仅 training 的 after8 特征     | 旧平台 22 批 Pearson | 新增后段 45 批 Pearson |
| ------------------------------ | -------------------- | ---------------------- |
| 当前 preclip gradient norm     | +0.062               | +0.043                 |
| 当前/本批初始 gradient norm    | +0.005               | −0.027                 |
| 已观测同批 training RKL 下降   | +0.660               | +0.020                 |
| 最近两步 training RKL 平均下降 | +0.625               | −0.025                 |
| 最近下降/初段下降              | −0.130               | −0.114                 |
| loss 二阶差分                  | −0.001               | −0.091                 |

这些量在新增后段没有显示稳定辨识力。原日志只有 training KL 均值、分位置统计、参数 grad norm、LR 和更新计数等，没有 log-ratio 二阶矩、真实 update norm、Adam 状态汇总或梯度点积。因此不能从旧 loss/norm 反推出 $R^2$ 或 $A_n$。另一个 TIM 对齐 run 也未保存这些新指标，且只有 outer 边界 held-out，不能替代逐 inner 验证。

相对 gradient norm 在各 inner 的下降曲线相当规律，阈值可能只是在重现一个固定停止时钟。例示的 0.6 相对 norm 阈值在平台后段能省更新，但在早期损害主 bank；它没有证明动态分配优于匹配平均 reuse 的固定组。不能把“梯度已经变小”直接当成“新 rollout 更有价值”。

建议先保持原 OPD loss，新增以下训练统计，再定义候选控制：

| 信号                                    | 对应问题                    | 测量方式与限制                                                         |
| --------------------------------------- | --------------------------- | ---------------------------------------------------------------------- |
| $\Phi_n$ 与 $R_n^2$，及相对批初值的变化 | 本地目标还剩多少可拟合信号  | 在现有 full-vocab row 内加中心二阶矩与全局加权归约；只测量、不优化残差 |
| 窗口内实际 $\Phi$ 下降/训练秒数         | 继续 reuse 是否仍有可测收益 | 同一批、同一 token/mask；存在平台与数值噪声，阈值需校准                |
| $A_n$ 与 $\rho_n$                       | optimizer 是否有效消耗残差  | 分片统计真实更新与梯度点积；不能由现有 grad norm 代替                  |
| anchor/behavior 漂移                    | 训练访问状态是否越来越陈旧  | 先明确测度与支持，再选完整条件 KL 或低成本 sampled 代理                |
| 跨 prompt 梯度一致性，可选              | 当前 batch 的方向是否一致   | 同一参数点的额外范数/内积统计；reuse 后仅作经验判断                    |

可以将训练侧停止规则组织为两种触发：局部残差收缩和实际收益连续不足，或漂移预算被消耗。原先的 8–16 范围可作受控试跑的保护边界，但检查点、窗口长度、相对残差阈值、漂移阈值均是待实测参数；MD 恒等式不提供一个已验证的数值。若这些训练信号仍主要编码 inner 序号，则应采用固定 10/12 或阶段调度，不强行声称逐 batch 自适应有效。

真正的刷新价值包含未观测状态。可以构造训练状态上的策略、残差和位移完全相同，却在新状态上不同的模型，因此不存在无需额外假设、仅凭固定训练批残差就保证外部改进的普遍停止规则。需要用离线诊断或真实计算预算对照检验候选；这不要求在部署训练时持续测 held-out RKL。

## 8. 恒等式的复算范围

`CPU/FP64 验算` (`ff7b2ecd0:examples/mirroropd/research/checks/objectives/verify_mirror_residuals.py`) 检查 MD 目标等价、gap、两种三点式、相邻策略下降式、logit 梯度、自然流耗散关系、局部展开、错误饱和反例和 prefix KL 链式法则；[验算结果](residual-checks.json)为生成附件。运行：

```bash
python3 examples/mirroropd/research/checks/objectives/verify_mirror_residuals.py \
  --output examples/mirroropd/docs/theory/mirror-descent/residual-checks.json
```

随机有限词表恒等式验证不代表 Adam、长序列、GPU 数值或停止阈值已经通过实测。实际目标与原实验设置仍分别由[镜像目标](objectives.md)和[原实验报告](../../experiments/reuse-budget/inner-bank/within-outer/census.md)维护。

## 9. 从 PCGR 的参考梯度到 rollout 刷新信号

用户提供的《Not All Tokens Should Update the Same Parameters: Prefix-Conditioned Gradient Routing for On-Policy Distillation》为 ICLR 2027 匿名投稿稿件。本节按这份本地 PDF 的 §3 和 Proposition 2 讨论，不将投稿结果视为独立复现。论文每批新 rollout 只更新一次，使用 sampled token-local surrogate，而本项目使用 full-vocab RKL 和同批多次 AdamW；二者的梯度与采样时序不同。

论文的 prefix 风险特征是 $D_{i,t}=\sum_{s<t}|\log T(a_{i,s}|h_{i,s})-\log\pi_{\rm old}(a_{i,s}|h_{i,s})|$，而非 current/anchor KL。它按固定任务尺度转换为 $u=D/(D+\tau)$，再给不同 token group 分配冲突预算。参考梯度 $r$ 来自历史通过 verifier 的学生回答上的 NLL；冲突是 $[-r_b^\top P_bG_{j,b}]_+$。其系数 $\kappa$ 衡量冲突是否集中于少数参数块，用来比较 block gate 与 scalar gate 的失真，不直接衡量当前更新的净危害。即使冲突总量大，兼容进展也可能更大。论文 Proposition 2 中的净量 $S=\sum_j(Q_j-\beta_jH_j)$ 才决定参考目标的一阶变化。

### 9.1 真正与下一步 rebound 相连的是有方向的量

令 $K_H(\theta)$ 为固定 bank 的 teacher RKL，$\delta=\theta^+-\theta$ 为包含 AdamW 动量、预条件、clipping、weight decay 的实际参数位移。若 $K_H$ 沿此更新为 $L_H$-smooth，则

$$
K_H(\theta+\delta)-K_H(\theta)
= g_H^\top\delta+\mathcal E,\qquad
|\mathcal E|\le\tfrac{L_H}{2}\|\delta\|^2.
$$

这说明理想风险信号是 $g_H^\top\delta$，而非更新长度。为避免计算完整 held-out 梯度，设训练侧参考梯度为 $r$，并**额外假设** $\|g_H-r\|\le\epsilon$，则

$$
\left|\Delta K_H-r^\top\delta\right|
\le\epsilon\|\delta\|+\tfrac{L_H}{2}\|\delta\|^2.
$$

因此 $r^\top\delta$ 大于右边误差时可保证回升，小于其负值时可保证下降；中间区域不确定。现有数据没有测得 $\epsilon,L_H$，所以这只是说明所需假设和可测对象，不提供已验证阈值。PCGR 的 verified-NLL reference 与 teacher-RKL 的目标不同，不能直接令 $\epsilon=0$。若目的是预测 RKL，更直接的参考是少量历史训练回答上的 teacher-RKL 梯度；它仍不等于最终测试 bank 的梯度。

纯 SGD 或固定无动量预条件器下，$\delta=-\alpha Pg$，风险近似 $-\alpha r^\top Pg$；有动量时应直接统计 $r^\top\delta$。用上一二阶矩做 $P$ 再乘当前梯度，不能恢复实际 AdamW 位移。若跨 $m$ 步冻结参考 $r_0$，并假设参考目标梯度为 $L_R$-Lipschitz，还会有至多 $L_R\|\theta-\theta_0\|\|\delta\|$ 的陈旧梯度误差；跨很多 inner 不重算参考需要记录这种漂移，而不是默认参考始终精确。

### 9.2 为什么 anchor KL 与 ESS 只能作漂移预算

相同状态上的 anchor KL 在起点 $q=p_{\theta_0}$ 附近满足

$$
D(p_\theta\Vert q)=\tfrac12(\theta-\theta_0)^\top F_q(\theta-\theta_0)+O(\|\theta-\theta_0\|^3).
$$

正负相反的参数位移给出相同的二阶 KL，却对 $g_H^\top\delta$ 给出相反符号；故 anchor KL 没有方向信息。Prefix ESS 描述已有历史的权重集中，也不带参考目标的梯度方向。它们可限制超出旧样本支持的风险，不能独立决定 teacher-RKL 是否回升。PCGR 的 teacher/student discrepancy 还涉及第三个对象：教师与学生的监督分歧，不是学生与 rollout behavior 的漂移。

仅有训练轨迹时，可以构造在所有已观测前缀上的 logits、梯度与漂移都相同、在未观测状态上响应相反的模型。因此不存在无额外覆盖或梯度代表性假设、只从固定训练批得到的普适 rebound 判据。实用目标应是有成本账的经验预测，且对比 inner 时钟和固定 reuse。

### 9.3 可按成本逐级测量的信号

优先保留现有 loss、grad norm 和短 prefix/sample log-ratio 统计。新增 $R^2$ 使用现有 full-vocab 投影中的中心二阶矩，测局部剩余监督；新增 $-g^\top\delta$ 测 optimizer 是否仍沿当前 loss 下降。二者均无须额外 bank，但仍缺少跨状态方向信息。

需要方向时，可从历史训练轨迹取少量 reference，在每个 outer 或每 4 个 inner 重算一次参考梯度，随后只归约 $r^\top\delta$、其归一化值和按块正负部分。原论文最多 8 条 verified reference 是可借鉴的规模，不是本项目已验证的样本量。全模型 reference backward 有实际成本；只用最后层或梯度 sketch 可降低存储，但丢失方向分量，须单独核验预测力，不能继承全参数的界。一次外层参考加多个廉价点积与每步完整 bank forward 的成本应实测比较。

另一候选是将当前训练 prompt 分成两半测跨半批梯度内积，或使用前一 outer 的梯度作为参考。它们不需要额外 heldout 数据，但前者可能需要额外 backward，后者同时混入模型和状态变化；同批 reuse 后的自适应依赖也不消失。先只记录统计，再离线验证，不能把这些候选当作已经成功的 controller。

[训练信号与未来 rebound 的统一实测](../../experiments/reuse-budget/inner-bank/stopping-signals/training-predictors.md)给出现有数据能验证和不能验证的范围。相关机制可对照 [ESPO](https://arxiv.org/abs/2202.00079) 的 ratio 早停、[POIS](https://arxiv.org/abs/1809.06098) 的复用收益与 IS 不确定性、[A-GEM](https://arxiv.org/abs/1812.00420) 的 memory-gradient 约束及 [PCGrad](https://arxiv.org/abs/2001.06782) 的梯度冲突处理；这些论文不直接证明本项目的 RKL 刷新规则。
