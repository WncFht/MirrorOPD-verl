# 蒸馏 loss 的统一动力学：目标、几何与共享参数

这里研究固定历史上的 full-vocabulary 条件分布。令 student logits 为 $z$，teacher logits 为 $b$，$p=\mathrm{softmax}(z)$、$q=\mathrm{softmax}(b)$。teacher 固定，历史及其权重不参与微分。实际序列访问、采样校正与完整训练另见[固定前缀计算图](fixed-prefix.md)和[状态分布](prefix-is.md)。[配对实验与复算 pipeline](../experiments/learning-signal/loss-gradient/geometry.md)检验下述区别。

## 1. 四个层次决定学习动态

一个 loss 的名称不足以确定一次训练更新。需要分别记录：

1. **目标**：直接拟合 teacher $q$，还是拟合由 teacher 与 frozen anchor 构造的 $m$。
2. **几何**：使用 KL、概率距离、logits 距离；归一化、温度和 centering 都属于定义。
3. **参数与优化器**：logit 梯度经过模型 Jacobian、跨位置聚合、Adam 状态和裁剪后成为参数更新。
4. **状态与时钟**：在同一组固定历史比较，还是随 student rollout 改变访问分布；anchor 在何时刷新。

直接分布 loss 可以只接收 student 与 teacher。proximity 或 weighted-teacher loss 还依赖 anchor，因此严格说包含第三个状态；把 anchor 隐藏在缓存里并不会消除它的作用。raw logits MSE 还依赖两者 logits 的公共偏移约定。

## 2. 从概率导数到 logits 梯度

令 $a_v=\partial L/\partial p_v$。softmax Jacobian 给出

$$
S(p)=\operatorname{diag}(p)-pp^\top,\qquad
 g_z=S(p)a=p\odot(a-\mathbb E_p[a]).
$$

对 $f$-divergence $L=\sum_v q_v\phi(p_v/q_v)$，有 $a_v=\phi'(p_v/q_v)$。外面的 $p_v$ 解释了多种 loss 的饱和；是否能抵消这个因子，取决于内部导数。固定 teacher、全支持、有限 logits 是下面公式的共同条件。

记 $R=\mathrm{KL}(p\|q)$、$F=\mathrm{KL}(q\|p)$、$r_v=\log(p_v/q_v)$，$C=I-\mathbf1\mathbf1^\top/V$，$\delta=z-b$。

| Loss               | 定义                                                   | 精确 student-logit 梯度                                              |
| ------------------ | ------------------------------------------------------ | -------------------------------------------------------------------- |
| RKL                | $R=\sum p_v r_v$                                       | $p\odot(r-R)$                                                        |
| FKL                | $F=-\sum q_v r_v$                                      | $p-q$                                                                |
| TV                 | $\frac12\sum_v\lvert p_v-q_v\rvert$                    | $\frac12p\odot[s-\mathbb E_p s]$, $s_v=\operatorname{sign}(p_v-q_v)$ |
| SymKL              | $(R+F)/2$                                              | 两个梯度的平均                                                       |
| JS                 | $[\mathrm{KL}(p\|m)+\mathrm{KL}(q\|m)]/2$, $m=(p+q)/2$ | $\frac12p\odot[\log(p/m)-\mathbb E_p\log(p/m)]$                      |
| Alpha0.5           | $4(1-B)$, $B=\sum\sqrt{p_vq_v}$                        | $2[pB-\sqrt{pq}]$                                                    |
| ProbMSE            | $\frac12\sum(p_v-q_v)^2$                               | $p\odot[(p-q)-\mathbb E_p(p-q)]$                                     |
| LogitMSE           | $\|\delta\|^2/(2V)$                                    | $\delta/V$                                                           |
| CenteredMSE        | $\|C\delta\|^2/(2V)$                                   | $C\delta/V$                                                          |
| TeacherCenteredMSE | $\frac12\sum q_v(\delta_v-\mathbb E_q\delta)^2$        | $q\odot(\delta-\mathbb E_q\delta)$                                   |
| 温度 FKL           | $\tau^2\mathrm{KL}(q_\tau\|p_\tau)$                    | $\tau(p_\tau-q_\tau)$                                                |

温度分布是 $p_\tau=\mathrm{softmax}(z/\tau)$、$q_\tau=\mathrm{softmax}(b/\tau)$。表中 Alpha0.5 固定了尺度，不能与采用其他常数的实现直接比较学习率。

TV 在 $p_v=q_v$ 处使用 $s_v=0$ 的合法次梯度；其他位置由概率导数 $s_v/2$ 代入 softmax Jacobian 得到。它和 FKL 的梯度不是同一个方向，尽管 $\|\nabla_zF\|_1=2\mathrm{TV}$。

### 共同零点不等于受限模型中的共同最优解

固定全支持 teacher，令自由概率路径 $p_\alpha=(1-\alpha)p+\alpha q$，$0\le\alpha\le1$。则

$$
\mathrm{TV}(p_\alpha,q)=(1-\alpha)\mathrm{TV}(p,q),\qquad
\mathrm{KL}(p_\alpha\|q)\le(1-\alpha)\mathrm{KL}(p\|q),\qquad
\mathrm{KL}(q\|p_\alpha)\le(1-\alpha)\mathrm{KL}(q\|p).
$$

后两式分别由 KL 对第一、第二概率参数的凸性得到。路径上两个 KL 也单调不增：对 $\beta>\alpha$，把 $p_\beta$ 重新写成 $p_\alpha$ 和 $q$ 的凸组合即可。三者在 $\alpha=1$ 同时为零。因此直接 Full KL/TV 没有必然为正的自由分布 floor。但共享模型族不一定包含这条路径；即使每个位置可单独匹配，也不保证存在一套参数同时匹配所有位置。不同距离在受限模型族中的最优投影可以不同。

### 极确信错误词时，各 loss 在修复什么

当 teacher 对某候选词赋予显著质量，而 student 的 $p_v$ 极小时，RKL 对该词的拉升约为 $p_v\log p_v$，仍趋零。FKL 的概率导数 $-q_v/p_v$ 抵消 softmax 缩放，logit 梯度趋近 $-q_v$。因此 FKL 可以继续拉升 teacher 支持、student 忽略的分支。

这不等于“其他 loss 都能解决 RKL 饱和”：JS 的 teacher-only 分支梯度也趋零，ProbMSE 又经过一次 softmax Jacobian；Alpha0.5 的 $\sqrt{p_vq_v}$ 衰减较慢，但仍会变弱。CenteredMSE 不含 student 概率因子，却会给大量低概率词的 log-ratio 残差分配更新。

### 接近 teacher 后，RKL 与 FKL 的局部几何相同

在 $p=q$ 处，RKL 与 FKL 的 logits Hessian 都是 $S(q)$。所以两者早期远离 teacher 时的差异，不能直接外推为终点附近完全不同的条件数。ProbMSE 在同一点的 Hessian 是 $S(q)^2$；概率小的方向会进一步变平。

CenteredMSE 的 Hessian 是 $C/V$，在去掉常数方向后各向同性。TeacherCenteredMSE 的 Hessian 是 $S(q)$，与 student 当前概率无关，但仍受 teacher 分布条件数影响；若 teacher 精确 one-hot，其加权方差对任意 logits 恒为零。这说明 teacher 加权 centering 也有自身退化边界。

## 3. Centering 修复 gauge，但不自动给出合理的候选词预算

$z$ 与 $z+c\mathbf1$ 定义同一分布。raw LogitMSE 却会为这个不影响分布的公共偏移付出 loss 和梯度。词表均值 centering 消除该方向，并满足

$$
C(z-b)=C(\log p-\log q).
$$

所以保存完整 log probabilities 就能精确重建 CenteredMSE。raw LogitMSE 无法从它们恢复原模型 head 的公共偏移；使用 log probabilities 作为 logits 只能定义一个 canonical-gauge 对照。

词表均值 centering 对每个坐标等权。长词表中，即使每个尾词贡献很小，总和也可能压倒高概率候选。teacher 加权版本改变了这个分配，但会引入上一节的 teacher 条件数问题。应同时看：候选词数量、teacher 质量、loss 正负项、局部梯度 L1／平方 L2、最终公共指标，不能仅凭 gauge invariance 宣称某一 MSE 更优。

## 4. Weighted teacher：构造目标与拟合目标必须拆开

当前实现的参数是 $\kappa,\eta$，见 [targets.py](../../../../verl/trainer/distillation/targets.py)；这里没有把口头的 ν 另定义为一个已实现参数。令 frozen anchor 为 $a$，则未归一化权重为

$$
 w_v=\begin{cases}
 a_v^{1-\eta}q_v^\eta,&\kappa=0,\\
 [(1-\eta)a_v^\kappa+\eta q_v^\kappa]^{1/\kappa},&0<\kappa\le1,
 \end{cases}
 \qquad Z=\sum_vw_v,\quad m_v=w_v/Z.
$$

$\kappa=1$ 给出概率混合，$\kappa\to0$ 给出几何混合；$\eta=1$ 时目标为 teacher。这是目标形状，不能直接把 $\kappa$ 当成拟合 divergence 的 alpha。

对同一个冻结目标，可以分别使用

$$
L_{m,R}=\mathrm{KL}(p\|m)/\eta,\qquad
L_{m,F}=\mathrm{KL}(m\|p)/\eta.
$$

MDPO-R 实际 raw 标量满足

$$
L_{\mathrm{raw}}=\frac1\eta\sum_vp_v(\log p_v-\log w_v)
=L_{m,R}-\frac{\log Z}{\eta}.
$$

冻结目标的归一化常数不产生梯度，但会影响 raw loss 的平台读数。即使 excess fitting loss 为零，$m\ne q$ 时原始 teacher KL 仍非零。这属于目标偏差，与“梯度无法把 student 推到当前目标”不同。FKL-to-target 是本实验中的几何对照，不把它的标量误称为已有 MDPO-R 训练 loss。

另一个易混对象是当前学生混合 $M=(1-\eta)p+\eta q$，令

$$
J_\eta=\frac{(1-\eta)\mathrm{KL}(p\|M)+\eta\mathrm{KL}(q\|M)}{\eta(1-\eta)}.
$$

其梯度是 $p\odot\operatorname{center}_p[\log(p/M)]/\eta$。在 $p=a$ 的起点，MDPO-R $\kappa=1$ 与 $J_\eta$ 梯度相同；离开起点后，一个目标冻结，一个随当前 student 改变，不能互换。类似地，MDPO-R $\kappa=0$ 的起始梯度等于直接 RKL，Target-F $\kappa=1$ 的起始梯度等于直接 FKL；相同第一步不保证相同 reuse 动态。

## 5. 什么叫“这个 token 对学习有贡献”

这里的 token 有两层：response 的**位置** $t$，以及该位置词表中的**候选词** $v$。二者都要分析，但不能混用份额。

- 位置 loss 可加总；同一位置内部 KL 候选项可以为负。报告正项总和、负项总和、signed 总和，不能把绝对值占比写成 KL 净贡献。
- $\|g_{z,t}\|$ 衡量该位置在独立 logits 空间的信号。L1 与平方 L2 是两种分配诊断；L2 范数本身不按候选集合线性相加。
- 判断是否改善公共指标 $D$，在独立 logits 梯度流下应看

$$
\frac{dD}{dt}=-\nabla_zD^\top\nabla_zL.
$$

正 dot 意味着充分小步的一阶下降，有限步仍可能过冲；cosine 只看方向，实际幅度另算。不同 loss 的原始数值或梯度大小受任意常数缩放影响，不能直接排名。

真实网络参数下，令 $J_t=\partial z_t/\partial\theta$，则

$$
G_t=J_t^\top g_{z,t},\quad
\dot\theta=-\frac1N\sum_tG_t,\quad
\dot D=-\nabla_\theta D^\top\frac1N\sum_tG_t.
$$

局部 logits 信号强，并不保证参数更新强或方向有利；不同位置可通过共享 Jacobian 抵消，优化器预条件也会改变方向。对实际 Adam，可使用候选组参数梯度与实际更新的投影；方法另见[梯度效用](token-gradient-mask.md)。独立 logits 实验不能冒充这些量。

### 共同下降与逐位置下降的区别

令 $G=\sum_jw_jG_j$，$K_{ij}=G_i^\top G_j$。在单位参数方向 $-G/\|G\|$ 上，位置 $i$ 的一阶变化是 $-(Kw)_i/\|G\|$，原加权平均变化是 $-\|G\|$。平均目标保证下降，单位置却可因 $(Kw)_i<0$ 而受损；共同参数梯度是原平均目标的最陡方向，也不保证其他组或其他指标最优。

固定 hidden、只更新输出投影 $W$ 时，$G_i=g_i h_i^\top$，所以

$$
K_{ij}=\langle g_i,g_j\rangle\langle h_i,h_j\rangle.
$$

该分量可从保存的完整词表梯度和 hidden 精确计算，仍不包含 decoder、共享 embedding 输入路径或 Adam 预条件。有限参数步的损伤还需实际 forward 验证。

另一种较弱的控制是在 checkpoint 的 log-prob 差分空间拟合纠错 $y=\operatorname{center}_m(\log q-\log p)$。逐位置系数和全局共同系数能区分经验方向是否可共同利用，但该空间不是参数 Jacobian。固定 $m$ 的平方残差也不是 KL：有限修正会通过 softmax 改变质量、二阶曲率及尾部风险。高代理解释率不能代替重新归一化后的 TV/双 KL，更不能代替真实参数更新和留出迁移。

## 6. 平台的可区分来源

| 机制                   | 可检验特征                                              | 对照                                                 |
| ---------------------- | ------------------------------------------------------- | ---------------------------------------------------- |
| 梯度饥饿               | 公共偏差大、局部梯度弱；等幅更新能继续改善              | 固定位置、固定目标，参考步长与等幅方向对照           |
| 目标 floor／raw 常数   | fitting excess≈0，原 teacher KL 非零；或 raw 标量留常数 | 直接计算 $m$ 处公共指标、$-\log Z/\eta$；刷新 anchor |
| 几何与尾词分配         | 优化自身 loss，却未有效改善关注的分布量                 | 候选词分桶、共同 R/F/TV、方向 dot/cosine             |
| 有限步不稳定           | 一阶方向有利，但实际 loss 增大                          | 步长缩小；不要把高温失稳都归因于目标                 |
| 共享参数冲突／表达限制 | 局部信号非零，聚合参数梯度小或无法同时拟合              | 共享参数控制、真实参数梯度投影                       |
| 访问漂移／正负抵消     | 固定位置改善与新访问位置变差同时发生                    | 冻结 histories；分开已修复、新退步及顽固组           |

这些机制可以共存。早期、后期应由固定坐标的实测变化定义：同一组位置从哪里获得 loss 降低、哪些组退步、剩余梯度是否仍可产生公共指标收益。仅从一条均值平台曲线不能识别机制，也不能据此推断准确率或共同生成前缀。

## 7. 每种几何难修复什么

以下比较固定同一 prefix 的完整词表，仍记 p 为 student、q 为 teacher。弱 logit 梯度、方向与关注指标不一致、共享参数不可共同实现是不同问题；本节先隔离前两项。

| 几何                        | 容易遗漏或难修复的区域                                                | 原因与边界                                                                                                                                                 |
| --------------------------- | --------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| RKL                         | q 明显支持、p 接近零的候选；极端错误确信                              | 拉升信号含 p log(p/q)，p 趋零时消失；softmax 居中还会让部分已高估候选的 logit 继续升高                                                                     |
| FKL                         | p、q 都小但 ratio 极错的尾词；修复 teacher 支持时对其它候选的相对过量 | 梯度 p−q 按绝对质量而非 ratio 分配，低质量相对误差很大也可弱；对 teacher 近零候选没有 RKL 的 log(p/q) 因子。并非 q 小就无梯度，p 明显过大时仍有 p 量级压制 |
| SymKL                       | 两方向冲突、尾部 ratio 与主要质量争夺更新                             | 正权混合补上部分 RKL 饥饿，却不保证两个 KL 各自下降；共享参数干扰也未消除                                                                                  |
| TV                          | 极端错误确信；同侧候选的精细 ratio 差异                               | 梯度仍有 p 因子；概率导数只看 sign(p−q)，不区分同侧 ratio 严重度；相等点不光滑                                                                             |
| JS                          | student 几乎未覆盖的 teacher 分支                                     | 梯度含 p·center(log(p/m))，有界距离不意味着不饱和                                                                                                          |
| Alpha0.5／Hellinger         | 极端 p 接近零的漏分支                                                 | 信号含 √(pq)，比 p 衰减慢但仍趋零；不能称为完全解除饱和                                                                                                    |
| 概率 MSE                    | 低概率坐标和错误确信边界                                              | 概率差再乘 softmax Jacobian，接近最优点 Hessian 为 S(q)²，弱方向更平                                                                                       |
| raw／centered logits MSE    | 完整词表的高概率质量纠错效率                                          | raw 还拟合不影响分布的公共偏移；centered 去掉偏移，却按词数给大量低质量尾词分配位移                                                                        |
| teacher-centered logits MSE | q 极小候选及 teacher 近 one-hot 时的分歧                              | q 加权抑制尾词，极端 one-hot 下加权方差恒零，即使 p 不等于 q                                                                                               |
| 温度 FKL                    | 原温度条件分布、低概率尾词预算及有限步稳定性                          | 温度改变所比较的分布与梯度预算；固定有限温度并无统一修复保证，步幅也须重新标定                                                                             |
| frozen intermediate target  | target 已拟合而 q 尚未拟合的部分                                      | 本轮目标本来是 m 而非 q；需要区分构造目标与拟合目标，刷新会改变下一轮问题                                                                                  |

这些是公式中的薄弱区域，不代表它们在当前固定池占比都很大，也不把罕见词的 ratio 误差自动视为重要语义错误。RKL 低 p 饥饿已有真实定点拟合证据；其它行的经验占比须按各自测量核对。

### 7.1 正确的 logit 符号不保证正确的概率运动

对 logit 方向 d，概率速度是

$$
\dot p=S(p)d,\qquad \dot p_v=p_v(d_v-\mathbb E_p d).
$$

单词 logit 降低时，其概率仍可能因其它词下降更快而上升。因此区分：logit 梯度符号；概率是否朝 q 移动，即 (p_v−q_v)·ṗ_v≤0；整位置某个距离是否下降，即 ∇Dᵀd≤0。三者不等价。

例如 p=(.0556,.9418,.0026)，q=(.000124,.011529,.988347)。沿未归一化 FKL 负梯度，第一词概率速度约 +.04566，虽然它已经严重高估；沿 RKL 负梯度，第二词概率速度约 +.00819、第三词约 −.000073，反而把主要质量推离 teacher。RKL/FKL 梯度 dot≈−.02766，任一目标的欧氏最陡方向都使另一 KL 一阶上升。这是三候选解析反例，不是实际模型的发生率估计。

## 8. 可以用变分优化找方向，但必须先指定修复准则和代价

### 8.1 一个逐坐标修复的解析方向，以及它的代价

在概率切空间选速度 u=q−p，它使每个候选的绝对误差同时缩小。自由分布有限路径 pα=(1−α)p+αq 的性质已由第 2 节证明。要通过 logits 实现该速度，需要

$$
d_v=q_v/p_v-1+c,\qquad S(p)d=q-p.
$$

任意常数 c 不改变分布。沿这个方向的三项导数是

$$
\dot R=-(R+F),\qquad
\dot F=1-\sum_vq_v^2/p_v=-\chi^2(q\Vert p),\qquad
\dot{\mathrm{TV}}=-\mathrm{TV}.
$$

这不是一个神秘的新 divergence；它正是 FKL 在 Fisher 几何下的自然下降方向，因为 S(p)d=−∇zF。取变分问题 min_d[∇zFᵀd+½dᵀS(p)d]，其一阶条件给出同一解，解在常数方向上不唯一。

但是 q/p 可以极大；归一化、阻尼、截断会改变原速度，不能继续无条件声称逐坐标单调。p、q 都微小但 ratio 巨大的词也可能消耗 logit 位移。对任意有界 logit 方向，|d_v|≤C 意味着 |ṗ_v|≤2Cp_v，所以不可能同时要求“任意低 p 分支立即获得有限质量”和“所有 logit 位移一致有界”。这给出真实的几何取舍；不是只找一个无饱和标量就能消除。

RKL 的 Fisher 自然方向则为 center(log q−log p)，与 FKL 的 q/p−1 不同；它绕开一层 p 因子，却仍受所选位移度量、尾部预算和共享参数实现约束。前文等幅实验没有显示均匀词表 log-ratio 方向更优。

### 8.2 比保护几个距离更强的条件：从高估词向低估词转移质量

设 e=p−q。要求每个非零误差坐标满足 e_vṗ_v≤0，已相等坐标保持ṗ_v=0，同时Σṗ_v=0。对任意可微凸 f-divergence D_f=Σq_v f(p_v/q_v)，有

$$
\dot D_f=\sum_v[f'(p_v/q_v)-f'(1)]\dot p_v\le0.
$$

原因是凸性使方括号与 e_v 同号，而归一化使减掉的常数项加总为零。因此“把概率质量从高估候选流向低估候选”，在独立位置上比只选 FKL/RKL 更一般；它足以使整类凸 divergence 不增加。TV 用同号条件单独得到相同结论。不要求每个 logit 都逐坐标接近 teacher logits。

一个可直接研究的变分形式是

$$
\max_{d,\kappa\ge0}\kappa,\quad
e_v[S(p)d]_v\le-\kappa e_v^2\;(e_v\ne0),\quad
[S(p)d]_v=0\;(e_v=0),\quad
\|d\|_2\le\rho,\quad\mathbf1^\top d=0.
$$

这里κ是最差坐标的相对误差收缩速度，目标是正确质量流的方向与效率，不是某个 loss 的数值；q/p−1 缩放后提供自由 logits 中的可行正κ。该问题的线性约束和范数球构成凸可行集，S 是对角加 rank-one，不必存储 V×V 矩阵。

困难也由该形式直接暴露：极少质量却极大 ratio 的尾词，可能把全词表统一κ限制得很小。删除这些约束或放宽为分组约束可提高效率，但将失去所有候选、所有凸 divergence 的保证。映射到受限共享参数后也可能不存在κ>0。因此这是一条比“平均几个 loss”更本质的方向候选，尚不是已经证实能训练更好的算法。

### 8.3 更注重方向的候选：最大化最差公共指标下降

对同一位置的 gⱼ=∇zDⱼ，Dⱼ∈{RKL,FKL,TV}，先设 aⱼ=gⱼ/‖gⱼ‖₂，研究

$$
\max_{\|d\|_2\le1,\,\mathbf1^\top d=0}\min_j(-a_j^\top d).
$$

它不比较各 loss 数值或百分比；任意正的 loss 常数缩放都不改变解。欧氏单位球和三个保护指标仍是设计选择，不能称为唯一正确的方向。精确零梯度要作为收敛或退化状态另行处理，不能直接除零。

TV 的这一梯度论证要求当前没有 p_v=q_v 的坐标；在折点只取 sign(0)=0 不能保证其所有方向导数。训练可选择平滑 TV 并明确改变后的保护指标，或对相关次梯度增加约束。接近对齐时也应设置梯度可靠性与停止阈值，不能把任意微小差异归一化成强信号。

利用线性最小项的 simplex 表示与凸紧集合上的 minimax，等价的对偶为

$$
\lambda^*=\arg\min_{\lambda\ge0,\,\sum_j\lambda_j=1}
\tfrac12\left\|\sum_j\lambda_j a_j\right\|_2^2,\qquad
d^*=-\frac{\sum_j\lambda_j^*a_j}{\|\sum_j\lambda_j^*a_j\|_2}.
$$

非零时每项标准化下降至少为该最小范数。若凸包包含零，则没有严格共同下降的一阶保证。在全支持、p≠q 的自由 logits 下，前述 q/p−1 提供三项严格下降方向，因此这个凸包不含零；真实共享参数空间却可能没有共同方向。实现只需每位置三个向量的 3×3 Gram 矩阵，完整词表仍须计算，归约与实际训练成本尚未测量。

这与固定 SymKL 不同：权重由当前位置梯度夹角决定，且先移除任意标量尺度。它只保护三个整位置指标，不保证每个词都单调、跨位置不受损或最终任务提高。也可能为保护几乎相反的目标而进展很慢；有限步仍须信赖域和实测。

### 8.4 把方向变成可训练的标量

一般状态依赖向量场未必是某个固定全局 loss 的梯度；需要检验混合偏导对称性。不能把求得的自适应权重直接代回原 loss 并完整求导，那会引入权重导数、改变所设计的方向。

在锚点 z₀ 冻结 λ* 和 nⱼ=‖gⱼ(z₀)‖，局部 surrogate

$$
L_{z_0}(z)=\sum_j\operatorname{sg}(\lambda_j^*/n_j)D_j(z)
$$

在锚点产生所需共同梯度的正比例。若要精确单位方向，可额外除以冻结的共同梯度范数。下一次更新刷新系数；reuse 多步持续冻结只保证起点方向，必须重新核验。也可用冻结方向的锚定二次 surrogate，但加入的距离度量仍影响真实更新。

对共享参数，实际方向来自 −Σh w_hJ_hᵀg_h，不是各位置独立 d*。应进一步用参数梯度 Gⱼ 或关键位置组梯度建立同样的变分子问题，并把实际 optimizer 的预条件纳入代价。例如 ΔθᵀMΔθ≤ρ²时，共同方向涉及 M⁻¹Gⱼ；在 Adam 前求欧氏解，不等于 Adam 执行后仍满足下降约束。权重非负、全局分母、clip 和 weight decay 都要纳入核验。

### 8.5 sampled token 与变分表示分别能改变什么

正确构造的 sampled RKL surrogate 可在完整支持、正确抽样／IS 与求导图下，期望等于完整梯度；动作未被抽到时并无该分支的本次直接信号。低 p 分支的稀缺不会因叫作 sampled 目标而消失，teacher／混合动作提议需要相应支持和权重。单次样本梯度可以与期望方向夹角很大，多次训练有效不说明方向无关。

先标准化每个随机梯度再聚合，还会改变期望：E[g/‖g‖]一般不等于 E[g]/‖E[g]‖。因此共同方向应先在完整词表或低方差组梯度上研究，不能把单 action 噪声的自适应方向直接视为无偏实现。

如果“变分优化”指给 KL 换 Fenchel／critic 对偶表示，精确求解对偶通常恢复原 divergence，原来的方向偏好仍在；近似 critic 额外带来估计误差。若指在明确代价下直接求纠错方向，则上面的自然梯度与共同下降问题是可操作形式。创新需要来自有理由的修复约束、几何或共享实现，不能只来自“变分”这个表述。

[解析反例、饱和曲线与变分方向实验](../experiments/learning-signal/loss-gradient/geometry.md#loss-direction-variational)给出 CPU 验算和图表；该候选尚未完成真实参数训练验证。
