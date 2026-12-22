# 从自回归动作到蒸馏反馈算子

[原文 §1、§4](../NATIVE_OPERATOR_THEORY_ZH.md) 将生成参数 $x$ 与评分参数 $y$ 分开。本文在同一个检查点，利用实际采到的动作和逐位置全词表梯度，估计 $\partial_1 F$，并检验 $H z+\Gamma v=0$。全程可以只生成一库。最值得先测的是按题配对的 $u^\top\Gamma v$、$u^\top H v$、两类 KL 的差以及远距离项的区间。单方向商不能确定全参数谱。

[1 轨迹恒等式](#paths) · [2 单库估计](#estimators) · [3 最小方差与长度](#variance) · [4 两种 KL 与谱](#geometry) · [5 Qwen3 实现](#qwen) · [6 统计与复核](#audit) · [7 Lean 4](#lean)

| 目标                  | 固定批次能给出的无偏量                               | 还需要什么                                             |
| --------------------- | ---------------------------------------------------- | ------------------------------------------------------ |
| 逐回答平均            | $\Gamma v$、所有指定的因果分项                       | 生成规则可微，得知实际动作分数                         |
| 按有效 token 平均     | $\mu^2\Gamma v$、$\mu^2 H z$，其中 $\mu=\mathbb E L$ | 恢复绝对尺度需外部信息，或允许抽样失败，或接受比值偏差 |
| 正负反馈越界          | $u^\top\mu^2(\Gamma\pm H)u$                          | 判方向要定曲率符号，判模态还要检验向量方程             |
| 全参数 $\mathcal K v$ | 任一预先固定候选 $z$ 的缩放残差                      | 求解与复核分开，误差上界还需最小奇异值下界             |

<a id="paths"></a>

## 1 两种长度归约都有严格的因果展开

### 1.1 可见历史和停止

采用 [setup.tex](../setup.tex) 和 [pair.tex](../pair.tex) 的有限树。提示 $Q$ 的分布固定。$h_t=(Q,a_{<t},t)$ 是第 $t$ 次决策前的完整历史，$\mathcal F_{t-1}$ 是其信息集。$I_t=\mathbf1_{\{L\ge t\}}$ 在决策前可知。$1\le L\le T$，计入实际采到的停止动作。到上限不添加动作，停止后补零。温度、合法 ID、重复检测和停止规则固定。若还抽取独立随机数，纳入历史，若停止本身有参数化概率，则将其作为带分数的决策。条件支撑在邻域中固定且为正，生成概率可微，损失二次可微。非有限提示空间另需所用导数的局部可积控制与方差分析中的二阶矩。以下等式指实数运算。

列向量 $X_s=I_s\nabla_x\log\pi_x(a_s\mid h_s)|_\theta$，$S_t=\sum_{s\le t}X_s$，$S_0=0$。令 $\xi_s=X_s^\top v$，$P_t=S_{t-1}^\top v$。$g_t=\nabla_y\ell(y;h_t)|_\theta$，$f_t=u^\top g_t$，失活时置零。方向和教师预先固定。生成律 $\pi$ 与损失中的学生分布 $p$ 可以不同。由逐行概率和为一，

$$
\mathbb E[X_s\mid\mathcal F_{s-1}]=0,\qquad
\nabla_x\log\Pr_x(\tau\mid Q)|_\theta=S_T,\qquad
\partial_v\mathbb E_x B(\tau)|_\theta=\mathbb E[B S_T^\top v].
\tag{1}
$$

后两式由路径概率连乘和逐项微分得到，$B$ 随路径变，评分参数固定。不同时间的分数正交。特别地，若 $B_t$ 在动作 $t$ 前可知，则 $\mathbb E[B_t S_T^\top]=\mathbb E[B_t S_{t-1}^\top]$。这是以下删项的依据。

记 $d_x$ 为所选训练律，$F(x,y)=\mathbb E_{d_x}g(y,h)$，$G=F(\theta,\theta)$，$H=\partial_2 F$，$\Gamma=\partial_1 F$，均取于 $(\theta,\theta)$。若 $H$ 可逆，$\mathcal K=-H^{-1}\Gamma$。只有 $G=0$ 时才可直接在此点对冻结零点支应用隐函数定理，$H\succ0$ 才给出严格极小点的充分条件。非零点下的 $H,\mathcal K$ 均使用原参数坐标。

### 1.2 定理一 按有效 token 平均

设 $\mu=\mathbb E L$，$d^{\rm tok}=a/\mu$，$a(h)=\Pr(I_t=1,h_t=h)$。完整树节点只有一条到达路径。令 $b=\nabla\mu/\mu$，则

$$
\nabla\log d^{\rm tok}(h_t)=S_{t-1}-b,\qquad
b=\frac1\mu\mathbb E\sum_t I_t S_{t-1},
$$

$$
\boxed{\displaystyle
\Gamma_{\rm tok}=\frac1\mu\sum_{s<t}
\mathbb E[I_t(g_t-G) X_s^\top]
=\frac1\mu\sum_{s<t}\operatorname{Cov}(I_tg_t,X_s)-G b^\top .}
\tag{2}
$$

**证明。** 到达概率只含前 $t-1$ 个动作。对 $L=\sum I_t$ 使用式 (1) 得 $b$。将对数导数代入 $\Gamma$ 并用 $\mathbb E X_s=0$ 即得。协方差是在所有原始轨迹上取，若先按存活到 $t$ 筛选，$\mathbb E[X_s\mid I_t=1]$ 一般非零。合并多个历史成同一状态时，对上述节点分数按该状态的质量取条件平均，这直接来自对概率之和求导。

**长度效应的独立读数。** 记 $p_t^+=\Pr(I_t=1)>0$，$m_t=\mathbb E[g_t\mid I_t=1]$。式 (2) 每条边的分子等于

$$
p_t^+\operatorname{Cov}(g_t,X_s\mid I_t=1)
+(m_t-G)\mathbb E[I_t X_s]^\top .
$$

加减 $m_t$ 即证。即便所有存活路径在同一深度的条件梯度完全相同，只要深度之间的梯度不同，停止仍能反馈。可独立报 $\partial_v\log\mu$、各深度存活质量导数及未减 $Gb^\top$ 的和。零点处仅全局分母项消失。

### 1.3 定理二 逐回答平均

记 $d^{\rm seq}(h_t)=a(h_t)w_t(h_t)$，$w_t=\mathbb E[1/L\mid h_t,I_t=1]$。对从 $t$ 开始的条件路径求导，得到

$$
\nabla\log d^{\rm seq}(h_t)
=S_{t-1}+
\frac{\mathbb E[(S_T-S_{t-1})/L\mid h_t,I_t=1]}{w_t}.
\tag{3}
$$

这里第二项包含当前动作。直接展开为 $\mathbb E\sum_{t\le L}g_t S_{t-1}^\top/L$ 加上 $\mathbb E\sum_{t\le L}g_t(S_T-S_{t-1})^\top/L$。不能丢掉第二项。

**等价的严格上游展开。** 对活跃前缀定义 $m_0^{\rm run}=0$，$m_t^{\rm run}=\sum_{j\le t}g_j/t$，$\Delta_t=m_t^{\rm run}-m_{t-1}^{\rm run}=(g_t-m_{t-1}^{\rm run})/t$。停止后保持均值不变，令增量为零。则

$$
\boxed{\displaystyle
\Gamma_{\rm seq}=\sum_{s<t}\mathbb E[I_t\Delta_t X_s^\top]
=\mathbb E\sum_{s\le L}(m_L^{\rm run}-m_s^{\rm run})X_s^\top.}
\tag{4}
$$

**证明。** $m_L^{\rm run}=\sum I_t\Delta_t$ 逐路径成立，每个增量在动作 $t$ 前可知。用式 (1) 删去 $s\ge t$，换序后再望远镜求和。每项都是协方差。这里的 $s\to t$ 表示动作对第 $t$ 次**均值变化**的贡献。若追踪原位置 $g_j/L$，需保留式 (3) 的后缀分数。两种归因总和相同，分格未必相同。定长时也可选 $g_t/T$ 作增量，此时与式 (2) 逐边期望一致，因为 $I_t=1$。

**最小检验。** 首步以 $\sigma(x)$ 继续，否则停止，继续则再走一步。取 $f_1=1,f_2=0,x=0$。逐答期望 $1-\sigma(x)/2$ 的导数为 $-1/8$，只用原位置的前缀分数给零。式 (4) 的第二步增量为 $-1/2$，乘以继续概率和继续分数各 $1/2$ 恢复 $-1/8$。按 token 期望 $1/(1+\sigma(x))$ 的导数则为 $-1/9$。这些标量梯度可由二元 FKL 在学生 logit $4y$、教师概率 $1/4$ 和第二步零斜率实现，生成继续率可另由固定温度或单独坐标指定。

**更一般的归约。** [length.tex](../length.tex) 的权重 $L^\alpha$ 对应 $F=\mathbb E[L^\alpha m_L^{\rm run}]/\mathbb E L^\alpha$。在每条活跃边上，把式 (4) 中的 $\Delta_t$ 换成 $t^\alpha(m_t^{\rm run}-G)-(t-1)^\alpha(m_{t-1}^{\rm run}-G)$，首项的前值定义为零，最后除以 $\mathbb E L^\alpha$。对商求导并把两个终值之差逐路径展开即证。若样本过滤或位置权重依赖最终答案，先对整条路径的带权分子与分母使用式 (1)。只有能写成决策前已知增量时才可如此删项，末尾可加一个无动作的结算位置。若筛选依赖参数且跨过不连续阈值，以上可微性不再自动成立。

<a id="estimators"></a>

## 2 一批当前策略回答能无偏估计什么

### 2.1 单条轨迹只需两个一维数组

先写标量公式。将 $f_t$ 换成 $g_t$ 就给出向量估计器。让 $W_{st}$ 是预先指定的边权，只在 $s<t$ 上取值。全和取一，滞后带取 $\mathbf1_{\{l\le t-s\le r\}}$，深度格再乘 $s,t$ 所属区间指示。令

$$
R_t(W)=\sum_{s<t}W_{st}\xi_s,\quad
A=\sum_{t\le L} f_t,\quad
C_W=\sum_{t\le L}f_t R_t(W),\quad
D_W=\sum_{t\le L}R_t(W).
$$

$W=1$ 时 $R_t=P_t$。给定边集合，以下 $b_W$ 表示相应的 $u^\top\Gamma v$，$a$ 表示 $u^\top H z$，$z$ 为固定候选。令 $B_z=\sum_{t\le L}u^\top \nabla_y^2\ell_t z$。由式 (2)、(4)，

$$
\begin{aligned}
b_W^{\rm tok}&=\frac{\mu\,\mathbb E C_W-\mathbb E A\,\mathbb E D_W}{\mu^2},&
a^{\rm tok}&=\frac{\mathbb E B_z}{\mu},\\
b_W^{\rm seq}&=\mathbb E\sum_{t\le L}
\frac{f_t-\bar f_{t-1}}{t} R_t(W),&
a^{\rm seq}&=\mathbb E[B_z/L],
\end{aligned}
\tag{5}
$$

其中 $\bar f_s=s^{-1}\sum_{j\le s}f_j$，$\bar f_0=0$。逐答公式直接取样本平均。按 token 若已知 $\mu,G$，可直接平均 $(C_W-u^\top G D_W)/\mu$。已知 $\mu$ 而未知 $G$ 时用下节双样本式除以真 $\mu^2$。确定性定长取 $C_W/T$ 即可。

**向量不需逐位置反传。** 令 $R_t=R_t(W)$。逐答样本等于 $\sum_j w_j f_j$，其中

$$
w_j^{\rm seq}=\frac{R_j}{j}-\sum_{t=j+1}^{L}\frac{R_t}{t(t-1)}.
\tag{6}
$$

这是把 $\bar f_{t-1}$ 展开收集 $f_j$ 的系数。全和时还有 $w_j^{\rm seq}=\sum_{s\le L}\xi_s/L-\sum_{s=j}^L\xi_s/s$，由式 (4) 末式得到。两式给同一个逐轨迹向量。求 $\nabla_y\sum_j\operatorname{stopgrad}(w_j)\ell(y;h_j)$ 就给该向量。权重可含未来动作，反传时一律固定。若同时对权重求导会混入分数导数。固定来源对照应把生成参数导数置零，即使这份库恰好由当前学生生成。

### 2.2 定理三 消去未知平均长度的双样本方程

设 $n\ge2$ 个独立同分布的提示簇。每簇固定相同数目的条件独立回答，把 $(L,A,C_W,D_W,B_z)$ 各自在簇内求平均，仍记为下标 $i$。单回答就是特例。定义 $U(X,Y)=\sum_{i\ne j}X_iY_j/[n(n-1)]$。令

$$
\widehat N_W=U(C_W,L)-U(A,D_W),\qquad
\widehat M_z=U(B_z,L),\qquad \widehat Z=U(L,L).
\tag{7}
$$

则 $\mathbb E(\widehat N_W,\widehat M_z,\widehat Z)=\mu^2(b_W^{\rm tok},a^{\rm tok},1)$。因此对固定 $z$，$\widehat M_z+\widehat N_1$ 无偏估计 $u^\top\mu^2(H z+\Gamma v)$。不需要先估 $G$ 或 $\mu$。所有期望式对向量逐坐标成立。$a=u^\top H u>0$ 时，$r_u=-b_1/a>1$ 等价于 $b_1+a<0$，$r_u<-1$ 等价于 $b_1-a>0$。两项的有符号检验都可直接在式 (7) 上做。

**证明与实现。** $i\ne j$ 保证乘积期望分离。$n(n-1)U(X,Y)=(\sum X)(\sum Y)-\sum X_iY_i$，复杂度线性。定义 $L_{-i},D_{-i}$ 为其余簇的均值，则 $\widehat N_W$ 是各簇内

$$
\sum_{t\le L_i}\underbrace{\big(L_{-i}R_{it}-D_{-i}\big)}_{w^{\rm tok}_{it}} f_{it}
\tag{8}
$$

先逐答再逐簇平均的结果，式中 $L_i$ 作求和上限时指该条回答的实际长度。$D_{-i}$ 对所有位置相同，包括第一位。它来自全局归一化对 $G$ 的乘法。先按簇汇总 $L,D$ 的标量再反传，不存每题一个参数向量。对整库加同一常向量到 $g_t$，$\widehat N_W$ 逐样本不变，因为 $U(D_W,L)=U(L,D_W)$。这也是分片归约的单元测试。

$\widehat N_W/\widehat Z$ 是一致的比值估计，一般有偏。同库求解 $\widehat M_z+\widehat N_1=0$ 也不使 $z$ 无偏。实际小批目标若为 $\partial_x\mathbb E[\sum_i A_i/\sum_i L_i]$，无偏式是该随机比值乘批内所有轨迹的总分数再取平均，直接对联合路径律用式 (1)。它与式 (5) 的总体比值导数不同。

### 2.3 固定库的限制和精确抽样法

**不可行范围。** 在只观测 $n$ 条独立轨迹和这些轨迹上的模型量、对未知提示律一致有效的模型中，不存在总能输出且对 $b^{\rm tok}$ 普遍无偏的固定 $n$ 统计量。让提示有两类，第二类的未知占比为 $\lambda$。第一类必长一，第二类采用 §1.3 的两步树，均取 $f_1=1$。于是 $\mathbb E A=1$，$\mu=1+\lambda\sigma(x)$，$x=0$ 时

$$
b^{\rm tok}=-\frac{\lambda/4}{(1+\lambda/2)^2}.
$$

条件于全部提示类型，样本分布与 $\lambda$ 无关，包括所有 JVP 和辅助随机数。对类型串求和使任何可积统计量的期望成为至多 $n$ 次多项式。上式非多项式，矛盾。对已知提示分布并允许枚举整树或外部已知矩的算法，此证明不适用。

**允许报告抽样失败时可恢复绝对尺度。** 每个独立提示只取一条，另抽独立均匀数，以 $L_i/T$ 接受整条回答。若接受数 $m<2$ 就报告不足。否则在接受集中计算

$$
\widehat b_{\rm acc}=\frac1m\sum_i \frac{C_{W,i}}{L_i}
-\frac1{m(m-1)}\sum_{i\ne j}\frac{A_i}{L_i}\frac{D_{W,j}}{L_j}.
\tag{9}
$$

每个 $m\ge2$ 下都严格无偏，向量 VJP 权重为 $(R_{it}-\operatorname{mean}_{j\ne i} D_{W,j}/L_j)/L_i$，再对 $m$ 条取平均。括号里的均值指各条比值的平均。证明是条件于接受标记，接受轨迹独立且服从 $L\,d\Pr/\mu$，代入式 (5) 即得。与接受后每答均匀抽一个位置的交叉估计相比，式 (9) 条件于整条轨迹积分掉位置随机性，由全方差公式方差不增。成功率为 $1-(1-p)^n-np(1-p)^{n-1}$，$p=\mu/T$。若失败时填零，无条件期望只剩成功率乘目标。若继续独立采到两条成功，平均需 $2T/\mu$ 条，由两次几何等待时间相加得到。长短混合且 $p$ 小时优先用式 (7) 的全库检验。

**固定题库与多次生成。** 若目标是事先列出的等权 $n$ 题，题分布无抽样，题间未必同分布。此时跨题去掉对角会改变目标。可在各题独立拆两组生成，分别作全题均值，交叉相乘再交换组求均值。两组条件独立即保证估计给定题库的总体乘积。只有一条时可改报比值或重新定义随机提示目标。式 (9) 的二项成功率也要求独立同分布。

### 2.4 滞后曲线和深度图

每个连续滞后带只需对 $\xi$ 的前缀和取两次索引，相交深度窗同理。所有单滞后标量可用零填充长度至少 $2L-1$ 的互相关，

$$
C_k=\sum_{s=1}^{L-k}\xi_s f_{s+k},\qquad
D_k=\sum_{s=1}^{L-k}\xi_s,\quad k=1,\ldots,L-1 .
$$

反转 $\xi$ 与 $f$ 作线性卷积，零基下取 $L-1+k$ 项，展开卷积即证。逐答把 $f_t$ 换成式 (5) 的增量，去掉 $D_k$。每条时间 $O(L\log L)$、空间 $O(L)$。完整三角表本身有 $L(L-1)/2$ 个元素，16,384 时为 134,209,536 个。矩形深度格可流式按 $t$ 累积各源区间的分数和。边划分互斥且穷尽时，式 (5) 至 (9) 逐样本可加，接受法须共用同一批接受标记。每个额外的独立**向量**输出通常要另做一次加权 VJP，标量曲线不用。

<a id="variance"></a>

## 3 因果控制变量、长回答与中心差分

### 3.1 定理四 整个统计量的最优基线

令 $Y$ 为任一平方可积的原始估计量，标量或列向量，例如式 (4) 的一条读数。取适应于 $\mathcal F_s$ 的平方可积鞅差特征列 $\phi_s\in L^2(\mathcal F_s)$，满足 $\mathbb E_{s-1}\phi_s=0$，记 $V_s=\mathbb E_{s-1}\phi_s\phi_s^\top$，$\mathbb E_{s-1}$ 表示条件于 $\mathcal F_{s-1}$。在所有 $\mathcal F_{s-1}$-可测（可预测）矩阵 $B_s$ 中，最小化 $Y-\sum B_s\phi_s$ 的协方差（半正定序）的一组解为

$$
B_s^*=\mathbb E_{s-1}[Y\phi_s^\top] V_s^\dagger,\qquad
\operatorname{Cov}(Y_B)-\operatorname{Cov}(Y_{B^*})
=\sum_s\mathbb E[(B_s-B_s^*)V_s(B_s-B_s^*)^\top].
\tag{10}
$$

要求各乘积平方可积，系数在 $V_s$ 的零空间上任意。取 $\phi_s=\xi_s$，分母非零时 $b_s^*=\mathbb E_{s-1}[Y\xi_s]/\mathbb E_{s-1}\xi_s^2$。若只优化单项 $Y=\xi_s R_s^{\rm future}$，退化为以 $\xi_s^2$ 加权的未来回报均值。对整个和，分子还包括其他位置与 $\xi_s$ 的交叉项。

**证明。** 由 $\phi_s\in L^2(\mathcal F_s)$ 与 $\mathbb E_{s-1}\phi_s=0$，不同 $s$ 的可预测乘积正交（对较晚者先条件于其前一步 $\sigma$-代数即可）。$V_s$ 的零方差线性组合条件下几乎处处为零，故 $B_s^* V_s=\mathbb E_{s-1}Y\phi_s^\top$。残差与每个允许项正交。展开二次型得到式 (10)。协方差在半正定序下产生非零缩减（$\operatorname{Cov}(Y_B)-\operatorname{Cov}(Y_{B^*})\succeq 0$ 且非零）当且仅当至少有一项投影 $(B_s-B_s^*)V_s^{1/2}$ 非零；高维向量情形中该差矩阵可能秩亏，并不自动保证正定意义下的全方向严格缩减。对整批式 (7)，可先揭示所有提示、再依次揭示各条动作，以整个批统计量为 $Y$，得到同样的最优式。只优化单轨迹并不保证对双样本核最优。

**Rao–Blackwell 化与可算的近似。** 若随机性仅来自提示与动作，令 $Q_s(a)=\mathbb E[Y\mid\mathcal F_{s-1},a_s=a]$。所有动作函数的最优控制项为

$$
Q_s(a_s)-\sum_a\pi_s(a)Q_s(a)
=\mathbb E[Y\mid\mathcal F_s]-\mathbb E[Y\mid\mathcal F_{s-1}].
\tag{11}
$$

望远镜求和后只剩 $\mathbb E[Y\mid Q]$，也是任何这种修正的条件期望，故达到全方差下界。用固定预测 $\widehat Q_s$ 替代时仍无偏，超出下界的协方差恰为 $\sum_s\mathbb E\operatorname{Cov}_{a\sim\pi_s}[(Q_s-\widehat Q_s)(a)\mid\mathcal F_{s-1}]$，由鞅差正交即证。全词表 logits 给出当前动作的积分权重，无法凭空得到所有后续前缀上的真 $Q_s$。若只将每一条边分别条件化在不同历史上，总和方差未必下降，[variance.tex](../variance.tex) 的跨位置抵消正是这一风险。给定同一信息集再对**整个和**取条件期望才有无条件的方差保证。

**低成本做法。** 在独立发现题上，以每条完整统计量 $Y_i$ 作响应，对特征和 $Z_{ij}=\sum_s c_{js}(h_s)\xi_s$ 回归，含截距。可取 $c_{js}$ 为常数、深度带、$P_s$、过去 $k$ 步外的分数和、至当前的 $\bar f_s$ 或这些量的乘积。再加 $\mathbf1_{\{a_s\in E\}}-\pi_s(E)$，$E$ 可取停止 ID 集合，也可用下文已算的条件词表函数减 $\pi_s$ 均值。总体最优固定系数是 $\operatorname{Cov}(Y,Z)\operatorname{Cov}(Z)^\dagger$，把式 (10) 的正规方程应用于整列 $Z$ 即证。以发现集岭回归拟合并冻结，复核集减 $\widehat B Z$。若没有额外题，可在同库按题留组拟合，测试题整簇不参与训练。逐折条件期望仍不变，区间需计入重拟合。不可把实际最终长度或当前所采动作塞入 $c_{js}$。即使 $Y=\xi_1=\pm1$ 等概率，错用 $b_1=\xi_1$ 就会把零均值改成 $-1$。

式 (7) 可对独立的两簇组成的对称核拟合，或对 $C,D$ 分别减零均值特征后再与独立簇相乘。用后者时，两个簇都须与拟合数据独立。向量情形可取 $c_{js}=g_s$，控制项 $\sum_s g_s\xi_s$ 只需把相应系数并入同一次 VJP。其均值由决策前可知性为零。拟合有限特征仅在总体最优或有独立方差验证时才能宣称改善。

### 3.2 方差的长度上界与达到阶数的例子

令 $\mathbb E_{s-1}\xi_s^2\le \sigma^2 I_s$，$|f_t|\le B$。以下为每条方差，独立平均 $n$ 条除以 $n$，有簇时以簇为单位。令 $\|\cdot\|_{L^2}$ 表示均方根。由分数正交，

$$
\|P_t\|_{L^2}^2\le \sigma^2\mathbb E\min(L,t-1),\quad
\left\|\sum_{s=(t-k)\vee1}^{t-1}\xi_s\right\|_{L^2}^2\le k\sigma^2 .
$$

1. 定长 $L=T$，$Y=T^{-1}\sum f_tP_t$。平方均值不超过平均平方，故 $\operatorname{Var}Y\le B^2\sigma^2(T-1)/2$，最近 $k$ 步的版本至多 $B^2\sigma^2 k$。无需独立梯度。
2. 随机长度，真均值已知的 token 式 $Y=(C_1-u^\top G D_1)/\mu$ 中，$|f_t-u^\top G|\le 2B$。逐路径 Cauchy 不等式给 $\mathbb E Y^2\le 4B^2 T\sum_t\mathbb E P_t^2/\mu^2\le 4B^2\sigma^2 T^2/\mu$。下标 $1$ 在此表示全边。对式 (7) 的未对称核 $C_i L_j-A_i D_j$，$\mathbb E C^2\le B^2\sigma^2 T^2\mu$，$\mathbb E D^2\le\sigma^2 T^2\mu$，$\mathbb E L^2\le T\mu$，$|A|\le BL$。独立性及 $(x-y)^2\le2(x^2+y^2)$ 给除以真 $\mu^2$ 后的核二阶矩上界 $4B^2\sigma^2 T^3/\mu^2$。对称化后所有配对的平均，等于在随机排列中取 $\lfloor n/2\rfloor$ 个不交对平均再条件于数据，故方差至多再除以 $\lfloor n/2\rfloor$。若 $\mu\asymp T$，两种上界均为 $O(T/n)$。短答占多数时要保留长度矩，不能直接代入平均长度替换上限。
3. 逐答式 (4) 的均方根不超过 $2B\sigma\sum_{t=2}^T\sqrt{t-1}/t\le4B\sigma\sqrt T$，由三角不等式和积分比较得到。近 $k$ 步取 $\sqrt{\min(k,t-1)}$，得到 $O(B^2\sigma^2 k[1+\log(T/k)]^2)$ 方差上界，$1\le k\le T$。这些都是最坏情形上界。向量情形以梯度范数界和协方差迹替代。

**线性增长可达到。** 定长，提示给出独立均匀符号 $Z$，$f_t=Z$，$\xi_s$ 独立均匀符号。总体 $G$ 在该投影上为零，$Y=Z\sum_s(T-s)\xi_s/T$，方差 $(T-1)(2T-1)/(6T)$，而真反馈为零。预测系数 $Z(T-s)/T$ 将噪声完全消去。即使全局均值已知也可能需要按题基线。逐答增量对此常量自动给零。要使逐答增量也达到线性阶，取前 $T/2$ 步 $f=0$，后半 $f=Z$，则前半每个 $\xi_s$ 的系数为 $Z/2$，已贡献 $T/8$。这些例子可令二元学生 logit 为 $2x+4y$，$v$ 读 $x$，$u$ 读 $y$，原点取教师概率 $1/2-f_t/4$。分数为 $\pm1$，FKL 的 $y$ 梯度正是 $f_t$。

### 3.3 截断、误差控制和无偏消噪

以定长为例，设每个滞后 $j$ 有 $|\mathbb E f_t\xi_{t-j}|\le c_j$。则截断偏差不超过 $\sum_{j>k} c_j$，因为每个滞后最多 $T$ 项。$c_j=C\rho^{j-1}$、$0<\rho<1$ 时界为 $C\rho^k/(1-\rho)$。随机长度直接对式 (5) 的已归约各滞后求绝对值再相加。若局部和 $Y_t^{(k)}=f_t\sum_{s=(t-k)\vee1}^{t-1}\xi_s$ 满足 $\sup_t\sum_j|\operatorname{Cov}(Y_t^{(k)},Y_j^{(k)})|\le V_k$，则 $n$ 条均值的方差至多 $V_k/(nT)$，由展开双和可得。举例，若 $V_k\le C_0 k$，可用 $C_0k/(nT)+C^2\rho^{2k}/(1-\rho)^2$ 选窗。几何衰减和协方差行和都是额外假设。反例取 $f_t=\xi_{t-k-1}$（索引不足置零，独立均匀符号），近 $k$ 步期望为零，全量为 $(T-k-1)/T$。

**保留远距离均值的办法。** 将远项 $Y_{\rm far}=\sum_t d_t P_{t-k}$ 单列，$P_j=0$ 对 $j\le1$，$d_t$ 为已归约的梯度或增量。任取在动作 $t-1$ 前确定的函数 $\psi_t(a_{t-1})$，$k\ge1$。用

$$
Y_{\rm far}^{\,c}=\sum_{t>k+1}P_{t-k}
\left[d_t-\psi_t(a_{t-1})+\sum_a\pi_{t-1}(a)\psi_t(a)\right].
\tag{12}
$$

$P_{t-k}$ 在该动作前已知，所减项条件均值为零，故不引入截断偏差。条件于 $\mathcal F_{t-2}$，$d_t$ 常是动作 $t-1$ 的确定函数，包括失活为零。若能精确预测它，式 (12) 就对该项积分掉最后一次随机选择。对总和的最优性仍看式 (10)。实际可只取 $\psi_t=\beta(h_{t-1})\xi_{t-1}(a)$，其均值已知为零。式 (7) 对 $C,D$ 各做同一处理。若不愿拟合，至少将全量、近窗、远项同时存下。无衰减保证时报告远项的独立区间，近窗的窄区间不能代替全量。

**可精确积分的一步是停止。** 给定 $h_s$，令 $E_s$ 为会使下一步不再活跃的动作集合。它包括双 EOS、能触发重复停止的动作，且 $s=T$ 时为全部合法动作。假设停止是该动作与历史的确定函数。定义

$$
p_s^{\rm stop}=\pi_s(E_s),\qquad
d_s^{\rm stop}=\sum_{a\in E_s}\pi_s(a)\xi_s(a)=\partial_v p_s^{\rm stop},
\qquad
U_s=\sum_{j<s}W_{j,s+1}\xi_j .
$$

$E_s$ 在局部不随参数改变。对 $s<T$，当前前缀的词表足以精确计算

$$
\begin{aligned}
\mathbb E_{s-1}I_{s+1}&=I_s(1-p_s^{\rm stop}),\\
\mathbb E_{s-1}[I_{s+1}R_{s+1}]&=
I_s\big[(1-p_s^{\rm stop})U_s-W_{s,s+1}d_s^{\rm stop}\big].
\end{aligned}
$$

证明是把 $R_{s+1}=U_s+W_{s,s+1}\xi_s$ 代入，并用所有合法动作的分数均值为零。对于仅滞后一位的 $D_W$，条件均值恰是负的停止概率导数，连采样动作都不需代入该项。对于任意 $W$，两行左侧的随机变量各减右侧给出鞅差 $Z_s^L,Z_s^D$。可在式 (7) 前把 $L,D$ 分别减去这些差的和，把 $C$ 减去 $\sum_s m_s^* Z_s^D$，其中 $m_s^*$ 可取 $f_s$ 或预测的下一位置梯度。向量情形取 $g_s$ 时只需修改位置 $s$ 的权重。每种替换都保持该矩的期望，跨簇相乘仍然无偏。若下一步存活时的 $f_{s+1}$ 已由 $h_s$ 决定且等于 $m_s^*$，这恰好是积分掉这一步动作的条件期望。否则只是控制变量，整体系数用式 (10) 或独立回归校准。用于比值的 $\widehat Z$ 可保留原正长度。

下面实现全边 $W=1$。在 `scan` 的每个位置块，先按实际规则得到布尔矩阵 `stop`。纯双 EOS 可直接索引两列，重复停止须检查追加哪一个 ID 会完成规定模式。若不能完整重建，可只对“抽到双 EOS”事件单独做中心化控制，不能把它当作全部停止事件。代码的最后一行按回答上限处理，提前停止的最后一个真实动作仍然产生控制项。

```python
def stop_mass(lp, dz, stop):
    pi = lp.exp()                          # legal log-prob from scan
    score = dz - (pi * dz).sum(-1, keepdim=True)
    on_stop = pi * stop
    return on_stop.sum(-1).double(), (on_stop * score).sum(-1).double()

def stop_controls(xi, stop_p, stop_d, horizon):
    # Inputs concatenate all active rows. Index i is decision s=i+1.
    R = band(xi)
    s = torch.arange(1, len(xi) + 1, device=xi.device)
    live = (s < len(xi)).to(xi)
    usable = (s < horizon).to(xi)
    ZL = usable * (live - (1 - stop_p))
    ZD = usable * (live * (R + xi) - ((1 - stop_p) * R - stop_d))
    return ZL, ZD
```

例如全和的 `C` 改成 `f @ (R - ZD)`，`D` 改成 `R.sum() - ZD.sum()`，`L` 改成 `len(xi) - ZL.sum()`。对式 (8)，若 $m_s^*=f_s$，则 $R_{it}$ 换成 $R_{it}-Z_{it}^D$，其他题的两个均值也据各自修正后的矩计算。全量区间按新的每题矩重算。此修正只用于 token 的这些矩，不能直接将修正后的长度代入逐答随机分母。

### 3.4 与中心差分在同一预算下比较

先假设两端每条读数对相应的场无偏，目标 $b=m'(0)$，$m(e)=u^\top F(\theta+ev,\theta)$。$n$ 条中心生成对 $n/2$ 对双侧生成，$n$ 偶数，每对之差的方差为 $D(e)$，独立对之间不相关。单库统计量的每条方差为 $V$。中心差分偏差 $\delta_e=[m(e)-m(-e)]/(2e)-b$。精确比较为

$$
{\rm MSE}_{\rm score}=\frac Vn,\qquad
{\rm MSE}_{\rm FD}=\frac{D(e)}{2ne^2}+\delta_e^2,\qquad
{\rm score\ 胜出}\iff V<\frac{D(e)}{2e^2}+n\delta_e^2.
\tag{13}
$$

这是独立平均方差加偏差平方。若两端使用共同随机数，$D$ 必须含 $-2\operatorname{Cov}(Y_+,Y_-)$。式 (13) 给任意指定倍数的条件，例如右侧大于 $10V$ 就有十倍 MSE 优势。若 $\sup|m'''|\le M$，Taylor 余项给 $|\delta_e|\le Me^2/6$，上界不能用作单库胜出的下界。若 $D(e)\sim d e^\alpha$、$0\le\alpha<2$ 且 $|\delta_e|\sim c e^2$、$c,d>0$，平衡两项得小半径最优阶 $e\asymp n^{-1/(6-\alpha)}$、MSE 阶 $n^{-4/(6-\alpha)}$。这是固定视野、限定小半径的结论，系数可随长度变化。变长比值需另计两端有限样本偏差和实际方差，式 (7) 的 $V/n$ 可改用 §6 的核方差。若预算为 GPU 时间，应以实测吞吐分别换算两边的条数。仅凭 $L,n$ 无统一胜负。

**可逐项复算的交界。** 取定长二元动作 $a_s=\pm1$，学生 logit $2x+4y$，$x$ 生成、$y$ 方向读出，中心为零。教师概率 $1/2-a_{t-1}/4$，首位 $1/2$。在中心评分，FKL 给 $f_1=0$、$f_t=a_{t-1}$，中心分数 $\xi_s=a_s$，故 $m(e)=(T-1)\tanh(e)/T$。单库全和为

$$
Y=\frac{T-1}{T}+\frac1T\sum_{1\le i<j\le T-1}a_i a_j,\qquad
V_k=\frac1{T^2}\sum_{j=1}^{T-1}\big(\min(k,j)-1\big).
$$

不同无序对的乘积正交，因为有独立符号只出现一次。故最近 $k$ 步的方差是 $V_k$，$V_T=(T-1)(T-2)/(2T^2)$，$V_1=0$。本例截断恰好无偏，式 (12) 取 $\psi_t(a)=a/T$ 也把全部远项精确清零。与之比较，记 $d=\tanh(e)>0$，

$$
\delta_e=\frac{T-1}{T}(d/e-1),\quad
D_{\rm ind}=\frac{2(T-1)(1-d^2)}{T^2},\quad
D_{\rm paired}=\frac{4(T-1)d(1-d)}{T^2}.
$$

独立时相加两个方差，同一均匀数逆采样时每位置的差以概率 $d$ 为二，余下为零。以下按式 (13) 直接计算，$n=128,e=0.10$，表中单库未加控制。

| $T$    | 单库 MSE | 独立差分 MSE | 同随机数差分 MSE |
| ------ | -------- | ------------ | ---------------- |
| 32     | 0.003548 | 0.023427     | 0.004255         |
| 128    | 0.003815 | 0.006007     | 0.001098         |
| 512    | 0.003883 | 0.001519     | 0.000284         |
| 16,384 | 0.003906 | 0.0000582    | 0.0000196        |

$T=16,384$ 时，在此固定半径下，单库胜过独立差分需 $n>44,809.68$，胜过配对差分需 $n>45,258.55$。若 $T=32$ 且 $e=0.01$，独立差分仅方差项就是全和方差的 $2(1-d^2)/[(T-2)e^2]>660$ 倍。上述数字是反例树的解析值。它同时说明缩小半径的代价、长程噪声的代价以及控制变量可以改变比较结果。

<a id="geometry"></a>

## 4 两个全词表 KL 怎样改变反馈谱

### 4.1 词表上的同一个内积

固定前缀，省略 $t$。学生评分 logits 为 $z$，$p=\operatorname{softmax}z$，教师 $q$ 固定，二者在同一评分支撑上正。把评分温度吸收到 $z$。写 $J=\partial_\theta z$，$j_u=Ju$，$\widetilde j_u=j_u-\mathbb E_p j_u$，$k_{uv}=\partial_{uv}^2z$。定义中心化残差

$$
\lambda=\log p-\log q,\qquad
e_R=\lambda-\mathbb E_p\lambda,\qquad e_F=1-q/p.
$$

**定理五。** 设 $D\in\{R,F\}$，$c_D=p\odot e_D$。则

$$
g_D=J^\top c_D,\qquad f_D(u)=\langle \widetilde j_u,e_D\rangle_p,\qquad
c_F=p-q .
\tag{14}
$$

若 $\pi$ 在固定合法集合上以温度 $\tau$ 对同一原始 logits 采样，评分温度一，则 $\xi_s=(j_v(a_s)-\mathbb E_\pi j_v)/\tau$。当 $\pi=p$，$g_D$ 是同一前缀动作分数与 $e_D$ 的条件协方差。反馈将这个**条件期望**与更早位置的实际分数相乘。教师标签无需再抽样。

$$
\begin{aligned}
h_F(u,v)&=\langle\widetilde j_u,\widetilde j_v\rangle_p+\langle k_{uv},e_F\rangle_p,\\
h_R(u,v)&=\langle\widetilde j_u,\widetilde j_v\rangle_p
+\mathbb E_p[e_R\widetilde j_u\widetilde j_v]+\langle k_{uv},e_R\rangle_p .
\end{aligned}
\tag{15}
$$

**证明。** $\partial_v p=p\odot\widetilde j_v$，$\partial_v\log p=\widetilde j_v$。分别微分 $-\sum q\log p$ 和 $\sum p\lambda$，后者的 $\mathbb E_p\widetilde j_v=0$，即得式 (14)。再用 $\partial_v c_F=p\odot\widetilde j_v$，$\partial_v c_R=p\odot[(1+e_R)\widetilde j_v-f_R(v)]$，加上 $J$ 的导数得式 (15)。生成分数同理由合法集合上的 log-softmax 求导。RKL 在仿射 logits 下也可负曲率，例如伯努利学生 logit $z$、教师 logit $c$，二阶导为 $\sigma'(z)[1+(1-2\sigma(z))(z-c)]$，取 $z=2,c=-2$ 即负。禁止将一般 LLM 的 $H$ 直接当 Fisher。

**精确差异。** 设 $\chi(r)=r-1-\log r\ge0$，$r=q/p$。则

$$
e_R-e_F=\chi(r)-\mathbb E_p\chi(r),\qquad
u^\top(\Gamma_R-\Gamma_F)v
=\mathbb E_d\!\left[\operatorname{Cov}_{p_h}(j_u,\chi(q/p))\,\ell_v^d(h)\right],
\tag{16}
$$

其中 $\ell_v^d=v^\top\nabla\log d$ 由式 (2) 或式 (3) 给出。第一式由 $\mathbb E_p r=1$ 和 $\log r\le r-1$ 得到，第二式用同一生成律代入。可用式 (5) 直接对梯度差做配对计算。$\chi$ 非负不能确定两次有符号加权的结果。$\|e_R\|_p^2=\operatorname{Var}_p\log(p/q)$，$\|e_F\|_p^2=\sum(q-p)^2/p$。例如 $p$ 赋一行质量 $\epsilon$ 而 $q$ 为 $1/2$，二元时前者为 $O(\epsilon\log^2\epsilon)$，后者为 $\Theta(1/\epsilon)$。反过来 $p=1/2,q\to0$ 时前者发散、后者有界。均由二点方差 $p(1-p)(x_1-x_0)^2$ 得出。残差能量只提供上界。

### 4.2 定理六 树上的严格下三角算子怎样产生非零特征值

先取按 token 归约、有限树、每个可达前缀的生成端由同一评分 logits 在合法子集上取 softmax。令 $\mathscr H$ 为逐前缀 $p_h$ 中心化的词表函数，内积 $\langle w,z\rangle=\mathbb E_d\langle w_h,z_h\rangle_{p_h}$。定义

$$
(A v)_h=\widetilde j_{v,h},\quad
(Bw)_{h_t}=\sum_{s<t}\frac{w_{h_s}(a_s)-\mathbb E_{\pi_s}w_{h_s}}{\tau},\quad
(M_Dw)_h=e_{D,h}(Bw)_h .
$$

$B$ 沿该节点的唯一祖先链求和。令 $\mathcal I=A^* A$，即评分 Fisher。$b$ 沿用式 (2) 的长度梯度。则

$$
\boxed{\quad M_D^T=0,\qquad
\Gamma_D=A^*M_D A-G_D b^\top,\qquad
\mathcal K_D=-H_D^{-1}A^*M_D A\quad(G_D=0).\quad}
\tag{17}
$$

这里上标 $T$ 指视野次数的幂，转置用 $\top$。在 $G_D=0$ 且 $H_D$ 可逆时，$\mathcal K_D$ 的全部非零特征值及代数重数等于树算子 $-M_D A H_D^{-1}A^*$ 的非零谱。若 $H_D=\mathcal I\succ0$，令 $U=A\mathcal I^{-1/2}$，则

$$
\mathcal I^{1/2}\mathcal K_D\mathcal I^{-1/2}=-U^*M_D U,\qquad U^*U=I .
\tag{18}
$$

**证明。** $M_D$ 的每一行只用严格祖先，连乘 $T$ 次需要 $T+1$ 个活跃深度，超过视野上限。对 $u,v$ 把式 (14) 代入式 (2) 即得第二式。对矩形矩阵 $C,D'$，分块矩阵 $\left(\begin{smallmatrix}I&C\\-zD'&I\end{smallmatrix}\right)$ 的两种消元给 $\det(I+zCD')=\det(I+zD'C)$，取 $C=H_D^{-1}A^*$、$D'=M_D A$ 即证非零谱对应。式 (18) 直接相乘。

**可检验的必要条件。** 若 $A H_D^{-1}A^*$ 按深度无从晚到早的块，则 $M_D A H_D^{-1}A^*$ 仍严格下三角，谱全零。因而在以上条件下，非零模态必须有晚位置梯度经逆曲率作用后改变早位置 logits 的分量。给定两深度的矩阵元素可以用一次晚位置 VJP、求解冻结线性方程和一次早位置 JVP 读出。由于 $H_D$ 对称，这个条件可直接检查跨深度块。跨深度块非零并不充分，例如精确匹配时 $M_D=0$。独立可调的逐前缀 logits 若全秩且 $G=0$，甚至逐前缀 $p=q$，与 [exposure.tex](../exposure.tex) 的独立条件单纯形一致。非零点要留住秩一项，逐答归约还要留住式 (3) 的后缀项，不能直接套用幂零结论。

**实际维度的谱判据。** 在任意预先指定的线性参数子空间用其基代入 $J$ 和 $k$，式 (14) 至 (17) 给出压缩后的两个矩阵。对 $H_D$ 可逆，真特征值 $r$ 的充要条件为 $\det(\Gamma_D+rH_D)=0$。给定候选向量须检验 $\Gamma_D v+rH_D v=0$。若 $H_D\succ0$ 且 $\Gamma_D$ 对称，存在 $r>1$ 当且仅当 $\lambda_{\min}(H_D+\Gamma_D)<0$，存在 $r<-1$ 当且仅当 $\lambda_{\min}(H_D-\Gamma_D)<0$。这是对 $H_D^{-1/2}\Gamma_D H_D^{-1/2}$ 作合同及相似变换。一般非对称时同样的对称部分检验只说明某方向商越界。例 $H=I,\Gamma_{12}=-4$ 且其余为零，$u=(1,1)^\top/\sqrt2$ 给 $r_u=2$，真谱却全零。独立的非对称矩阵还可有复根。

### 4.3 深度分辨的谱上界

以下给出一个无需假设不同位置独立的排除条件。在式 (17) 的零点，设 $\mathcal I\succ0$，$H_D\succeq m\mathcal I$，$m>0$。令 $\kappa_t$ 是深度 $t$ 上 $\|e_{D,h}\|_{p_h}$ 的统一上界。若 $\pi=p$ 取 $\beta=1$，合法子集温度一且 $p_h(\mathrm{legal})\ge\delta>0$ 时可取 $\beta=\delta^{-1/2}$。一般要求 $\|\xi_s(v)\|_{L^2}\le\beta(\mathbb E I_s\|\widetilde j_{v,s}\|_{p_s}^2)^{1/2}$。合法子集结论由条件方差不超过关于原均值的条件二阶矩得到。

设 $c_1=0$，递推

$$
c_t=\frac{c_{t-1}+\sqrt{c_{t-1}^2+\kappa_t^2}}2,\qquad
\boxed{\displaystyle \rho(\mathcal K_D)\le \frac{\beta c_T}{m}
\le \frac{\beta}{m}\sqrt{\frac12\sum_{t=2}^T\kappa_t^2}.}
\tag{19}
$$

**证明。** 允许复向量 $v$，内积第一项取共轭。记 $a_t^2=\mathbb E I_t\|\widetilde j_{v,t}\|_{p_t}^2$，$E_t=\sum_{s\le t}a_s^2$。逐位置词表和路径上各用一次 Cauchy 不等式，再用分数正交，得

$$
\mu |v^*\Gamma_D v|\le\beta\sum_{t=2}^T\kappa_t a_t\sqrt{E_{t-1}},\qquad
\mu v^*H_Dv\ge m E_T .
$$

若前 $t-1$ 项至多 $c_{t-1} E_{t-1}$，加上新项后是变量 $(\sqrt{E_{t-1}},a_t)$ 的二次型，矩阵对角 $(c_{t-1},0)$、非对角 $\kappa_t/2$，最大特征值即 $c_t$。取特征向量得到首界。再用 $\sum_t a_t^2 E_{t-1}=(E_T^2-\sum_t a_t^4)/2$ 和 Cauchy 不等式得次界。这是仅按各层能量优化上述标量上界的精确递推，不声称任意 LLM 可取等。

**实测替代。** 只对同一方向 $u=v$ 诊断时，无需 $\kappa_t$ 的全树上界。上式每项 $\beta\kappa_t a_t\sqrt{E_{t-1}}$ 可直接替成 $a_t(\mathbb E I_t |P_t|^2\|e_{D,t}\|_{p_t}^2)^{1/2}$，回到第二次 Cauchy 即得。甚至可直接用 $\mathbb E I_t|P_t f_t|$。这些是总体方向界，其样本版需区间。观测到的最大残差不能代替未访问节点的上确界。没有额外曲率保证就无法靠几个方向排除全空间模态。

### 4.4 同一自洽点，两个 KL 可跨过相反的边界

令 $r_D=-b_D/a_D$，其中 $a_D=u^\top H_Du>0$、$b_D=u^\top\Gamma_Du$，$\Delta$ 表示 R 减 F。由有理式直接相减，

$$
r_R-r_F=-\frac{\Delta b+r_F\Delta a}{a_R}.
\tag{20}
$$

因此 RKL 在该方向的商大于 FKL，当且仅当式 (16) 的投影加上 $r_F$ 倍式 (15) 的曲率差为负。RKL 单独跨正边界当且仅当 $a_F+b_F\ge0$ 且 $\Delta a+\Delta b<-(a_F+b_F)$。单独跨负边界当且仅当 $b_F-a_F\le0$ 且 $\Delta b-\Delta a>a_F-b_F$。真共同模态下这些就是谱判据。若 $H_R,H_F$ 都可逆，还有不要求交换性的恒等式

$$
\mathcal K_R-\mathcal K_F=-H_R^{-1}(\Delta\Gamma+\Delta H\,\mathcal K_F).
$$

左乘 $H_R$ 并用两个定义即证。不能只用 $\|\Gamma_R\|$ 比较。

**共享参数反例族。** 推广 [lr_gap.tex](../lr_gap.tex) 和 [NonStationaryLR.lean](../lean4/Paper1Theory/NonStationaryLR.lean) 的两次决策。固定 $T=1+J$。首位学生 logit $k\theta$，教师 logit 零，首动作 $A_0=\pm1$。其后每位学生 logit $b_i\theta$，教师 logit $2d_i A_0$。所有步的学生生成与评分相同，教师全支撑，两个 KL 均按 token 平均。在 $\theta=0$，

$$
G_R=G_F=0,\quad H_R=H_F=\frac{k^2+\sum b_i^2}{4T},\quad
\boxed{\quad r_R=\frac{k\sum b_i d_i}{k^2+\sum b_i^2},\qquad
r_F=\frac{k\sum b_i\tanh d_i}{k^2+\sum b_i^2}.\quad}
\tag{21}
$$

**证明。** 伯努利 RKL 对学生 logit $z$ 的梯度为 $\sigma'(z)(z-z_q)$，FKL 为 $\sigma(z)-\sigma(z_q)$，可由式 (14) 得到。故第 $i$ 个后续参数梯度为 $-b_i A_0 d_i/2$ 与 $-b_i A_0\tanh(d_i)/2$，符号对称使均值为零。$\sigma''(0)=0$，两曲率均为 $b_i^2/4$。唯一起作用的上游分数为 $kA_0/2$，乘积求和并除以 $T$ 得 $\Gamma$，代入即证。这些是真实一维特征值，且两种损失的冻结风险在原点都严格局部极小。

| 取值                                             | $r_R$    | $r_F$                               | 结论                       |
| ------------------------------------------------ | -------- | ----------------------------------- | -------------------------- |
| $k=b_1=1,J=1,d_1=3$                              | $1.5$    | $\tanh(3)/2<0.5$                    | 仅 RKL 正向越界            |
| $k=4,J=17,b_i=1$，前 16 个 $d_i=1.5$，最后 $-24$ | $0$      | $4(16\tanh(1.5)-\tanh(24))/33>1.63$ | 仅 FKL 正向越界            |
| 上行最后一个改成 $-36$                           | $-48/33$ | 约 $1.63423$                        | RKL 负向、FKL 正向同时越界 |

将所有 $d_i$ 取负，两列同时反号。严格下界可用 $\tanh(1.5)=(e^3-1)/(e^3+1)>19/21$ 和 $\tanh(24)<1$ 验证，$e^3>20$ 由指数级数前九项可得。这里第二、三行的关键是不同深度的抵消。若 $k>0,b_i d_i\ge0$ 对所有 $i$ 成立，因 $|\tanh d|\le|d|$，必有 $r_R\ge r_F\ge0$。若全部反向，则 $r_R\le r_F\le0$。混合符号时精确顺序取决于 $\sum b_i(d_i-\tanh d_i)$。

**动力学解释。** 按[原文 §2.2](../NATIVE_OPERATOR_THEORY_ZH.md#regimes) 的共同实模态条件，固定预条件梯度步在该模态的冻结乘子为 $a=1-\eta h$，复用 $S$ 步的乘子为 $a^S+(1-a^S)r$，由几何级数求和得到。$|a|<1,r>1$ 时它大于一。$r<-1$ 时还须 $a^S<(-1-r)/(1-r)$ 才小于负一。式 (21) 的负根不能单独证明实际 AdamW 发生振荡或存在稳定二周期。

### 4.5 局部匹配有多局部

固定生成树、检查点与词表支撑，让 $\epsilon=\sup_{h,a}|\log(q_h(a)/p_h(a))|$。假设有界 $J,k$、有界二阶前缀分数矩 $\mathbb E_d\|\nabla\log d\|^2$ 和统一的 $\mathcal I\succeq m I$，$m>0$。则当 $\epsilon\to0$，

$$
\Gamma_D=O(\epsilon),\quad
\Delta\Gamma=O(\epsilon^2),\quad H_D=\mathcal I+O(\epsilon),\quad
\mathcal K_R-\mathcal K_F=O(\epsilon^2).
\tag{22}
$$

**证明。** $|e_R|\le2\epsilon$、$|e_F|\le e^\epsilon-1$。对 $s=\log(q/p)$，$0\le e^s-1-s\le e^\epsilon\epsilon^2/2$，故中心化差也至多此界。式 (14) 至 (16) 加 Cauchy 给前两式和曲率阶。充分小的 $\epsilon$ 使两个逆范数都不超过 $2/m$，代入式 (20) 后的算子恒等式即证。特别地精确匹配时两者都为零，与 [TeacherBasin.lean](../lean4/Paper1Theory/TeacherBasin.lean) 的 `matched_jacobian` 一致。小平均 KL 不推出一致对数比小。

**不能对长度一致外推。** 式 (21) 取 $k=1,b_i=J^{-1/2},d_i=c/\sqrt J$，得到 $r_R=c/2$、$r_F=\sqrt J\tanh(c/\sqrt J)/2\to c/2$，而每个后续位置的对数比绝对值至多 $2|c|/\sqrt J$，因为 $\log\cosh d\le |d|$。$c>2$ 时，两者最终都越界。这里 $H=1/(2T)$，恰好违反统一曲率下界。若整体放大学生斜率 $\sqrt J$ 保持曲率，两个 $r$ 不变，却违反一致 Jacobian 界。因而长回答上应同时测深度、分数能量与曲率。

<a id="qwen"></a>

## 5 在 Qwen3-1.7B 上计算

### 5.1 生成与评分设置

沿用[原文 §5.3](../NATIVE_OPERATOR_THEORY_ZH.md#audit) 的一个具体选择，学生 Qwen3-1.7B，教师 Qwen3-4B-Instruct-2507，生成上限 16,384，温度一，top-p 一，关闭 top-k，双停止 ID 151643、151645，保留实际的重复检测。原生 RoPE，按各自配置校验提示加回答的总长度。先运行无过滤版本。合法采样 ID 由实际 tokenizer 及处理器给出，不能猜测为固定连续区间。`现有探针` (`ff7b2ecd0:examples/mirroropd/research/studies/offline_fkl/basin_phase_portrait_probe.py`) 的 `ProductionSamplingLogitsProcessor` 与 `evaluate_bank_with_grad_projections` 区分了生成屏蔽与输出头评分。[分布定义](../../../../../../../verl/trainer/distillation/distribution.py) 区分原生输出行和显式条件化。以下评分取完整且同序的 151,936 行。若改成共同子集，需分别选择两端行并各自重新归一化，且先核实 token 语义。

每条保留无填充的 prompt 和 response ID、原 mask、生成权重及 tokenizer 版本、行为 log-prob、终止原因、题号、采样种子和处理器设置。重复停止后的强制占位 EOS 不算决策。下面代码限定无 padding、所有实际动作均计入损失、无额外动作相关筛选。非连续掩码需分开记录动作时钟和评分时钟，分数保留全部真实动作。若评分权在当次动作前已知，式 (2) 中 $I_t$ 换作评分权，$L$ 换作其总和，式 (4) 用加权运行均值的差。其他掩码回到式 (1)。

使用同一份学生权重和同一生成规则重算 $\log\pi(a_t\mid h_t)$，逐题保存与行为读数的差、最大绝对差、平均差和长度分层。实际采样器若有动态偏置、温度、截断或强制 token，应逐行重放，固定支撑内对变换后的 logits 求导。采样权重或数值路径不一致时，观测动作的 log-prob 接近只能作为必要的数值核对。严格无偏要求轨迹确实来自被求导的分布。BF16 舍入、不同注意力内核和离散权重版本没有自动满足该条件。报告实际精度与误差，明显失配时不把它称为 on-policy 无偏读数。

### 5.2 分块前向与方向导数

全篇 Python 代码在同一作用域执行，先加载所有函数再调用。使用 `S.model`、`Tchr.model` 相对参数名，不含外层 `model.` 前缀。两个模型均为无偏置、头与输入嵌入共享权重、无滑窗、未缩放 RoPE、SiLU 的稠密 Qwen3。使用单序列，禁用 dropout、缓存和混合精度自动转换。参考实现用 FP32，短序列校验可用 FP64。$w$ 为 `dict(S.model.named_parameters())`，方向字典与其键、形状、设备、精度完全相同，缺省分量填零，方向须 detach。绑定参数只出现一次。以同谱系检查点弦为例，逐参数求 FP32 差，平方和以 FP64 归约，除以总范数，范数为零则放弃该方向。

分片注意力使用所有历史键值，每次只算一段 query。这样无需假定 FlashAttention 支持前向 AD 或二阶导数。每个中间量用单元素元组表示原值，或用二元组表示原值和切向量。`remat=True` 在反传时重算层和注意力块。对给定层，`jvp` 同时对其输入与权重求切向量。由链式法则逐层归纳，最后得到 $h,\dot h$，包含输入嵌入的方向导数。

```python
import torch
import torch.nn.functional as F
from torch.func import jvp
from torch.utils.checkpoint import checkpoint

EMB = "embed_tokens.weight"

def jet(fn, *args):
    primal = tuple(x[0] for x in args)
    if len(args[0]) == 1:
        return (fn(*primal),)
    return jvp(fn, primal, tuple(x[1] for x in args))

def body(w, cfg, ids, dw=None, rows=128, remat=False):
    # ids = prompt + response[:-1], shape [N]
    n = ids.numel()
    h, kv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    eps, dev, dtype = cfg.rms_norm_eps, ids.device, w[EMB].dtype
    pos = torch.arange(n, device=dev)
    rope_theta = getattr(cfg, "rope_theta", None)
    if rope_theta is None:
        rope_params = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
        rope_theta = rope_params.get("rope_theta", 1000000.0)
    inv = float(rope_theta) ** (-torch.arange(0, d, 2, device=dev, dtype=dtype) / d)
    angle = (pos[:, None] * inv).repeat(1, 2)
    cos, sin = angle.cos(), angle.sin()
    maps = (w,) if dw is None else (w, dw)

    def run(fn, *a):
        if remat:
            return checkpoint(fn, *a, use_reentrant=False, preserve_rng_state=False)
        return fn(*a)

    def norm(x, scale):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * scale

    def rotate(x):
        a, b = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-b, a), -1) * sin

    def before(x, p):
        y = norm(x, p["input_layernorm.weight"])
        def proj(name, count):
            z = F.linear(y, p["self_attn." + name + "_proj.weight"])
            return z.view(n, count, d).transpose(0, 1)
        q = rotate(norm(proj("q", h), p["self_attn.q_norm.weight"]))
        k = rotate(norm(proj("k", kv), p["self_attn.k_norm.weight"]))
        v = proj("v", kv)
        return q, k.repeat_interleave(h // kv, 0), v.repeat_interleave(h // kv, 0)

    def tile(q, k, val, lo, hi):
        def attend(a, b, c):
            score = (a @ b.transpose(-1, -2)) * (d ** -0.5)
            future = pos[:hi][None, :] > pos[lo:hi, None]
            return score.masked_fill(future, -torch.inf).softmax(-1) @ c
        return jet(attend, q, k, val)

    def after(x, ctx, p):
        out = ctx.transpose(0, 1).reshape(n, h * d)
        y = x + F.linear(out, p["self_attn.o_proj.weight"])
        z = norm(y, p["post_attention_layernorm.weight"])
        gate = F.silu(F.linear(z, p["mlp.gate_proj.weight"]))
        up = F.linear(z, p["mlp.up_proj.weight"])
        return y + F.linear(gate * up, p["mlp.down_proj.weight"])

    def layer(x, p):
        q, k, val = zip(*jet(before, x, p))
        pieces = []
        for lo in range(0, n, rows):
            hi = min(lo + rows, n)
            pieces.append(run(tile, tuple(t[:, lo:hi] for t in q),
                              tuple(t[:, :hi] for t in k),
                              tuple(t[:, :hi] for t in val), lo, hi))
        ctx = tuple(torch.cat(group, dim=1) for group in zip(*pieces))
        return jet(after, x, ctx, p)

    state = tuple(F.embedding(ids, m[EMB]) for m in maps)
    for i in range(cfg.num_hidden_layers):
        key = f"layers.{i}."
        p = tuple({k[len(key):]: a for k, a in m.items() if k.startswith(key)}
                  for m in maps)
        state = run(layer, state, p)
    return jet(norm, state, tuple(m["norm.weight"] for m in maps))
```

输出位置 $P-1,\ldots,P+L-2$ 预测第一个到最后一个动作，$P$ 为提示长度。若工程实现直接用 Hugging Face，教师取 `teacher.model(..., use_cache=False).last_hidden_state` 的同一切片。无需把全库教师 logits 常驻显存。下例中的教师缓存 `ht` 仅存该切片，`wt` 为教师输出头。头部公式 $\dot z=\dot h W^\top+h\dot W^\top$ 的第二项和输入嵌入路径必须同时保留。

```python
def logits(state, w, dw=None):
    out = F.linear(state[0], w[EMB])
    if dw is None:
        return (out,)
    return out, F.linear(state[1], w[EMB]) + F.linear(state[0], dw[EMB])

def residuals(z, zq):
    lp, lq = z.log_softmax(-1), zq.log_softmax(-1)
    p, q = lp.exp(), lq.exp()
    r = lp - lq
    cR = p * (r - (p * r).sum(-1, keepdim=True))
    return {"R": cR, "F": p - q}

@torch.no_grad()
def scan(w, cfg, dw, ids, act, ht, wt, legal, chunk=128):
    # act [L], legal [V] bool, ht [L, d_teacher] on CPU or scoring device
    n = len(act)
    state = body(w, cfg, ids, dw)
    state = tuple(x[-n:] for x in state)
    values = []
    for lo in range(0, n, chunk):
        s = slice(lo, min(n, lo + chunk))
        z, dz = logits(tuple(x[s] for x in state), w, dw)
        lp = z.masked_fill(~legal, -torch.inf).log_softmax(-1)
        index = act[s, None]
        logb = lp.gather(1, index).squeeze(1)
        xi = dz.gather(1, index).squeeze(1) - (lp.exp() * dz).sum(-1)
        c = residuals(z, F.linear(ht[s].to(wt), wt).to(z.dtype))
        fR, fF = [(c[key] * dz).sum(-1) for key in ("R", "F")]
        values.append(torch.stack((xi, fR, fF, logb), -1).double())
    return torch.cat(values).unbind(-1)

def band(xi, lo=1, hi=None):
    # lag in [lo, hi], causal source and target clocks are zero based
    hi = len(xi) if hi is None else hi
    t = torch.arange(len(xi), device=xi.device)
    cs = F.pad(xi.cumsum(0), (1, 0))
    return cs[(t - lo + 1).clamp_min(0)] - cs[(t - hi).clamp_min(0)]

def seq_weights(R):
    t = torch.arange(1, len(R)+1, device=R.device, dtype=R.dtype)
    x = R[1:] / (t[1:] * (t[1:] - 1))
    return R / t - F.pad(x.flip(0).cumsum(0).flip(0), (0, 1))

def moments(f, R, hz=None):
    L = f.new_tensor(float(len(f)))
    B = f.new_zeros(()) if hz is None else hz.sum()
    return torch.stack((L, f.sum(), f @ R, R.sum(), B,
                        f @ seq_weights(R), B / L))

def summarize(rows):
    # Stack one mean per independent prompt. Columns are L,A,C,D,B,seq_b,seq_a.
    L, A, C, D, B, sb, sa = rows.double().T
    n = len(L)
    assert n >= 2
    other = lambda x: (x.sum() - x) / (n - 1)
    N = (C * other(L) - A * other(D)).mean()
    M = (B * other(L)).mean()
    Z = (L * other(L)).mean()
    return torch.stack((N, M, Z, N/Z, M/Z, sb.mean(), sa.mean()))
```

取 $v$ 调 `scan` 一次即得 $\xi(v),f_R(v),f_F(v)$。另一个方向 $u$ 只需再跑一次，取其 $f_D(u)$ 与前者的 $\xi(v)$ 交叉。每条先做 `R=band(xi,lo,hi)`，再调 `moments(f,R,hz)`，其中 `hz` 是逐位置 $u^\top H_t z$，未测时忽略所有曲率列。题内多条先对返回的七维向量取均值。按题堆叠后调 `summarize`。所有滞后带和深度格复用同一组前向读数。上面为易核验写成全词表按位置分块，若更换成词表分片，需要先跨片求全局最大值与指数和，再求 $\mathbb E_p\lambda$ 和生成期望，最后求各片贡献之和。

### 5.3 向量输出与真实 Hessian

以下函数把一条带权回答加到 `w` 各 leaf 的 `.grad`，开始全库前清零，结束后分片求和。普通模式求 $\sum_t w_t g_t$，传入方向 `dzdir` 时求 $\sum_t w_t H_t z$。在后一模式，反传的是 $\sum_t w_t c_D^\top \dot z_t$，必须保留 $c_D$ 和 $\dot z_t$ 对原参数的依赖，固定切向参数。对 $y$ 求导恢复式 (15) 的两项，包括网络二阶项。用独立叶子截断头部计算图，先累积对隐藏态和输出头的余向量，再一次穿过主干。逐块执行避免所有块的 softmax 反传状态同时驻留。

```python
def add_vector(w, cfg, ids, ht, wt, weights, mode, dzdir=None,
               chunk=128, rows=128, remat=True):
    n = len(weights)
    state = body(w, cfg, ids, dzdir, rows=rows, remat=remat)
    state = tuple(x[-n:] for x in state)
    # A zero input tangent may be constant. Only propagate active outputs.
    adj = tuple(torch.zeros_like(x) for x in state)
    E = w[EMB]
    if E.grad is None:
        E.grad = torch.zeros_like(E)
    for lo in range(0, n, chunk):
        s = slice(lo, min(n, lo + chunk))
        leaf = tuple(x[s].detach().requires_grad_() for x in state)
        out = logits(leaf, w, dzdir)
        target = F.linear(ht[s].detach().to(wt), wt.detach()).to(out[0].dtype)
        c = residuals(out[0], target)[mode]
        readout = (c.detach() * out[0] if dzdir is None else c * out[1])
        loss = (weights[s].detach().to(readout) * readout.sum(-1)).sum()
        deriv = torch.autograd.grad(loss, (*leaf, E))
        with torch.no_grad():
            for dst, src in zip(adj, deriv[:-1]):
                dst[s].copy_(src)
            E.grad.add_(deriv[-1])
        del loss, readout, leaf, out, target, c, deriv
    active = [(x, y) for x, y in zip(state, adj) if x.requires_grad]
    torch.autograd.backward([x for x, _ in active], [y for _, y in active])

def bank_weights(R, i, lengths, Ds, repeats, seq, hessian):
    # lengths and Ds contain per-prompt means, repeats is the count at prompt i
    n = len(lengths)
    if seq:
        a = torch.ones_like(R) / len(R) if hessian else seq_weights(R)
    else:
        Li = (lengths.sum() - lengths[i]) / (n - 1)
        Di = (Ds.sum() - Ds[i]) / (n - 1)
        a = Li * torch.ones_like(R) if hessian else Li * R - Di
    return a / (n * repeats)
```

一次完整调用按以下循环组织。字典 `bank[i]` 是一题的若干记录，`rec` 提供上述无填充张量。教师先单独逐条前向，将隐藏态切片卸到主存。`rec.ids` 已去掉末动作，`rec.act` 保留末动作。学生输入和两个输出头放在计算设备，教师隐藏态可留在主存，逐块传入。方向只读。下例的 `mode` 取 `"R"` 或 `"F"`。多卡时先按题分配，每卡仅回传本地样本，`lengths, Ds` 在第二轮之前做全局收集，参数梯度最后用 SUM，不能再次按卡数平均。

```python
def vector_bank(bank, w, cfg, v, wt, legal, mode="R", seq=False,
                z=None, lo=1, hi=None):
    lengths, Ds, saved = [], [], []
    for group in bank:
        group_R = []
        for rec in group:
            xi, _, _, _ = scan(w, cfg, v, rec.ids, rec.act, rec.ht, wt, legal)
            group_R.append(band(xi, lo, hi))
        lengths.append(sum(map(len, group_R)) / len(group_R))
        Ds.append(torch.stack([r.sum() for r in group_R]).mean())
        saved.append(group_R)
    Ds = torch.stack(Ds)
    lengths = Ds.new_tensor(lengths)
    for p in w.values():
        p.grad = None
    for i, group in enumerate(bank):
        for rec, R in zip(group, saved[i]):
            weight = bank_weights(R, i, lengths, Ds, len(group), seq, z is not None)
            add_vector(w, cfg, rec.ids, rec.ht, wt, weight, mode, dzdir=z)
    return {name: p.grad for name, p in w.items()}
```

$z$ 为空时返回 $\widehat N$ 向量或逐答 $\widehat\Gamma v$。非空时返回 $\widehat M_z$ 或逐答 $\widehat H z$。实际迭代将第一轮结果缓存，HVP 不需要重新算分数。返回值引用梯度缓冲区，保存两个结果时须独立保管。若只要每题曲率投影，每次清空后算一条 `add_vector`，权重全一，分片点乘 $u$ 存 $B_z$ 即可。无需每位置 HVP。

**怎样求解。** 在发现集固定所有权重，令 $A_0z=\widehat M_z$，$b_0=\widehat N_1$。若已知正定，取 $z=0,r=-b_0,p=r$。每次算 $w=A_0p$，若 $p^\top w\le0$ 则中止正定假设。否则取 $\alpha=r^\top r/(p^\top w)$，$z\gets z+\alpha p$，$r'\gets r-\alpha w$，$p\gets r'+(\|r'\|^2/\|r\|^2)p$，$r\gets r'$，零残差或达到预设上限即停。对称不定用 MINRES，奇异时报告残差和所用限制。实际可将向量分片或卸到主存。若阻尼为 $\lambda$，按 token 的乘积需加 $\lambda\widehat Z z$。这改变总体算子。即使未收敛，任何候选均可在独立库检验。若 $\sigma_{\min}(H)\ge m>0$，则

$$
\|z-\mathcal K v\|\le\|H z+\Gamma v\|/m
$$

来自 $H(z-\mathcal K v)=H z+\Gamma v$。若只知几个方向的正曲率，不能使用此全参数保证。

### 5.4 低成本首测 最后一个 RMSNorm 的精确限制

1.7B 模型的末层 RMSNorm 有 2,048 个可训练缩放量 $\gamma$。只改变这些量且输入、输出嵌入固定，取归一化后、乘 $\gamma$ 前的特征 $r_t$。在每个固定前缀上 $z_t=W(\gamma\odot r_t)$，所以 $j_{u,t}=W(u\odot r_t)$，$k_{uv,t}=0$。不需要对注意力求导。获取 $r_t$ 可在 `S.model.norm` 注册 forward pre-hook 读取输入并按该层 epsilon 归一化，不能假设 $\gamma$ 的每个分量非零。所有层照常参与生成。以下测的是生成与评分均限制在该子空间的精确矩阵，读取更多方向无需重新运行主干。

设方向按行放入 `U`，例如取末层缩放的检查点弦和独立随机正交方向共四个，在发现集外固定。下例返回 $\xi$、两种 $f$、两种逐位置曲率矩阵，前两者形状 $[L,m]$，后者 $[L,m,m]$。在任意 $i,j$ 上将 $f_i,\xi_j,h_{ij}$ 输入 §5.2 的矩统计量。这样同时得到小矩阵的所有元素和非对称部分。

```python
@torch.no_grad()
def norm_probe(r, gamma, W, ht, wt, U, act, legal, chunk=64):
    blocks = []
    for lo in range(0, len(act), chunk):
        s = slice(lo, min(len(act), lo + chunk))
        x = r[s]
        z = F.linear(x * gamma, W)
        J = F.linear(x[:, None, :] * U[None, :, :], W)
        pi = z.masked_fill(~legal, -torch.inf).softmax(-1)
        idx = act[s, None, None].expand(-1, len(U), 1)
        xi = J.gather(-1, idx).squeeze(-1) - (J * pi[:, None]).sum(-1)
        p = z.softmax(-1)
        c = residuals(z, F.linear(ht[s].to(wt), wt).to(z.dtype))
        fR, fF = [(J * c[k][:, None]).sum(-1) for k in ("R", "F")]
        J = J - (J * p[:, None]).sum(-1, keepdim=True)
        Hf = (J * p[:, None]) @ J.transpose(1, 2)
        Hr = Hf + (J * c["R"][:, None]) @ J.transpose(1, 2)
        blocks.append(tuple(a.double() for a in (xi, fR, fF, Hr, Hf)))
    return tuple(torch.cat(parts) for parts in zip(*blocks))
```

令 $U_0$ 为把方向作列的矩阵。限制后的响应为 $-(U_0^\top H U_0)^{-1}U_0^\top\Gamma U_0$。它一般不等于 $U_0^\top\mathcal K U_0$，即使列正交。例取 $H=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$、$\Gamma=I$、$U_0=(1,0)^\top$，两者为 $-1/2,-2/3$。末层结果可定位有符号的反馈通路，仍需用 §5.3 的全参数残差验证某个候选模态。

### 5.5 前向次数、显存与并行

以下计一次回答。令 $N=P+L-1$，$C$ 为输出头位置块长，$b$ 为注意力 query 块长，$V$ 为输出行数，$m$ 为方向数。按常用增量解码，原始库的生成另计一次提示预填充和 $L-1$ 次带 KV cache 的生成步，若已有匹配库则为零。教师隐藏态切片每答只需一次无梯度主干前向，可跨所有方向、两种 KL 和求解迭代复用。每次使用教师隐藏态时仍要投影输出头。

| 工作                                       | 学生主干原值前向 | 同步切向前向 | 主干反传                     | 输出头及其他                                                      |
| ------------------------------------------ | ---------------- | ------------ | ---------------------------- | ----------------------------------------------------------------- |
| `norm_probe` 的全部 $m^2$ 元素             | 1                | 0            | 0                            | $1+m$ 次学生头等价投影，1 次教师头，另 $O(LVm^2)$ 内积            |
| `scan` 的同方向标量，两个 KL               | 1                | 1            | 0                            | 学生原值 1 次，切向 2 次矩阵乘，教师 1 次                         |
| 两个不同方向，照代码分别 `scan`            | 2                | 2            | 0                            | 上行两倍，可同时读反向交叉项                                      |
| 已有 $R$ 后每个 `add_vector`，单损失单权重 | 1                | 0            | 1 次原值 VJP                 | 学生头 1 次、教师头 1 次、$\lceil L/C\rceil$ 次局部反传           |
| 每个真 HVP                                 | 1                | 1            | 1 次对原值和切向联合图的反传 | 学生头 3 次矩阵乘、教师头 1 次、$\lceil L/C\rceil$ 次联合局部反传 |

表中前向按逻辑调用计。无缓存直接算一项 $\Gamma v$ 合计学生原值 2、切向 1、原值反传 1。两个 KL 的向量各反传一次，复用首轮分数时合计原值 3、切向 1、反传 2。复用统计量的 $j$ 步共轭梯度再加 $j$ 个真 HVP。上一节的 `vector_bank` 是独立调用版本，重复调用未缓存时须逐次加上 `scan`。联合反传含二阶链式法则，成本高于普通反传。无须差分重生成或对 token ID 求导。

**重算口径。** 对 `remat=False` 表中即为完整前向数。长序列使用双层 checkpoint。若要固定重算次数，在外层调用期间用 `with torch.utils.checkpoint.set_checkpoint_early_stop(False):` 包住 `add_vector`，单次反向、每块只求一次梯度时，每个 decoder 层中注意力以外的前向共 2 次，每个 query 块的注意力前向共 3 次（原始、重放外层、局部重放），反传均 1 次，嵌入、末归一化和输出头不作 checkpoint。HVP 对原值与切向同样计数。默认提前停止重算会跳过部分末端操作，不应照此推断运行时间。可在 `before`、`after` 和 `attend` 入口累计计数复核。一次普通线性层切向用 $\dot x W^\top+x\dot W^\top$ 两次乘法。注意力的原值分数乘和加权值乘各一次，切向各两次乘法再加 softmax 微分。按单次乘加两 FLOP，学生一次主干原值矩阵乘主项为

$$
2N P_{\rm linear}+
4 n_{\rm layer} n_{\rm head} d_{\rm head}
\sum_{j=1}^{\lceil N/b\rceil}(h_j-h_{j-1})h_j,\qquad h_j=\min(jb,N),\ h_0=0.
$$

$P_{\rm linear}$ 只数各层 Q、K、V、O 和门控 MLP 权重。每个 query 块使用 $h_j$ 个键，故得到上式。学生每次输出头等价投影再加 $2LdV$。长序列仍有二次注意力计算，分块只消除二次常驻显存。

**静态容量。** 本地 Qwen3-1.7B 配置为 28 层、$d=2048$、MLP 宽 6144、16 个查询头、8 个 KV 头、头宽 128。教师相应为 36、2560、9728、32、8、128。共享嵌入、无偏置下参数数目为 $Vd+n_{\rm layer}[2d\,d_{\rm head}(n_{\rm head}+n_{\rm kv})+3d\,d_{\rm ff}+2d+2d_{\rm head}]+d$，包括 Q、K 归一化。学生 1,720,574,976 个独立参数，教师 4,022,468,096 个。以下按 $2^{30}$ 字节为 1 GiB，均为张量尺寸，未计分配器和临时工作区。

| 张量                                 | 体积                                                     |
| ------------------------------------ | -------------------------------------------------------- |
| 学生一份 FP32 参数、方向或梯度       | 各 6.410 GiB，BF16 各 3.205 GiB                          |
| 教师 BF16 权重                       | 7.492 GiB，预存隐藏态后仅需保留输出头，FP32 头 1.449 GiB |
| $L=16,384$ 的一张全量 FP32 logits    | 9.273 GiB，每 128 位置块 74.19 MiB                       |
| 学生一份 $N=16,384$ 的 FP32 隐藏态   | 128 MiB，28 个层输入共 3.5 GiB，联合切向再加 3.5 GiB     |
| 学生末块注意力分数，$b=128,N=16,384$ | 每张 FP32 为 128 MiB，多张按实际存活数累加               |
| 一份学生头梯度，教师 BF16 回答隐藏态 | 分别 1.159 GiB、80 MiB                                   |

学生 FP32 参数、一个方向、一个梯度和 28 层双份输入合计约 26.23 GiB，再留教师头、局部 MLP、QKV、投影梯度、激活、通信与工作区。总内存阶为 $O(P_{\rm model}(1+n_{\rm vec})+n_{\rm layer}Nd+Nd_{\rm ff}+n_{\rm head}bN+CV)$，联合切向增加常数，限制子空间同时计算时头部改为 $O(CVm)$。16K 回答还要加上提示长度，表中 $N$ 仅作比例基准。单卡 H800 80 GB 可从每次一条、$b=C=64$、教师先缓存、方向和求解向量逐个调入开始。记录 `torch.cuda.max_memory_allocated()` 与 `max_memory_reserved()`，超出时减小两种块长，层输入和迭代向量可卸到主存。多卡优先按题独立分配并汇总充分统计量。若按参数分片，方向与权重分片一致，按层聚合，所有同一向量的点积只归约一次。这些为容量规划，未经 H800 峰值或耗时实测。

<a id="audit"></a>

## 6 统计区间与实算核验

### 6.1 从每题矩到联合置信区间

预先固定方向、检查点、归约、控制函数与主要对比。随机提示目标以题为独立单位，保留同题全部回答、长度、方向和两种 KL。固定题库的条件目标则逐题独立重复生成并按 §2.3 拆组。题库有限、方向由未来检查点选择或跨训练种子外推时，要明确区间条件于哪些选择。

**双样本核的精确方差。** 令 $X_i$ 为每题的矩向量，$h(X_i,X_j)$ 是式 (7) 的有序核和交换两题后的平均，可同时包含 $N,M,Z$。记目标 $\theta_h=\mathbb E h$，$h_1(x)=\mathbb E[h(x,X')]-\theta_h$，$h_2(x,y)=h(x,y)-\theta_h-h_1(x)-h_1(y)$。则

$$
\operatorname{Cov}(\widehat\theta_h)
=\frac4n\operatorname{Cov}(h_1(X))+
\frac{2}{n(n-1)}\operatorname{Cov}(h_2(X,X')).
\tag{23}
$$

将核代回平均得一阶项 $2\sum_i h_1(X_i)/n$ 和所有无序对的 $h_2$ 平均。$\mathbb E[h_2(X,X')\mid X]=0$ 保证不同对即使共一题也正交，且和一阶项正交，数对数目即得式 (23)。所以 $n(n-1)$ 个相乘项不提供同样多的独立样本。估计一阶项可取 $\widehat h_{1i}=(n-1)^{-1}\sum_{j\ne i}h(X_i,X_j)-\widehat\theta_h$，单项只需总和减本题的矩。二阶矩有限时，其与 $h_1(X_i)$ 的均方差为 $O(1/n)$，由条件独立均值方差和式 (23) 得到。因而样本协方差一致。

**按题计算。** 对任意预先指定的标量线性对比 $c$，取标准误 $2\,{\rm sd}(c^\top\widehat h_{1i})/\sqrt n$。若总体一阶方差非零，由独立中心极限定理及式 (23) 的二阶余项得到渐近 95% 区间，点估计加减 $1.96$ 倍标准误。逐答用每题均值的样本标准差除以 $\sqrt n$。比值 $N/Z$ 用导数 $(1/Z,-N/Z^2)$ 作用于联合协方差，来自一阶 Taylor 展开，$Z=\mu^2\ge1$。多格同时推断可用 $K$ 个预设对比的双侧分位数 $\Phi^{-1}(1-0.05/(2K))$，由并集界控制固定 $K$ 的渐近家族错误率。两种损失相减在同一题上做，不能把两个标准误直接相加当作配对标准误。

方向商 $r=-N/M$ 用集合

$$
\{r:\ |\widehat N+r\widehat M|\le c_{.95}\,
\widehat{\rm se}(\widehat N+r\widehat M)\}
$$

反演零假设。真 $r$ 满足零均值对比，所以在该对比非退化时有相应渐近覆盖。集合可无界或断开，分母不能定号时同时报两个原量。越过 $\pm1$ 优先检验式 (7) 的线性对比与曲率符号。若需要重采样，整题带回全部条件、重算矩和比值。主表可报告按题配对的 2,000 次或更多重采样分位数作稳定性检查。普通 bootstrap 和一阶正态区间对退化核没有通用保证。

**有限样本保底。** 若有可信的确定界 $l\le c^\top h\le u$，则半径 $(u-l)\sqrt{\log(2/\alpha)/(2\lfloor n/2\rfloor)}$ 给至少 $1-\alpha$ 覆盖。证明是用 §3.2 的随机不交对表示，指数凸性将矩母函数控制在不交独立对均值的矩母函数内，再用 Hoeffding 引理和 Chernoff 优化。样本极值不能充当确定界。无可信界且退化时，可预先固定不交配对并对独立核值作均值推断，另行扩样，不能从零样本方差推出精确零。

**全参数残差。** 在独立发现集求 $z$，复核集只计算 $R=\mu^2(H z+\Gamma v)$ 的向量估计。若可分为两组独立提示，各组至少两题，$\mathbb E\langle\widehat R_1,\widehat R_2\rangle=\|R\|^2$，由独立性逐坐标相乘得到。单组平方会多出协方差迹。重复构造互不重叠的组对得到独立能量读数，按组对计标准误。保留负交叉值。把能量的有效单侧上限开方，再除以同一覆盖事件上的 $\mu^2$ 下限和可信曲率下界，才得到解误差上限。单个投影或小残差不能定位非正规矩阵的真特征值。

**实现线性对比区间。** 输入与 `summarize` 相同，$B$ 列必须填入真实曲率和。函数返回式 (7) 的三元组估计和各题的估计影响值。对称核中 $C_i L_j+C_j L_i$ 等项各带 $1/2$，乘上影响值系数二正好抵消。用 $c=(1,1,0)$ 检查正边界，$c=(1,-1,0)$ 检查负边界。配对比较两个损失时，先对同题的影响值相减再算标准误。

```python
def token_influence(rows):
    L, A, C, D, B, _, _ = rows.double().T
    n = len(L)
    assert n > 2
    def sym(x, y):
        return (x * (y.sum() - y) + y * (x.sum() - x)) / (n - 1)
    twice = torch.stack((sym(C, L) - sym(A, D), sym(B, L), sym(L, L)), 1)
    target = twice.mean(0) / 2
    return target, twice - 2 * target

def contrast_interval(target, influence, coeff, critical=1.959963984540054):
    c = target.new_tensor(coeff)
    mean = target @ c
    se = (influence @ c).std(correction=1) / len(influence)**0.5
    if not torch.isfinite(se) or se <= 0:
        raise ValueError("Check kernel degeneracy before using a normal interval")
    return mean, se, mean - critical * se, mean + critical * se
```

### 6.2 16K 的复核次序

1. 在发现题上确定 $u,v$、方向尺度、基线和主对比，可先用末层四方向。所有声明同时注明测的是限制矩阵、全参数投影还是全向量。分开报告两种 $G$ 的投影，保留未中心化读数。
2. 对同一库保留全和、滞后 $1$ 至 $16$、$17$ 至 $128$、$129$ 至 $1024$、$1025$ 至上限，以及按源和目标深度分格的逐题量。核对总和、式 (6) 的两种权重、式 (8) 的常量抵消、$u^\top\widehat{\Gamma v}$ 与 JVP 双线性式以及 $u^\top H v=v^\top H u$。这些是实现检验，不能替代抽样精度。
3. 对全量和远项分别拟合式 (10)、(12) 或不加控制。在独立题上报每题影响值的标准差、头部长回答的贡献、删一题影响和最深位置的存活题数。若预算允许，用新题核验，不按观察到的符号提前停止。独立预实验得到每题一阶影响标准差 $s$ 时，目标半宽 $w$ 的规划式为 $n\approx(c_{.95}s/w)^2$，直接反解标准误，非覆盖承诺。
4. 若只报近窗，须给远项区间或外部尾界。保留全量时，远项波动大就如实给宽区间。按实际时间比较式 (13) 时说明是否复用中心 rollout、是否共用两端随机数，以及梯度方向是否在复核前已定。单库诊断可预先在一份生成库内划分发现题和复核题，差分仅作可选对照。

### 6.3 已核验的代数和数值范围

**停止树穷举。** CPU、PyTorch 2.6.0、FP64，最多四步，动作 $0,1,2$，采到零停止。用零基时间 $t$，前一动作 $a$ 初值为一，令 $b_t=(1.2,0.7t,-0.2a)$，生成 logits 为 $(0.27+x)b_t$，评分 logits 为 $(-0.44+y)b_t$，教师 logits 为 $\sin b_t$。在 $x=y=0$ 对全部 31 条终止路径直接微分加权期望，与报告代码的式 (5) 比较。此处通过两个固定偏置刻意分开两种分布。对同一棵树逐路径求和，§3.3 停止控制项对长度、分数和、梯度加权和的期望绝对值均小于 $1.4\times10^{-16}$。

| KL  | 按 token 的导数 | 逐回答导数     | 两种公式最大绝对差   |
| --- | --------------- | -------------- | -------------------- |
| RKL | 0.097550740785  | 0.093653721852 | $8.33\times10^{-17}$ |
| FKL | 0.044914015138  | 0.035248788470 | $4.17\times10^{-17}$ |

**小型网络对照。** CPU，随机种子 2026，两层 Qwen3，宽 16，4 个查询头、2 个 KV 头，头宽 4，词表 19，生成只用前 17 行。7 个输入位置，注意力块长 3，输出块长 2 或 3。FP32 主干与 Hugging Face eager 的最大绝对差为零。转 FP64 后，逐位置动作分数与两个梯度投影对整图反传的最大绝对差低于 $9\times10^{-16}$，两个加权向量和真 HVP 对整图求导的最大绝对差低于 $1.1\times10^{-14}$。三组各两条、长度组为 $(1,2),(4,5),(3,4)$ 的合成输入检验聚合代数，向量点乘与双线性式差低于 $4\times10^{-16}$。另在两个层、每层三块的计数测试中，关闭提前停止后，普通及联合反传都记录到 `before`、`after` 各 4 次和 `attend` 共 18 次。末层三方向独立测试对自动微分的一、二阶误差分别低于 $9\times10^{-16},5\times10^{-15}$。

**真实权重短序列静态读数。** 使用本地 Qwen3-1.7B 版本 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` 与 Qwen3-4B-Instruct-2507 版本 `cdbee75f17c01a7cc42f958dc650907174af0554`，CPU 六线程，原权重转 FP32。核对学生磁盘上独立存放的输出头与输入嵌入逐元素相同，按一个共享参数处理。两个 tokenizer 的词表合并 added tokens 后完全相同，有 151,669 个合法 ID。原始输出头仍各有 151,936 行。使用本节代码的 `body`，每步重算完整历史，取最后隐藏态、合法行 log-softmax、`torch.multinomial`，生成器种子 20261221。上限六步，双 EOS，未发生提前停止。保留如下输入供确定性重放。

```text
prompt   [151644, 872, 198, 16, 10, 16, 28, 151645, 198, 151644, 77091, 198]
response [151667, 198, 32313, 11, 279, 1196]
mask     [1, 1, 1, 1, 1, 1]
```

生成时单行投影与回放时批量投影的已采动作 log-prob 最大绝对差为 $8.20\times10^{-7}$。$v$ 只在 `layers.0.input_layernorm.weight` 上取原缩放向量除以其欧氏范数，$u$ 只在 `norm.weight` 上同法取值。取 `band(xi)` 全量、逐回答式 (6)、输出块长 3，向量反传时注意力块长 16。两个全参数余向量都实际包含 1,720,574,976 个分量。下表的 $\widehat b$ 是式 (4) **一条回答**的值，右两列分别由正向投影和独立的加权 VJP 点乘得到。

| KL  | 读出                     | JVP 求和         | 全向量点乘       |
| --- | ------------------------ | ---------------- | ---------------- |
| RKL | $v^\top\widehat\Gamma v$ | $-0.00053714685$ | $-0.00053714635$ |
| RKL | $u^\top\widehat\Gamma v$ | $0.00001760319$  | $0.00001760328$  |
| FKL | $v^\top\widehat\Gamma v$ | $0.00174802590$  | $0.00174803523$  |
| FKL | $u^\top\widehat\Gamma v$ | $0.00277212792$  | $0.00277212725$  |

同一输入以 $1/6$ 权重运行全参数 RKL HVP，得 $v^\top\widehat H_R v=-0.00245489$、$u^\top\widehat H_R v=0.000203619$。用末层 `norm_probe` 在固定 FP32 隐藏态上改用 FP64 输出头复算，末层 $u$ 的分数、两种梯度和平均曲率与自动微分的最大绝对差小于 $5.1\times10^{-13}$。这些读数只验证计算路径。单题没有总体区间，负样本曲率也不支持正定假设。没有跑 16K H800 实测，不能用表中符号、方差或时间代替长回答结果。

<a id="lean"></a>

## 7 独立 Lean 4 核验

[原有证明](../lean4/Paper1Theory/TeacherBasin.lean) 的 `score_identity` 处理有限分布的密度导数，[树上证明](../lean4/Paper1Theory/PairAndRollout.lean) 的 `chainKL` 处理路径 KL。本节另给出运行均值增量、独立双和的核分解、条件投影平方差三个代数引理。最后一个取 $y$ 为整个统计量、$x$ 为某一时刻的分数、$p$ 为给定历史的条件质量，假设正是正规方程。有限和分配律无需非负性，作方差解释时还需概率假设。可单独保存为 `Gamma.lean` 在附带 mathlib 的 Lean 4.37.1 环境执行 `lean Gamma.lean`。以下代码已独立核验，未导入原有论文模块。停止时刻、条件独立、谱界和浮点实现的正确性仍由正文证明或数值对照承担。

```lean
import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open Finset
namespace CausalGamma

theorem runningMean (a f t : ℝ) (ht : t ≠ 0) :
    ((t - 1) * a + f) / t - a = (f - a) / t := by
  field_simp
  ring

theorem pairKernel {ι : Type} [Fintype ι] (p l a c d : ι → ℝ) :
    (∑ i, p i * (∑ j, p j * (c i * l j - a i * d j))) =
    (∑ i, p i * c i) * (∑ j, p j * l j) -
    (∑ i, p i * a i) * (∑ j, p j * d j) := by
  rw [sum_mul, sum_mul, ← sum_sub_distrib]
  simp only [mul_sum, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro j _
  ring

theorem projectionGap {ι : Type} [Fintype ι] (p x y : ι → ℝ)
    (b m : ℝ) (h : ∑ i, p i * x i * (y i - m * x i) = 0) :
    (∑ i, p i * (y i - b * x i)^2) =
    (∑ i, p i * (y i - m * x i)^2) +
    (b - m)^2 * (∑ i, p i * (x i)^2) := by
  calc
    _ = (∑ i, p i * (y i - m * x i)^2) +
        (b - m)^2 * (∑ i, p i * (x i)^2) -
        2 * (b - m) * (∑ i, p i * x i * (y i - m * x i)) := by
      simp only [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
      apply sum_congr rfl
      intro i _
      ring
    _ = _ := by rw [h, mul_zero, sub_zero]

end CausalGamma
```
