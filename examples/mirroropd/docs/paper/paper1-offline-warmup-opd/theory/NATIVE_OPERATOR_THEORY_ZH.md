# 固定前缀与在线蒸馏的闭环反馈理论

**摘要** 给定同一位教师、同一损失和同一上线规则，离线预热能否改变学生最终到达的策略？把生成前缀的参数和接受监督的参数分开，就能给出三个可独立检验的答案。第一，改变生成者后，冻结风险的局部最优点怎样移动，由算子 $\mathcal K=-H^{-1}\Gamma$ 决定。第二，每次刷新前只训练有限步时，外层雅可比与 $\mathcal K$ 共享单位乘子条件，振荡边界和短期放大却依赖优化器。第三，在线损失变陡可能完全来自学生访问了不同的前缀。我们给出无须人工划分回答、无须显式求逆的测量方法，并给出在有漂移的检查点上分离这三种效应所需的对照。

[1 闭环算子](#operator) · [2 稳定性与预热](#regimes) · [3 缩放律与轨迹风险](#scaling) · [4 三项测量](#probes) · [5 证明范围与实验](#audit)

**与已有工作的关系** [Perdomo 等](https://arxiv.org/abs/2002.06673)研究策略诱导的数据分布上的自洽解，[Mendler-Dünner 等](https://arxiv.org/abs/2006.06887)研究随机更新与重新部署。[Hong 等](https://arxiv.org/abs/2611.08016)已分析单步参数响应、前缀访问变化和离线准备的后续收益，尤其见其 §3.2–3.4。本文追问重复刷新后的零点、局部稳定性以及从零点附近释放的长期去向。文中的章号如“原定理 2.4”沿用[中文指南](THEORY_GUIDE_ZH.md)，独立编号用于本文的算子与测量结果。

<a id="operator"></a>

## 1 从两个参数到一个闭环算子

### 1.1 总体更新、采样分布和零点

取有限维可辨识参数空间的一个开集，维数为 $n$，后文的 $D$ 专指预条件矩阵。提示来自固定分布。教师在前缀 $h$ 上给出 $q_h$，学生给出 $p_{y,h}$。用自然对数，固定一种全词表条件损失

$$
\ell_F(y;h)=\mathrm{KL}(q_h\Vert p_{y,h}),\qquad
\ell_R(y;h)=\mathrm{KL}(p_{y,h}\Vert q_h).
$$

生成者 $x$ 决定训练前缀分布 $d_x$，评分者 $y$ 决定梯度 $g(y,h)=\nabla_y\ell(y;h)$。例如，在有限视野 $T$ 内，回答含 $L\ge1$ 个有效决策，计入实际采到的终止动作。按有效 token 归约时，

$$
a_x(A)=\sum_{i=1}^T\Pr_x(i\le L,\ h_i\in A),\qquad
d_x(A)=\frac{a_x(A)}{\mathbb E_x L}.
$$

这里 $a_x$ 总质量恰为 $\mathbb E_x L$，因为每个有效位置贡献一次。逐回答平均则为 $\mathbb E_x[L^{-1}\sum_{i\le L}\mathbf1_{\{h_i\in A\}}]$。归约、过滤、温度、停止规则和最大长度共同定义测量对象。以下不假设失败集中在某个动作或位置。

$$
R_x(y)=\mathbb E_{d_x}\ell(y;h),\quad
F(x,y)=\mathbb E_{d_x}g(y,h),\quad
G(\theta)=F(\theta,\theta).
$$

**固定来源（stationary）** 取 $d_x\equiv\nu$，于是 $F(x,y)=\nabla R_\nu(y)$、$\Gamma=0$。**在线刷新（non-stationary）** 在每轮开始用当前学生生成，求梯度时固定所见前缀。这里“固定”描述数据来源，$G(\theta_*)=0$ 才表示参数处于平衡。单点 $\Gamma=0$ 不能反推来源固定。

假设共同支撑上的密度正且 $C^1$，条件损失有限且 $C^2$。有限树可逐项求导，一般空间另要求密度加权的损失、梯度及所用偏导有局部一致可积上界。硬筛选改变支撑时须另证可微性。在对角点 $(\theta,\theta)$ 记

$$
\begin{aligned}
H&=\partial_2 F=\mathbb E_{d_\theta}\nabla^2\ell(\theta;h),\\
\Gamma&=\partial_1 F=\mathbb E_{d_\theta}\!\left[g(\theta,h)\nabla\log d_\theta(h)^\top\right],\\
J_G&=H+\Gamma,\qquad
\boxed{\mathcal K(\theta)=-H(\theta)^{-1}\Gamma(\theta)}\quad(\det H\ne0).
\end{aligned}
$$

**推导** 第二个参数只改变被积函数。对第一个参数用 $\mathrm d d_x=d_x\,\mathrm d\log d_x$，其中按 token 归约还要减去 $\mathrm d\log\mathbb E_x L$。对角链式法则给出两项之和。若直接微分复合风险 $R_\theta(\theta)$，还会出现 $\mathbb E[\ell\,\nabla\log d_\theta]$，本文训练规则不含此项。$\Gamma$ 一般不对称。

**算子的含义** 若 $G(\theta_*)=0$ 且 $H$ 可逆，隐函数定理在该点给出唯一局部解支 $Y(x)$，满足 $F(x,Y(x))=0$、$Y(\theta_*)=\theta_*$。求导得 $H\,\mathrm dY+\Gamma=0$，故 $\mathrm dY=\mathcal K$。若 $H\succ0$，该支由严格局部极小点组成。只有可逆性时，它也可能是鞍点支。若逐前缀精确匹配，则各条件 KL 在同一点取零，逐项梯度都为零，故所有来源共享该零点且 $\Gamma=0$。参数冗余仍可能令 $H$ 奇异。

**坐标无关性的范围** 把梯度视为余向量。在零点，$H,\Gamma:T_{\theta_*}\to T_{\theta_*}^*$，故 $\mathcal K$ 是同一切空间的自映射。令 $\theta=\phi(z)$ 为局部光滑换坐标，$A=\mathrm d\phi$ 可逆。由 $\widetilde F(s,t)=\mathrm d\phi(t)^\top F(\phi(s),\phi(t))$ 得

$$
\widetilde\Gamma=A^\top\Gamma A,\qquad
\widetilde H=A^\top H A+\sum_i G_i\nabla^2\phi_i,\qquad
\widetilde{\mathcal K}=A^{-1}\mathcal K A\quad(G=0).
$$

这证明零点处的谱和单位乘子条件独立于坐标。非零点的普通 Hessian 有上式的额外项，本文的局部线性预测须指定原参数坐标，或另选联络定义协变导数。线性换基始终没有额外项。比较范数、角度或实际步长要指定度量，比较同一预条件器须取 $\widetilde D=A^{-1}DA^{-\top}$。若 $H$ 奇异，可保留多项式形式和方程 $(H+\Gamma)v=0$。限制到子空间或加入阻尼改变了待测对象，除非另证可在商空间良定义，不能把伪逆当作内禀响应。

### 1.2 有限复用保留的分岔条件

**Theorem 1 (Native coordinate-free bifurcation condition and reuse invariance).** _At a zero of $G$ with nonsingular $H$, in any finite dimension and for every integer $S\ge1$, the population block satisfies_

$$
\boxed{\det(I-M_S)=\det(I-P^S)\det(I-\mathcal K)},\qquad P=I-\eta H.
$$

_If $I-P^S$ is invertible, $\ker(I-M_S)=\ker(I-\mathcal K)=\ker J_G$. No rank constraint on $\Gamma$ is needed._

**证明** 设 $y_0=x$，$y_{j+1}=y_j-\eta F(x,y_j)$，$T_S(x)=y_S$，$M_S=\mathrm dT_S(\theta_*)$。在零点每个 $y_j=\theta_*$。同时微分初值和生成者，得 $C_0=I$、$C_{j+1}=PC_j-\eta\Gamma$。迭代并用 $\sum_{j=0}^{S-1}P^j(I-P)=I-P^S$ 得

$$
\begin{aligned}
M_S&=P^S-\eta\sum_{j=0}^{S-1}P^j\Gamma
=P^S+(I-P^S)\mathcal K,\\
I-M_S&=(I-P^S)(I-\mathcal K)=(I-P^S)H^{-1}(H+\Gamma).
\end{aligned}
$$

取行列式即得第一式，去掉可逆左因子得核相等。若 $\rho(P)<1$，则 $P^S\to0$，所以 $M_S\to\mathcal K$，且每个有限 $S$ 都能去掉左因子。证毕。

**边界** 恒等式本身允许 $\det(I-P^S)=0$。例如 $P=-I$ 且 $S$ 为偶数时 $M_S=I$，与反馈无关。核相等只固定 $+1$ 的几何重数。它既不保证代数重数相同，也不能排除大步长下冻结内循环产生额外块不动点。总体映射的导数也不能直接代替随机批的期望导数。复用同批后 $y_j$ 已依赖该批，例如损失 $(y-Z)^2/2$、随机等概率符号 $Z$、初值零，第一步 $y_1=\eta Z$ 已揭示全部噪声。

### 1.3 预条件与优化器状态

**Theorem 2 (Invariance under fixed SPD preconditioning).** _Under Theorem 1, let $D\succ0$ be fixed and $\eta>0$. For $y_{j+1}=y_j-\eta D F(x,y_j)$, set $P_D=I-\eta DH$. Then_

$$
M_{S,D}=P_D^S+(I-P_D^S)\mathcal K,\qquad
I-M_{S,D}=(I-P_D^S)(I-\mathcal K).
$$

**证明** 定理 1 的递推将 $P,\eta\Gamma$ 换为 $P_D,\eta D\Gamma$。保持因子顺序，

$$
\begin{aligned}
\sum_{j=0}^{S-1}P_D^j(\eta D\Gamma)
&=(I-P_D^S)(I-P_D)^{-1}(\eta D\Gamma)\\
&=(I-P_D^S)(\eta DH)^{-1}(\eta D\Gamma)\\
&=(I-P_D^S)H^{-1}D^{-1}D\Gamma=(I-P_D^S)H^{-1}\Gamma .
\end{aligned}
$$

代回即证。只用到 $D,H$ 可逆和 $\eta\ne0$。无需任何交换性，也无需 $P_D$ 可逆。$P_D^{-1}\eta D\Gamma=H^{-1}\Gamma$ 一般错误，例如 $D=H=\Gamma=1,\eta=1/4$ 时左边为 $1/3$。

若 $H\succ0$，$DH$ 相似于 $D^{1/2}HD^{1/2}$，取 $0<\eta<2/\lambda_{\max}(D^{1/2}HD^{1/2})$ 则 $\rho(P_D)<1$。由此在所有这样的 $D,S$ 下保留 $+1$ 条件。冻结 AdamW 的二阶矩分母、取消动量和权重衰减、固定有效步长，才得到上述更新。

**实际 AdamW 的限制** 分开看三个效应。

1. **仅改变分母。** 在常值零点轨迹上，可微的 $D_j$ 的导数乘 $F=0$ 消失。无动量、无衰减时，$C_{j+1}-\mathcal K=(I-\eta_jD_jH)(C_j-\mathcal K)$，故以有序积替代 $P_D^S$ 仍成立。若积有单位乘子，反向等价仍会失败。
2. **保留动量。** 以自治、确定性、无衰减的 $m^+=\beta_1m+(1-\beta_1)G(\theta)$、$\theta^+=\theta-\eta D^+m^+$ 为例，设 $0\le\beta_1<1$、$D^+$ 在平衡处连续正定，分母状态有唯一稳定固定值。单步固定要求 $m^+=m=0$，故 $G=0$。在线性化的单位模态上 $\delta m^+=\delta m=0$，故 $J_G\delta\theta=0$。若分母更新可线性化且其自身无单位模态，分母扰动由其固定方程唯一解出。对普通二阶矩更新，零梯度平方的一阶导数为零，$m^*=0$ 时分母变化不贡献一阶参数步。根号在零点的可微性不能单独假设，应检查含正数值稳定项的乘积。标量固定分母 $D=d$ 下，令 $j=G'$，线性化矩阵的行列式为 $\beta_1$、迹为 $1+\beta_1-\eta d(1-\beta_1)j$，代入特征方程的 $-1$ 得 $\eta d(1-\beta_1)j=2(1+\beta_1)$。振荡阈值确已改变。
3. **真实训练。** 解耦权重衰减率 $\lambda_{\rm wd}>0$ 时，静态方程一般变成 $D_*G(\theta_*)+\lambda_{\rm wd}\theta_*=0$（按参数组应用），零点与折叠位置均可移动。偏差校正、调度、随机梯度和跨轮保留的状态还会改变动力学。非自治过程应比较沿轨迹的雅可比乘积，不能假设存在共同的固定矩阵。

对第 2 点的有限复用，有一个精确的适用条件。令增广状态 $z$ 含参数和所有矩，$\Pi z=\theta$，冻结一步为 $U(x,z)$。在共同静止状态记 $A_z=\partial_z U$、$B_z=\partial_x U$。按定理 1 的递推得到

$$
I-M^{\rm aug}_S=\left(\sum_{j=0}^{S-1}A_z^j\right)(I-A_z-B_z\Pi).
$$

展开右边第一部分即 $I-A_z^S$。故冻结增广步稳定时，几何和可逆，块与在线单步共享单位模态。上述无衰减条件下，静态折叠方程因此仍由 $G=0$ 决定。若没有这些条件，须直接检查增广系统。

### 1.4 何时能压缩成一个数

**Proposition 3 (Rank-one reduction and within-group drift).** _If the sampling law is a mixture of two fixed laws, the feedback has rank at most one. Its only possible nonzero eigenvalue is the signed scalar response $\mathcal G$._

设 $d_x=w(x)d_G+(1-w(x))d_B$，$w(x)=\sigma(\psi(x))\in(0,1)$，$\sigma$ 为 logistic 函数。限定在一条内部极小点支 $\theta_w$ 上，令 $R_w=w\mathcal L_G+(1-w)\mathcal L_B$ 为两库风险混合，$H_w=\nabla^2 R_w(\theta_w)\succ0$，$b_w=\nabla\psi(\theta_w)$，$c_w=\nabla(\mathcal L_B-\mathcal L_G)(\theta_w)$。在 $w(\theta_w)=w$ 的自洽点，

$$
\Gamma=-w(1-w)c_w b_w^\top,\quad
\mathcal K=w(1-w)H_w^{-1}c_w b_w^\top,\quad
\mathcal G=w(1-w)b_w^\top H_w^{-1}c_w.
$$

**证明** 对采样权重微分给出第一式。对极小点方程微分得 $\theta'_w=H_w^{-1}c_w$，从而 $\frac{\mathrm d}{\mathrm dw}w(\theta_w)=\mathcal G$，这里左侧取复合函数的导数。写 $\mathcal K=uv^\top$。其像含于 $\mathrm{span}(u)$，$\det(\lambda I-uv^\top)=\lambda^{n-1}(\lambda-v^\top u)$，因为沿 $u$ 取首基向量后只有首行可能非零，$u=0$ 时直接成立。故 $\det(I-\mathcal K)=1-\mathcal G$。两个因子非零时秩才为一，即使如此也可能 $\mathcal G=0$ 且 $\mathcal K^2=0$。

若同一点的组内分布也随 $x$ 变化，把其导数贡献记为 $E$，即 $\Gamma=-w(1-w)c_w b_w^\top+E$。取

$$
Q=H_w^{-1/2}EH_w^{-1/2},\quad \delta=\|Q\|_2<1,\quad
\mathcal G_E=w(1-w)b_w^\top(H_w+E)^{-1}c_w .
$$

则[原命题 1.4](feedback.tex)给出

$$
\begin{aligned}
\det(I-\mathcal K)&=\det(I+H_w^{-1}E)(1-\mathcal G_E),\\
|\mathcal G_E-\mathcal G|&\le
w(1-w)\sqrt{(c_w^\top H_w^{-1}c_w)(b_w^\top H_w^{-1}b_w)}
\,\frac{\delta}{1-\delta}.
\end{aligned}
$$

事实上 $I+Q$ 可逆，先从 $H_w+\Gamma$ 提取 $H_w+E$ 再用秩一行列式公式。令 $x'=H_w^{-1/2}c_w$、$z=(I+Q)^{-1}x'$，则 $\|z-x'\|\le\delta(\|x'\|+\|z-x'\|)$。移项并与 $H_w^{-1/2}b_w$ 作内积即得界。该界控制单位乘子检验中的标量，$\mathcal G_E$ 一般不再是完整算子的特征值。真实前缀分布有许多独立变化方向，任何两组划分都会丢掉组内变化，除非能独立限制 $E$。后文的探针直接改变生成者。

<a id="regimes"></a>

## 2 多维失稳与预热后的三种去向

### 2.1 单位乘子、折叠与吸引域边界

令 $M=M_{S,D}$、$B=I-P_D^S$，则 $M=I-B(I-\mathcal K)$。局部离散稳定性看 $M$。对 $C^1$ 映射，$\rho(M)<1$ 给出局部指数吸引，$\rho(M)>1$ 给出不稳定，等号要看高阶项。前者可取某个 $k$ 使 $\|M^k\|<1$，对第 $k$ 次迭代用连续性和均值不等式。后者可按模大于一与其余广义特征空间分解，取适配范数使扩张块最小伸长率大于一且大于其余块范数（缩放 Jordan 基即可）。在其余分量不大于扩张分量的锥内，$o(\|z\|)$ 误差足够小时锥保持且扩张分量逐步放大，故任意近的初值也能离开小球。

**Fold criterion.** _A unit multiplier is a singularity test. A simple fold of equilibria additionally requires a transverse parameter and nonzero quadratic curvature in the null direction._

给 $G(\theta,\mu)$ 引入光滑外部控制量 $\mu$，如教师条件分布的一条光滑变化路径。设 $G$ 为 $C^2$，在 $(\theta_*,0)$ 为零，$J=J_G$ 秩为 $n-1$，$Jv=0,\ l^\top J=0$，$v,l$ 非零。若

$$
a=l^\top\partial_\mu G\ne0,\qquad
b=\tfrac12 l^\top\partial_\theta^2G[v,v]\ne0,
$$

则附近的平衡曲线在 $\mu=0$ 折叠。将 $\theta-\theta_*=sv+z$，$z$ 取在核的补空间。投影到 $\mathrm{im}\,J$ 后，$J$ 在补空间上是到像空间的同构，隐函数定理解出 $z=z(s,\mu)$ 且 $z_s(0,0)=0$。剩余标量方程为 $l^\top G=a\mu+bs^2+o(|\mu|+s^2)=0$，再解得 $\mu(s)=-(b/a)s^2+o(s^2)$。二阶导非零保证一侧两根、另一侧无根，结论限于邻域。

对有限块，$x-T_{S,D}(x)$ 局部可写为 $L_S(x,\mu)G(x,\mu)$。确实，沿 $x$ 到 $y_j$ 积分 $\partial_2F$ 得平均矩阵 $\bar H_j$，于是 $L_0=0$、$L_{j+1}=(I-\eta D\bar H_j)L_j+\eta D$。在零点 $L_S=BH^{-1}$。若 $B$ 可逆，连续性给出附近相同的根集。要称为离散系统的普通鞍结分岔，还应检查 $M$ 的 $+1$ 单重且其余模态离开单位圆。此时左零向量变为 $l^\top L_S^{-1}$，沿核的一次项为零，乘积法则保留上述两项非退化性。

**预热改变初值**，上线后的 $G$ 可以完全不变。若存在两个吸引点，中间有一个双曲鞍点，恰一维不稳定且其余方向稳定，则局部稳定流形定理给出余维一稳定流形。还要验证其两侧分别流向两个吸引点，并且预热路径横穿该面，才有这条路径的局部阈值。下文的释放实验检验这些附加预测。单个投影过零无法识别该面。

### 2.2 实模态的反向振荡与复模态

**Proposition 4 (A common mode and its first flip).** _Suppose $DHv=hv$ and $\mathcal Kv=rv$ for the same nonzero vector, $h>0$. Its block multiplier is $m=r+(1-r)(1-\eta h)^S$. For real $r<-1$ the first loss of strict stability as $\eta$ increases from zero is at_

$$
q=\frac{-1-r}{1-r}\in(0,1),\qquad
\boxed{\eta_c=\frac{1-q^{1/S}}h},\qquad
\lim_{S\to\infty}S\eta_c=\frac1h\log\frac{1-r}{-1-r}.
$$

**证明** 定理 2 作用于共同特征向量即得 $m$。令 $a=1-\eta h$。实数 $r<1$ 时，$|m|<1$ 等价于 $(-1-r)/(1-r)<a^S<1$。若 $r<-1$，从小步长递增，在 $a=q^{1/S}$ 首次碰到 $m=-1$。奇数 $S$ 仅有 $(0,\eta_c)$ 稳定，偶数还允许 $(2/h-\eta_c,2/h)$。将 $q^{1/S}$ 写成 $\exp((\log q)/S)$ 得极限。因此 $1/S$ 是渐近量级。$r=-1$ 时条件为 $0<a^S<1$。$r=1$ 时 $m=1$，$r>1$ 且 $|a|<1$ 时 $m>1$，该方向排斥。乘子达到 $-1$ 只定位线性振荡边界，稳定二周期仍需非线性条件。证毕。

[原命题 1.8](lr_gap.tex)给出无重要性加权、无批噪声的实现。两次二元决策，学生 logits 为 $ky,y$，教师为 $0,-cA$，$A\in\{-1,1\}$ 为第一步动作，$\Pr_x(A=1)=\sigma(kx)$。两步全词表 RKL **求和**。伯努利 RKL 对学生 logit $z$ 的导数为 $\sigma'(z)(z-z_{\rm teacher})$，由两项对数相减得到。因此

$$
F(x,y)=k^2\sigma'(ky)y+\sigma'(y)[y+c(2\sigma(kx)-1)] .
$$

原点为零点，$D=I$ 时 $h=(k^2+1)/4,\ \Gamma=ck/8$。取 $k=1,c=6$ 得 $r=-3/2$，$S\eta_c\to2\log5$。每条路径都长两步。去除重要性采样无法消除这个机制。

若共同模态的 $r$ 为复数，令 $d=1-a^S>0$。由 $|1-d(1-r)|^2=1-2d(1-\mathrm{Re}\,r)+d^2|1-r|^2$，严格稳定当且仅当

$$
\mathrm{Re}\,r<1,\qquad 0<d<\frac{2(1-\mathrm{Re}\,r)}{|1-r|^2}.
$$

例如 $DH=I$、$\mathcal K$ 为平面上放大两倍的直角旋转，则 $r=\pm2i$，$d=2/5$ 已触及单位圆。此处既没有实 $+1$ 也没有实 $-1$。

### 2.3 无共同特征向量时的两个反例

一般需解 $\det((m-1)I+B(I-\mathcal K))=0$。即使 $\rho(P_D)<1$，有限 $S$ 也不能把 $\mathcal K$ 的每个特征值直接代入命题 4。若先固定步长再令 $S\to\infty$，由特征多项式根的连续性，$\rho(M_{S,D})\to\rho(\mathcal K)$。这个极限不能替代有限步检验。

**耦合可以改变结论。** 取 $S=1,D=I,H=\mathrm{diag}(4,1),\eta=1/4$，令 $\Gamma=-H\mathcal K$ 且

$$
I-\mathcal K=\begin{pmatrix}2&4\\-3&-5\end{pmatrix}.
$$

右矩阵的迹、行列式为 $-3,2$，故 $\mathcal K$ 的特征值为 $2,3$。但 $H(I-\mathcal K)$ 的迹、行列式为 $3,8$，有一对共轭复根。$M$ 的两根模平方均为 $\det M=1-3/4+8/16=3/4<1$。所以即使有实特征值超过一，也不能据此断言有限块排斥。一个可保留的充分判据是 $\det(I-\mathcal K)<0$ 且 $\rho(P_D)<1$。此时实矩阵的共轭对贡献正因子，$\det B>0$，故 $\det(I-M)<0$ 迫使 $M$ 至少有一个实根大于一。

**稳定也能先放大。** 在指定欧氏度量下，若矩阵与其转置不交换，称为非正规矩阵。取 $H=D=I,\eta=1$，则 $M=\mathcal K$。令

$$
\mathcal K=\begin{pmatrix}\rho&N\\0&\rho\end{pmatrix},\qquad
M^j=\begin{pmatrix}\rho^j&jN\rho^{j-1}\\0&\rho^j\end{pmatrix},
\qquad 0<\rho<1,\quad j\ge1.
$$

由严格上三角部分平方为零即得幂式。$M^j\to0$，而 $\|Me_2\|\ge|N|$ 可任意大。故测得一次放大不能证明失稳，特征值小也不能保证轨迹一直留在线性化邻域。以上矩阵例子可取仿射场 $F(x,y)=Hy+\Gamma x$ 验证，只是线性代数反例。实际测量应同时报告分方向的有符号响应、有限时间范数和离开局部邻域的时刻。

### 2.4 三种预热结局及其可检验差异

离线最优 $c$ 只满足 $\mathbb E_\nu g(c,h)=0$。同损失上线时，初始漂移由 $b=G(c)=\sum_h(d_c(h)-\nu(h))g(c,h)$ 决定。若从 FKL 切到 RKL，应再加上 $\mathbb E_\nu[g_R(c,h)-g_F(c,h)]$，上式的换源项用 $g_R$。未收敛还须加离线残余。$b$ 决定第一步，$\Gamma$ 决定改变生成者时这一步如何变化。

一个局部检查可将二者联系起来。若在闭球 $\overline B(c,R)$ 内有 $\mu I\preceq A=A^\top\preceq LI$、$0\le\delta<\mu$，且 $\|G(x)-G(y)-A(x-y)\|\le\delta\|x-y\|$，则 $0<\eta\le2/(L+\mu)$ 时，$I-\eta G$ 的 Lipschitz 常数至多 $1-\eta(\mu-\delta)$。这是 $\|I-\eta A\|$ 的谱界加割线误差。若 $\|b\|<(\mu-\delta)R$，映射把球送回自身，压缩映射定理给出唯一球内零点，距 $c$ 至多 $\|b\|/(\mu-\delta)$。反之 $\|b\|>(\|A\|+\delta)R$ 可排除球内零点，因为代入任一零点即矛盾。中间区域未定，有限条测线也不能认证整球。

**I. Persistence across a separatrix 跨过分界后保持。** [原定理 3.1](routing.tex)的固定长度例子中，学生在所有位置共享成功率 $x$。前三位至少两次成功的概率 $m(x)=3x^2-2x^3$。教师前三位概率 $b_0$，其后 $J$ 位按这一实际事件取 $r_0$ 或 $c_0$，$0<c_0<r_0<1,\ 0<b_0<1$。对等位置 FKL，伯努利概率梯度为 $(x-p)/(x(1-x))$，乘逆 Fisher 度量后，在线连续流为

$$
\dot x=f(x)=a+d\,m(x)-x,\qquad
a=\frac{3b_0+Jc_0}{J+3},\quad d=\frac{J(r_0-c_0)}{J+3}.
$$

$f(0)>0>f(1)$ 且 $f'=6dx(1-x)-1$。恰当 $d>2/3$ 且局部极小值负、极大值正时有三单根 $x_-<x_c<x_+$。逐区间符号为 $+,-,+,-$，唯一性禁止越根，单调有界轨迹只能收敛到相邻零点。中根的 $\mathcal K=dm'(x_c)>1$。冻结目标 $z$ 下 $x(t)=z+(x_0-z)e^{-t}$，故从 $x_0<x_c$ 进入高盆当且仅当 $z>x_c$ 且 $t>\log[(z-x_0)/(z-x_c)]$。等号停在分界。换成在线 RKL 必须重求根。此例用真实自回归事件实现标量模式，通用判据无需观测该事件。

**II. Erasure in a single low basin 高位解缺失。** [原定理 2.4](basin.tex)中，教师第一位成功率 $15/16$，后 15 位在首位成功或失败后分别为 $193/240,1/240$。共享一个概率的学生无法同时实现这些条件分布。全支撑、等长、全词表 FKL 逐 token 平均，冻结首位生成概率 $x$ 后，16 个目标的均值是 $m(x)=1/16+3x/4$，故

$$
F(x,y)=\frac{y-m(x)}{y(1-y)},\qquad
c=m(15/16)=49/64,\quad G(x)=\frac{x-1/4}{4x(1-x)} .
$$

导数换号保证教师库上 $c$ 唯一最优，在线仅有 $u=1/4$。概率坐标梯度下降取 $\eta=1/32$，在 $I=[1/16,15/16]$ 内每一步是 $(1-a_y)y+a_y m(x)$，$a_y=1/[32y(1-y)]\in[1/8,8/15]$。$m(I)\subset I$，且 $m(x)-u=3(x-u)/4$。只要 $|y-u|\le|x-u|$，新距离就至多为 $(1-a_y/4)|x-u|\le31|x-u|/32$。从 $y=x$ 归纳并刷新，任意有限 $S\ge1$ 都收敛。$x>u$ 时 $u<m(x)<x$，故从 $c$ 释放后块末严格递减。这里低点的 $\mathcal K=3/4$，失去高位无需任何高增益失稳。容量冲突可以导致这种结果，单凭不可实现性无法推出它。

**III. Source mismatch in a flat valley 平坦方向上的换源与暂态恢复。** 在一个弱曲率方向考虑固定库风险 $R_i(z)=\lambda(z-c_i)^2/2$，$0<\eta\lambda\ll1$。从 $c_1$ 切至库 2 后 $z_j-c_2=(1-\eta\lambda)^j(c_1-c_2)$。两库最优点即使相距很远，初始梯度也可很小，切回后按同一倍率恢复。这个例子甚至在每段 $\Gamma=0$ 时成立。对上线后同一规则，若距目标的误差满足 $e_{j+1}\le q e_j+b\mu^j$，$e_j,b\ge0,\ 0\le q,\mu<1$，则 $e_j\le q^je_0+b\sum_{i<j}q^{j-1-i}\mu^i\to0$，因为和至多为 $j\max(q,\mu)^{j-1}$。另一个精确情形是[原命题 3.8](length.tex)的连续非降自映射 $T:[0,1]\to[0,1]$，$x_{j+1}=\max(0,T(x_j)-b\mu^j)$。上下极限由连续保序性均为不动点，唯一时相同。若存在 $T(u)\le u$，则进入 $[0,u]$ 后按归纳无法向上逃出。

这三种解释可由同规则释放、双侧返回和固定库交叉评分区分，未穷尽周期、噪声诱导跳转等可能。[历史 S1 换源](../reports/2026-12-20-纯无复用S1设定下OPD动力学与实证全面分析.md)从继承 S8 状态的 u480 出发，换源 80 步再切回 80 步，两固定库均值与持续在线对照的差距各缩小约 96%。这支持检验暂态恢复，尚未测出平坦曲率或参数复原。

<a id="scaling"></a>

## 3 损失的缩放律、前缀迁移与轨迹风险

### 3.1 固定评价库上的谱模型

[原定理 6.1–6.5](scaling.tex)讨论固定读出与度量下的残差。以下 $A$ 是输出空间的学习算子，$\mathcal K$ 是参数空间的生成反馈，两者的谱不能互换。设平方损失 $L(t)=\|e(t)\|^2>0$，预算 $t>0$，定义单位时间相对下降速度 $h=-L'/L$、局部对数斜率 $\alpha=th$、对数曲率 $\kappa=-t\alpha'$。正曲率表示斜率的绝对值在下降（限于损失下降段）。局部二次 KL 近似、同一有效时钟和固定评价库都须检验。固定来源只令 $\Gamma=0$，不会自动给出常核。

**6.1 Spectral power law.** 若 $e'=-Ae$ 且 $A$ 为固定对称半正定矩阵，特征基逐项求解得 $L=\sum_i w_i e^{-r_i t}$，$w_i=e_i(0)^2$，$r_i=2\lambda_i(A)$。零速率部分 $F_{\perp}=\|\mathrm{Proj}_{\ker A}e(0)\|^2$ 是正交地板，下文简写 $F_{\perp}$ 以区别于梯度场 $F(x,y)$。连续谱模型把能量密度与衰减率分别设为 $C k^{-b}$ 与 $2\lambda k^{-a}$。对 $a,C,\lambda>0,b>1$，置 $p=(b-1)/a$，代换 $z=2\lambda t k^{-a}$ 得

$$
\int_0^\infty C k^{-b} e^{-2\lambda t k^{-a}}\mathrm dk
=\frac{C}{a}\Gamma_{\rm E}(p)(2\lambda t)^{-p}.
$$

$\Gamma_{\rm E}(p)=\int_0^\infty z^{p-1}e^{-z}\mathrm dz$。此恒等式只用于 $t>0$，不能把无限积分当作有限初始损失。有限谱也有类似窗口。设 $x=\log t=ak+v$，整数 $0\le k\le n,\ 0\le v\le a,\ c>0$。则

$$
\sum_{j=0}^n \exp[-cj-\exp(x-aj)]\asymp t^{-c/a}.
$$

乘以 $e^{cx/a}$，第 $k$ 项至少 $e^{-e^a}$。右侧 $j=k+l$ 各项至多 $e^ce^{-cl}$，左侧 $j=k-l$ 各项至多 $e^c\exp(cl-e^{al})$，两侧均可求和，常数只依赖 $a,c$。超出窗口后有限正速率谱最终由最慢项主导。

**6.2 Depletion and floor.** 令 $p_i=w_i e^{-r_i t}/L$。因 $p_i'=p_i(\mathbb E_t r-r_i)$，直接求导得

$$
h=\mathbb E_t r,\qquad h'=-\mathrm{Var}_t(r),\qquad
\kappa=t(t\,\mathrm{Var}_t(r)-\mathbb E_t r).
$$

若 $L=F_\perp+U(t)$，$F_\perp\ge0$ 为常量，$U>0$ 二次可微，$q=U/L$，则 $q'=-q(1-q)\alpha_U/t$，故

$$
\alpha_L=q\alpha_U,\qquad
\kappa_L=q\kappa_U+q(1-q)\alpha_U^2.
$$

一个指数项已能让 $h$ 恒定而 $\alpha$ 递增。有限窗拟合出的常数也可能吸收噪声，不能仅凭拟合确认不可学习的正交残差。

**6.3 Ordered sources.** 同一速率轴上两组非负初始能量 $a_i,b_i$ 各自归一化。若所有 $(a_i b_j-a_j b_i)(r_j-r_i)\ge0$ 且至少一对严格，则每个 $t>0$ 有 $L_a>L_b$、$\alpha_a<\alpha_b$。展开双和得 $2AB(\mathbb E_b f-\mathbb E_a f)=\sum_{ij}(a_i b_j-a_j b_i)(f_j-f_i)$，其中 $A,B$ 为各自总质量。取递增函数 $f_i=-e^{-r_it}$ 得第一式。再将两组权重各乘 $e^{-r_it}$，每个二阶子式只乘正数，取 $f_i=r_i$ 得第二式。教师的训练阶段无法单独保证这个序。

**6.4 A changing kernel.** 当 $A(t)$ 对称可微，$e'=-A(t)e$，令 $m=\langle e,Ae\rangle/\|e\|^2$，则

$$
h=2m,\qquad
h'=\frac{2\langle e,A'e\rangle-4\|Ae-me\|^2}{\|e\|^2}.
$$

由 $(\langle e,Ae\rangle)'=\langle e,A'e\rangle-2\|Ae\|^2$ 和 $L'=-2mL$ 即得。加速需要第一项超过第二项。整体学习率变化也可改变第一项，不能只据斜率认定表示变化。

**6.5 Train–heldout curvature reversal.** 若训练只读出 $U=A_0e^{-rt}$，留出集额外读出不变且正交的能量 $F_\perp$，其中 $A_0,r>0$，则由 6.2

$$
\kappa_{\rm train}=-rt,\qquad
\kappa_{\rm held}=qrt[rt(1-q)-1],\qquad
\kappa_{\rm held}>0\iff rtF_\perp>F_\perp+U .
$$

更一般地，对有限非负谱，训练最慢活跃速率 $g>0$ 时，提取 $e^{-gt}$ 后余项指数衰减，$t\,\mathrm{Var}_t(r)\le t\,\mathbb E_t(r-g)^2\to0$，均速趋于 $g$。留出有正地板且有正速率活跃项时，设最小活跃正速率为 $\delta$，则均速趋零，$\mathrm{Var}_t(r)\ge\mathbb E_t r(\delta-\mathbb E_t r)$。故两曲率最终一负一正。若留出读出还有随训练变化的交叉项，这一预测失去依据。

### 3.2 在线斜率能被前缀迁移放大

**6.6 Online log-slope decomposition.** 把每条前缀直接作为下标，$p_h(t)=d_{\theta(t)}(h)$、$\ell_h(t)=\ell(\theta(t);h)$。对正的在线损失 $L_{\rm on}=\sum_h p_h\ell_h$ 用乘积法则，

$$
\alpha_{\rm on}=
\underbrace{-\frac{t}{L_{\rm on}}\sum_h p_h\dot\ell_h}_{\alpha_{\rm fixed}}+
\underbrace{-\frac{t}{L_{\rm on}}\sum_h \dot p_h\ell_h}_{\alpha_{\rm route}}.
$$

第一项冻结当下访问率，第二项刻画访问率变化。两者与 $\Gamma$ 的差别在于，第二项对损失加权，$\Gamma$ 对条件梯度加权。取两项条件损失 $B=1+1/t$ 和 $65B$，后者质量 $1/(1+t^4)$，则 $L_{\rm on}=B(65+t^4)/(1+t^4)$，故

$$
\alpha_{\rm on}=\frac1{1+t}+\frac{256t^4}{(1+t^4)(65+t^4)}.
$$

任意固定混合的斜率只有递减的第一项，在线斜率却在 $t=2$ 超过 3，在 $1/2$ 与 $4$ 都小于 2。连续性保证区间内部有峰，无需假定全域单峰。第 4 节直接用整库交叉评分验证这一解释。

### 3.3 路径 KL 的精确分解和覆盖界

**Theorem 5.4 of the source text (Autoregressive tree coverage, `thm:tree`).** _Path KL adds conditional KL under the numerator policy. Missing prefix mass propagates through the overlap of the two prefix laws._

在[原前缀树设定](pair.tex)中，提示、词表、视野 $T$ 和停止规则相同，保留完整历史，停止后用共同的零代价吸收动作补齐。令 $P,Q,N$ 为学生、教师、资料库的路径律，学生与资料库在深度 $d$ 的质量为 $p_d,\nu_d$，转移为 $\pi_h,\mu_h$。假设 $P$ 对 $Q$ 绝对连续且所用条件 KL 有限，$\ell_h=\mathrm{KL}(\pi_h\Vert q_h)$。定义

$$
\begin{aligned}
E_C(p\Vert\nu)&=\sum_h[p(h)-C\nu(h)]_+,\quad C_0=1,\quad C_{d+1}=C_dc_d,\quad c_d\ge0,\\
m_d&=\sum_h\min(p_d(h),C_d\nu_d(h))E_{c_d}(\pi_h\Vert\mu_h).
\end{aligned}
$$

则

$$
\mathrm{KL}(P\Vert Q)=\sum_{d<T}\mathbb E_{p_d}\ell,\qquad
E_{C_d}(p_d\Vert\nu_d)\le\sum_{j<d}m_j.
$$

逐层省略下标，取 $\tau\ge0$、$f=\min(\ell,\tau)$，$\nu\bar w=\min(p,C\nu)$，$\nu=0$ 处 $\bar w=0$。这里 $\bar w$ 只是截断的密度比。逐层上界为

$$
\mathbb E_p\ell\le
\mathbb E_p(\ell-\tau)_+ +\tau E_C(p\Vert\nu)
+\min\left\{C\mathbb E_\nu f,\sqrt{\mathbb E_\nu[\bar w^2]\,\mathbb E_\nu[f^2]}\right\}.
$$

**证明** 分解路径概率、取对数比并在分子分布下逐项求期望，提示项抵消。对非负数有

$$
[pa-qcb]_+\le[p-q]_+a+\min(p,q)[a-cb]_+ .
$$

$p\ge q$ 时加减 $qa$，否则把负项中的 $q$ 降至 $p$。逐边令 $q=C_d\nu_d(h)$，$a,b$ 为两转移概率，先求和动作再求和前缀，旧缺口只计一次，新项为 $m_d$。从初始缺口零归纳。最后将损失拆为超额尾部和 $f$，用 $p=\nu\bar w+(p-C\nu)_+$。缺口项至多 $\tau E_C$，重叠项分别用 $\bar w\le C$ 和 Cauchy–Schwarz。逐层相加即得轨迹界。FKL 交换分子与分母，必须用教师访问率。证毕。

**原命题 5.5 Token–path reversal.** 两步树上教师第一步继续率为 $1/2$，继续后各方条件分布相同。继续率为 $s$ 的学生路径 RKL 是 $k(s)=s\log(2s)+(1-s)\log(2(1-s))$，平均长度为 $1+s$。学生 A、B 取 $s=0.1,0.95$，轨迹风险从 $0.3681$ 升到 $0.4946$ nat，而 $k(s)/(1+s)$ 从 $0.3346$ 降到 $0.2536$。先逐条平均也反序，因均值是 $k(s)(1-s/2)$。

实际报告须分开同库条件 KL、按分子策略生成的每答累计 KL、有效长度和任务分。资料库不覆盖的高损失尾部，若无目标策略样本或矩上界，不能由资料库均值估出。有限视野的路径风险也不能外推到截断后的回答。

<a id="probes"></a>

## 4 十亿参数模型的三项无标签测量

以下测量不用构造稠密 Hessian，也不用计算矩阵逆。所有向量读数均在同一模型的原始参数坐标中完成，默认欧氏范数。若实际只微调正交基 $U$ 张成的方向，同时限制生成端，则测到 $-(U^\top HU)^{-1}U^\top\Gamma U$。它通常不同于 $U^\top\mathcal K U$，因为把 $H\mathcal K U=-\Gamma U$ 投影后还含 $U^\top H(I-UU^\top)\mathcal K U$。用分片累加内积和范数可避免拼接完整参数，存储随方向数和参数量线性增长。

### 4.1 探针一 交叉策略方向场

**Proposition 5 (The directional quotient).** _On a straight chord, the ratio of the two partial derivatives is a generalized Rayleigh quotient. It identifies a scalar restriction only under additional invariance conditions._

选同一初始化谱系的两个检查点，$s=\|\theta_B-\theta_A\|>0$，$\hat u=(\theta_B-\theta_A)/s$，$\theta_\alpha=\theta_A+s\alpha\hat u$。第一下标 $\alpha$ 是评分者，第二下标 $\beta$ 是生成者。定义

$$
V(\alpha,\beta)=\langle-F(\theta_\beta,\theta_\alpha),\hat u\rangle .
$$

在对角点，沿直线微分，令 $a=\hat u^\top H\hat u,\ b=\hat u^\top\Gamma\hat u$，则

$$
\partial_\alpha V=-sa,\qquad
\partial_\beta V=-sb,\qquad
\boxed{r_{\hat u}=-\frac{\partial_\beta V}{\partial_\alpha V}
=-\frac{b}{a}
=\frac{\hat u^\top H\mathcal K\hat u}{\hat u^\top H\hat u}},
\qquad
\frac{\mathrm dV(\alpha,\alpha)}{\mathrm d\alpha}=-sa(1-r_{\hat u}).
$$

前两式只需可微，比例要求 $a\ne0$，最后一个商另需 $H$ 可逆。直接代入 $H\mathcal K=-\Gamma$ 即证。若 $a>0$，$r_{\hat u}>1$ 表示欧氏下降流沿此方向的初始径向扩张。确实，两条相邻轨迹初差为 $\epsilon\hat u$ 时，半平方距离对时间的导数为 $-\epsilon^2(a+b)+o(\epsilon^2)$。预条件更新要改用 $D^{-1}$ 度量才能得到同一个分子，直线外的优化器运动还要另测。

**何时等于特征值。** 假设 $H\succ0$，写 $\langle u,v\rangle_H=u^\top Hv$。对给定实特征值 $\lambda$，$r_{\hat u}=\lambda$ 当且仅当 $(\mathcal K-\lambda I)\hat u\perp_H\hat u$。若 $\hat u$ 为右特征向量，或 $\mathcal K$ 在包含它的子空间上等于 $\lambda I$，当然成立。若只有垂直残差，数值可能恰好相等，不能据此确认特征向量。具体地，

$$
\mathcal K\hat u=r_{\hat u}\hat u+z,\qquad z\perp_H\hat u.
$$

若 $\hat u^{\perp_H}$ 本身不变，矩阵在这一分解下为块下三角，故 $r_{\hat u}$ 是一个特征值，即便 $z\ne0$。仅仅落在多维不变子空间内不够。若 $\mathcal K$ 对 $H$ 自伴，展开在 $H$ 正交特征基中，商是按系数平方加权的平均。一般情形商只看到 $H^{1/2}\mathcal K H^{-1/2}$ 的对称部分，因为反对称部分的二次型为零。第 2.3 节的三角例在 $\hat u=(1,1)^\top/\sqrt2$ 上给出 $\rho+N/2$，可远在谱之外。若 $H$ 不定，连正内积解释也会丢失。

**复现实验。** 取同题、同生成协议的中心库和 $\beta=\alpha_0\pm\Delta$ 两个新库，后两库都用 $\theta_{\alpha_0}$ 评分，中心库用 $\theta_{\alpha_0\pm\Delta}$ 评分。分别取中心差分，两个步长以实际 FP32 位移校验。只测对角线会把两个偏导混在一起。若要检查耦合，再选若干正交方向 $u_i$，以 $u_j$ 作扰动、$u_i$ 作读出，分别记录 $u_i^\top Hu_j$、$u_i^\top\Gamma u_j$，并记录未投影向量在该子空间外的范数。$V(\alpha,\alpha)=0$ 仅给出一个投影为零，须独立检查全梯度、横向漂移及实际更新。

**HQ669 的限制。** [原审计](../reports/2026-12-20-HQ669-gamma-feedback-v3结果深度审计.md)在 u0 取指向未来 u160 的方向，32 题、每题每条件两个种子、生成上限 512。Base 半径 $0.10$ 的跨种子 $\langle\Gamma v,Hv\rangle$ 估计为 $311.5$，按题配对重采样区间 $[40.1,747.2]$。但 $v^\top\Gamma v$ 为 $0.032\ [-0.303,0.417]$，$r_v$ 为 $-0.225\ [-3.822,3.220]$。前者的交叉内积几乎全来自横向。令 $v=e_1,Hv=(1,1)^\top$，$\Gamma v=(-1,2)^\top$ 或 $(1,0)^\top$ 即可使交叉内积同为一、径向符号相反。Inst 的截断能量比为零也不能证明反馈消失。这批读数不识别特征值、分岔或原 16K 训练的恢复力。

### 4.2 探针二 冻结最优响应与有限步微调

这里 $K$ 表示探针内步数，$S$ 表示训练复用数，$\mathcal K$ 始终是算子。选择检查点 $\theta_0$、非零方向 $v$、固定 $D\succ0$ 和 $\eta>0$。令 $g_0=F(\theta_0,\theta_0)$，$H_0,\Gamma_0,\mathcal K_0,P_D$ 均在该点取值。只改变生成者 $x_t=\theta_0+tv$，两个评分者都从 $\theta_0$ 出发：

$$
y_0(t)=\theta_0,\qquad
y_{j+1}(t)=y_j(t)-\eta D F(x_t,y_j(t)),\quad
\theta_K^\pm=y_K(\pm\epsilon).
$$

**Theorem 6 (Exact finite-horizon sensitivity off equilibrium).** _Suppose $F$ is $C^3$ on a neighborhood of the two-argument trajectories for $|t|\le\epsilon_0$. With $K$ fixed, define_

$$
\bar y_j=y_j(0),\quad
H_j=\partial_2F(\theta_0,\bar y_j),\quad
\Gamma_j=\partial_1F(\theta_0,\bar y_j),\quad A_j=I-\eta DH_j.
$$

_Then, with later factors on the left and the empty product equal to $I$,_

$$
\boxed{
\frac{\theta_K^+-\theta_K^-}{2\epsilon}
= W_K(v)+R_\epsilon,\qquad
W_K(v)=-\eta\sum_{j=0}^{K-1}A_{K-1}\cdots A_{j+1}D\Gamma_j v
}
$$

$$
\|R_\epsilon\|\le\frac{\epsilon^2}{6}\sup_{|t|\le\epsilon}\|y_K^{(3)}(t)\|.
$$

_At equilibrium, or when both partial derivatives stay constant along the center trajectory, $W_K(v)=(I-P_D^K)\mathcal K_0v$ if $H_0$ is invertible._

**证明** 记 $z_j=y_j'(0)$。由初值固定，$z_0=0$，链式法则给出 $z_{j+1}=A_j z_j-\eta D\Gamma_j v$，反复代入即得 $W_K=z_K$。泰勒展开为

$$
y_K(\pm\epsilon)=\bar y_K\pm\epsilon z_K+
\tfrac12\epsilon^2 y_K''(0)+R_\pm,\qquad
\|R_\pm\|\le\tfrac16\epsilon^3\sup_{|t|\le\epsilon}\|y_K^{(3)}(t)\|.
$$

相减时，**共同位移 $\bar y_K-\theta_0$ 与二阶偶项精确消掉**。但 $\bar y_1=\theta_0-\eta Dg_0$，以后各步的偏导沿这条中心轨迹取值。若 $g_0=0$ 则 $\bar y_j=\theta_0$，定理 2 的几何和给出简式。仅有 $C^1$ 时差商误差一般只能写为 $o(1)$。证毕。

**两步即可看到偏差。** 在一维原点取 $D=1$，$F(x,y)=g+y+x(1+cy)$。此时 $H_0=\Gamma_0=1$，$\mathcal K_0=-1$，$\bar y_1=-\eta g$。递推给出

$$
W_2=-(2\eta-\eta^2)+c\eta^2g\quad(v=1).
$$

第一项才是 $(1-P_D^2)\mathcal K_0$。第二项不会随 $\epsilon\to0$ 消失。若改为一直训练到真实冻结零点 $y_*=Y(\theta_0)$，且存在光滑解支、$\partial_2F(\theta_0,y_*)$ 可逆，隐函数导数为 $-[\partial_2F(\theta_0,y_*)]^{-1}\partial_1F(\theta_0,y_*)$。它取值在 $y_*$，延长训练可能让目标偏离 $\mathcal K_0$。不能无条件交换 $K\to\infty$ 和 $\epsilon\to0$。

**可量化的漂移误差。** 使用同一诱导范数。设中心轨迹所在凸域内 $\|I-\eta D\partial_2F(\theta_0,y)\|\le q<1$，并且 $\|\partial_2F(\theta_0,y)-H_0\|\le L_H\|y-\theta_0\|$、$\|\partial_1F(\theta_0,y)-\Gamma_0\|\le L_\Gamma\|y-\theta_0\|$。令 $z_j^0=(I-P_D^j)\mathcal K_0v$，则

$$
\begin{aligned}
\|\bar y_j-\theta_0\|&\le\eta\|Dg_0\|\frac{1-q^j}{1-q},\\
\|W_K-z_K^0\|&\le\eta\|D\|\sum_{j<K}q^{K-1-j}\|\bar y_j-\theta_0\|
\left(L_H\|z_j^0\|+L_\Gamma\|v\|\right).
\end{aligned}
$$

第一行由冻结步的 Lipschitz 性和首步位移递推。第二行逐步相减，误差满足 $e_{j+1}=A_je_j-\eta D[(H_j-H_0)z_j^0+(\Gamma_j-\Gamma_0)v]$，$e_0=0$。取范数展开即得。若没有可信的 $q,L_H,L_\Gamma$，只报告中心轨迹敏感度。

### 4.3 怎样从有限步读数估计 $\mathcal K_0v$

**Corollary 6.1 (Centered probe and residual certificate).** _Subtract the same constant covector $g_0$ from both frozen fields at every step. This makes the central trajectory stationary without changing either partial derivative at the base point._

具体做法是仅在测量时用 $F^\circ(x,y)=F(x,y)-g_0$。对两次生成、每个内步、所有扰动方向都冻结同一个 $g_0$，不随 $x$ 重估。否则若各自减去 $F(x,\theta_0)$，两次微调都不会移动。$F^\circ(\theta_0,\theta_0)=0$，两偏导不变，故由定理 6，

$$
\Delta_K^\circ(v)
=\frac{y_K^\circ(+\epsilon)-y_K^\circ(-\epsilon)}{2\epsilon}
=(I-P_D^K)\mathcal K_0v+O_K(\epsilon^2).
$$

这是局部线性响应的诊断，不改变后续正式 OPD。若因有限样本只得到 $\widehat g_0$，上节界中的 $g_0$ 换成 $g_0-\widehat g_0$。若每步又换小批，须计入每步额外扰动。

**两个冻结对照有不同作用。**

- **相同初值、相同来源。** 两次都从 $\theta_0$ 出发，生成者均为 $\theta_0$。同一库和同一确定性计算的差商为零。独立重采的重复实验给出噪声尺度。将同一中心终点从正、负终点各减一次再作差，代数上完全不变，不能校正漂移或恢复遗漏的 $P_D^K\mathcal K_0v$。
- **改变初值、固定来源。** 固定中心生成库，仅将评分者初值设为 $\theta_0\pm\epsilon z$。用中心化更新时，其中心差商 $C_K(z)=P_D^Kz+O_K(\epsilon^2)$，因为敏感度递推没有 $\Gamma$ 项。两端同时改变初值与生成者的整块差商应等于 $C_K(v)+\Delta_K^\circ(v)+O_K(\epsilon^2)$。未中心化时初值项为 $A_{K-1}\cdots A_0v$，同样可加，这是复合映射对两个输入求导的线性性。

若 $H_0\succ0$ 且步长满足定理 2，在 $\|v\|_{D^{-1}}^2=v^\top D^{-1}v$ 中 $q=\|P_D\|_{D^{-1}}<1$，因为该范数把 $P_D$ 化成对称矩阵 $I-\eta D^{1/2}H_0D^{1/2}$。略去差分和采样误差，记 $W=(I-P_D^K)\mathcal K_0v$，$C=P_D^K$。则

$$
\mathcal K_0v=W+C\mathcal K_0v,\quad
\|W-\mathcal K_0v\|\le q^K\|\mathcal K_0v\|,\quad
\|z-\mathcal K_0v\|\le\frac{\|z-W-Cz\|}{1-q^K}.
$$

最后一式用 $\|(I-C)e\|\ge(1-q^K)\|e\|$。因此可以取长程 $W$，也可从 $z_0=0$ 反复计算 $z_{l+1}=W+Cz_l$，误差为 $-C^{l+1}\mathcal K_0v$。若每轮乘加误差至多 $\xi$，误差上界另加 $\xi/(1-q^K)$。这是用两种短程实验逐次修正有限步误差的方法。

**独立复核。** 在新库上只做方向差分，估计 $\mathcal R(z)=H_0z+\Gamma_0v$。因为 $(I-P_D)(z-\mathcal K_0v)=\eta D\mathcal R(z)$，同一范数下

$$
\|z-\mathcal K_0v\|\le\frac{\eta\|D\mathcal R(z)\|}{1-q}.
$$

若用欧氏范数并已知 $H_0\succeq\mu I>0$，也可用 $\|\mathcal R(z)\|_2/\mu$。检验 $H_0z$ 时固定前缀库，检验 $\Gamma_0v$ 时固定评分者。可用自动微分的 Hessian 向量积替代前一差分。少数方向上 $C_K$ 很小不能证明全空间 $q<1$。若缺少谱下界、残差低于噪声分辨率或出现负曲率，报告 $\Delta_K^\circ$、$C_K$ 和残差本身，保留“不足以识别”。换用 $H_0+\lambda I$ 只能估计相应阻尼响应。

**有符号分量与范数。** 对 $z\approx\mathcal K_0v$ 同报

$$
a_v=\frac{\langle z,v\rangle}{\|v\|^2},\qquad
b_v=\frac{\|z\|}{\|v\|},\qquad
\frac{\|z-a_vv\|}{\|v\|}=\sqrt{b_v^2-a_v^2}.
$$

最后一式来自正交分解。若同一度量中向量误差至多 $E$，前两量的绝对误差分别至多 $E/\|v\|$，由 Cauchy–Schwarz 和反三角不等式得出。回到欧氏读数时须换算度量。$a_v$ 与探针一的 $H$ 加权商一般不同，$b_v$ 也只给算子范数的方向下界。

**能否用幂迭代。** 对同一中心、同一算子反复测 $z$ 并归一化。若严格占优的模最大特征值 $\lambda_1$ 为实、非零且代数单重，初始方向与对应左特征向量内积非零，理想精确迭代收敛到右特征直线。证明是将 $\mathcal K_0^jv$ 按 Jordan 块展开，除以 $\lambda_1^j$ 后其余项为多项式乘严格衰减的几何项。负根会交替变号。共轭对、并列模、非正规性或小谱隙会妨碍识别，可用多方向正交迭代，另报独立库残差。只迭代有限步 $W$ 实际得到的是 $(I-P_D^K)\mathcal K_0$ 的幂。噪声、漂移和分批误差下没有上述收敛保证，小残差在非正规情形也不保证附近有真特征值。

### 4.4 探针三 双侧释放与五个检查点的交叉评分

**双侧释放。** 用发现集找对角场变号的候选点 $\alpha^\star$，在独立提示上复核。以 $\theta_{\alpha^\star\pm\epsilon}$ 和中心为初值，另取两端及横向等长扰动。全部恢复同一 $S=1$ 当前学生采样规则，提示次序与随机数配对，每步重采，不沿用冻结库训练。先对齐优化器状态，再单独比较保留原状态的结果。初差 $2s\epsilon\hat u$ 经一步欧氏下降后除以 $2s\epsilon$ 应为 $(I-\eta J_G)\hat u+O((s\epsilon)^2)$，由对角映射中心差分得出。即使 $G\ne0$ 这个一步预测仍成立，多步应沿中心轨迹相乘。

把沿弦位移、横向位移、固定库输出距离和独立任务表现一起跟踪。两侧短时分开后重新合并支持暂态解释。若早期分开、后期各自返回不同邻域，且从两端向内扰动都回到原侧，才支持存在可重复的分界。相同投影下改变横向初值就改变去向，会否定单坐标阈值。沿参数弦插值不等价于延长实际预热，需另用相邻真实预热检查点复验。

**Proposition 7 (Symmetric four-cell accounting).** _For positive losses and positive unequal budgets, the diagonal log-slope splits exactly into the average fixed-bank and fixed-predictor contrasts._

取同一轨迹五个正预算 $0<t_1<\cdots<t_5$，同题生成五个独立库，每个库由全部五个学生评分。**行 $i$ 为生成者，列 $j$ 为评分者**，两个 KL 方向各建一张表，

$$
L_{ij}=\mathbb E_{h\sim d_{\theta(t_i)}}\ell(\theta(t_j);h),\quad
l_{ij}=\log L_{ij},\quad d_{ij}=\log(t_j/t_i),\quad i<j\ \text{用于取窗}.
$$

先汇总再取对数。对每个 $i<j$ 定义

$$
\begin{aligned}
\alpha_{\rm fixed}^{ij}&=\frac{(l_{ii}-l_{ij})+(l_{ji}-l_{jj})}{2d_{ij}},\\
\alpha_{\rm route}^{ij}&=\frac{(l_{ii}-l_{ji})+(l_{ij}-l_{jj})}{2d_{ij}},\\
\alpha_{\rm on}^{ij}&=\frac{l_{ii}-l_{jj}}{d_{ij}}
=\alpha_{\rm fixed}^{ij}+\alpha_{\rm route}^{ij}.
\end{aligned}
$$

**证明与限制** 相加时两个非对角项抵消。若交叉损失为正且可微，让两端趋近，用一阶展开即得 6.6 的两项。有限窗中两条换序路径的差由 $l_{ii}-l_{ij}-l_{ji}+l_{jj}$ 衡量，对称平均给各方分摊一半交互。它不唯一识别连续时间积分或训练因果效应。固定库项仍沿实际在线训练所得的学生轨迹计算，不能替代一条真正固定来源的训练对照。

五个点给出四个相邻窗口和六个跨窗检查。对每行保持相同回答、掩码、位置、分母和教师。对角线 u0 另报原值，不对零预算或零损失取对数。若在线斜率出现中段峰，检验峰值相对两端的增量由哪一项承担。若固定库项也出现相同增量而换库项近零，应放弃用前缀迁移解释该峰。

### 4.5 三项测量共同的统计边界

1. **总体比值与随机比值。** 对每个独立提示簇记录分子 $U_i$、分母 $N_i>0$，先跨题求 $\sum_i U_i/\sum_i N_i$。若目标为 $\mu=\mathbb E U/\mathbb E N$，误差恰为 $\overline{(U-\mu N)}/\bar N$。独立同分布、二阶矩有限、$\mathbb E N>0$ 时，大数定律和中心极限定理给出一致性和渐近协方差 $\mathrm{Cov}(U-\mu N)/(B(\mathbb E N)^2)$，$B$ 为题数。有限批一般有偏。按题等权和固定视野归约应分别估计。重采样时整题保留全部条件和种子，重算各自分母、差商、对数和全部窗口。
2. **差分的噪声。** 正负两估计 $X_\pm$ 的任一标量投影之差商方差恰为 $(\mathrm{Var}X_++\mathrm{Var}X_--2\mathrm{Cov}(X_+,X_-))/(4\epsilon^2)$。若独立且各为 $O(1/B)$，标准误为 $O(1/(\sqrt B\,\epsilon))$，需 $\epsilon\to0$ 同时 $B\epsilon^2\to\infty$ 才能与二阶截断误差同时消失，还须控制估计偏差。共用随机数只在协方差为正时降低方差。离散采样路径可跳变，不能沿一条固定随机路径反传来替代对分布求导。用至少两个半径和同源空差分检查分辨率。分母区间含零时报告分子、分母及可能无界的比值集合，不报确定的反馈符号。
3. **复用、多步和高维能量。** 固定一份样本库跑 $K$ 步给出经验风险轨迹。若覆盖轨迹的域上每步梯度场误差统一至多 $\xi$，总体步为 $q$-Lipschitz，单侧终点误差至多 $\eta\|D\|\xi\sum_{j<K}q^j$，由同初值逐步比较得到。差商误差还要除以 $\epsilon$。单点无偏不保证这个一致界。用独立完整微调重复 $Z_1,Z_2$ 估向量能量，若同均值 $z$ 且独立，则 $\mathbb E\langle Z_1,Z_2\rangle=\|z\|^2$，而 $\mathbb E\|Z_1\|^2=\|z\|^2+\mathrm{tr}\,\mathrm{Cov}(Z_1)$。共享题目时仅在给定题目后谈独立，且 $z$ 仍可能有偏。保留带符号的交叉估计与区间，负估计表示证据不足，不能截为零后宣称没有响应。
4. **分开误差来源。** 固定回答后按题配对 bootstrap 只评估改变题目权重的波动。重新生成、重新微调和重新选方向各需独立重复。多方向、多窗口先指定主对比，其余报告同时区间或标为探索。交叉表恒等式对任何正样本均值都精确，但 $\mathbb E\log\widehat L\ne\log L$ 一般成立，稀有长路径会进一步放大波动。没有目标端尾部观测时，保留覆盖界中未知的一项。

<a id="audit"></a>

## 5 证明范围、文献对照与最小判别实验

### 5.1 证明与 Lean 4 核验状态

**核验口径** 按 [Lean 4 项目](lean4/lean-toolchain)指定的 4.37.1 版本分别编译下列 11 个模块，逐项检查 75 个已有声明的类型和公理依赖。所查声明仅依赖 `propext`、`Classical.choice`、`Quot.sound`。模块名对应下表链接，除 `PairAndRollout` 外命名空间均以 `Paper1Theory.` 开头。[库入口](lean4/Paper1Theory.lean)只导入部分模块。表中“已有”限于所列声明，“本文 Lean”指本节可直接核验的两个新矩阵引理，“解析”指正文给出的纸面论证。最后一列检验数学模型在 Qwen3 上的适用性。实验若与预测冲突，先检查所列假设。

| 结论                       | 精确证明范围                                                                                                                                                                                                                                                          | 关键假设与外推边界                                                                       | 最直接的检验                                                     |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| §1.1 生成与评分偏导        | 已有 [TeacherBasin](lean4/Paper1Theory/TeacherBasin.lean) 的 `frozen_derivative`、`online_derivative`、`score_identity`、`matched_jacobian`。支配积分、隐函数和换坐标为解析                                                                                           | 有限和或可交换求导，零点且 $H$ 可逆才有无须另选联络的解支导数                            | 实验一独立测两偏导之和与对角差分                                 |
| 定理 1 任意维有限复用      | 已有 [OuterMap](lean4/Paper1Theory/OuterMap.lean) 的 `recurrence_solution`、`outerMap_inv_form`、`outerMap_tendsto_limit` 及 [UnifiedBridge](lean4/Paper1Theory/UnifiedBridge.lean) 的一般矩阵 `block_factor`。本文 Lean 的 `native_det` 取 $D=I$。非线性块求导为解析 | 极限声明假设矩阵幂趋零。去掉左因子须 $I-P^S$ 可逆                                        | 实验一用分开测出的初值和来源响应预测整块差分                     |
| 定理 2 预条件与 §2.1 折叠  | 本文 Lean 的 `native_block`、`native_det`。增广状态、坐标变换与折叠非退化性为解析                                                                                                                                                                                     | 固定可逆 $D$ 足够做代数。真实 AdamW 的矩、衰减和调度另查，普通折叠需要控制量横截和二阶项 | 实验一换两个冻结 $D$，复核同一候选单位方向。只改预热不能验证折叠 |
| 命题 3 两库退化            | 已有 `UnifiedBridge` 的 `rank_one`、`reuse_ratio`、`unit_crossing`、`drift_factor`、`drift_bound`。最优支导数、谱和白化解构造为解析                                                                                                                                   | 两个固定条件律，或给定白化方程和扰动范数上界。该界不控制所有特征值                       | 实验一测多方向 $\Gamma v$ 的第二奇异值，显著超出噪声即可排除秩一 |
| 命题 4 实乘子              | 已有 [NonStationaryLR](lean4/Paper1Theory/NonStationaryLR.lean) 的 `signed_test`、`anti_odd`、`anti_even`、`first_boundary`、`first_flip`、`spectral_limit`、`origin_jacobian`、`example_block`。共同模态约化为解析                                                   | $h>0$、共同不变直线，首次反向失稳公式要求 $r<-1$。全空间可能先有别的失稳                 | 实验一仅对通过共线性检查的负模态预报不同 $S$ 的首次翻转          |
| §§2.2–2.3 复模态与非正规性 | 已有 [OPDThermodynamics](lean4/Paper1Theory/OPDThermodynamics.lean) 的 `T7_block`、`T7_blockWindow` 覆盖标量冻结曲率加特定旋转结构。一般共同复模态和两个矩阵反例为解析                                                                                                | 范数依赖度量，单步放大不识别谱半径                                                       | 实验二跟踪有符号投影、正交分量与多步距离是否先增后减             |
| §2.4 跨界保持，原 3.1      | 已有 [Bistability](lean4/Paper1Theory/Bistability.lean) 的 `three_roots_of_bistable`、`bistable_of_three_roots`、`warmup_threshold_gt`、`warmup_threshold_eq`、`warmup_never_crosses`。自回归约化和全局相线为解析                                                     | 特定三次流与指数预热解。真实预热路径未必横穿稳定流形                                     | 实验二在候选点两侧释放并用真实预热检查点复验                     |
| §2.4 低位回落，原 2.3–2.4  | 已有 `TeacherBasin` 的 `residual_survival`、`no_nearby_zero`、`risk_derivative`、`offline_unique`、`only_root`、`collapse`、`projection_descent`                                                                                                                      | 邻域结论要求整球割线界。全局例限 16 步共享概率模型、指定区间与步长                       | 实验二从多个高位初值释放，检查是否同向回落到同一输出邻域         |
| §2.4 暂态，原 3.8          | 已有 [Thm1LLM](lean4/Paper1Theory/Thm1LLM.lean) 的 `shock_limit`、`shock_lock`、`excitable_vs_bistable`。弱曲率二次例与一般收缩误差界为解析                                                                                                                           | 标量连续保序，或另有收缩界。恢复同一均值不能识别参数状态                                 | 实验二对比同一批问题的逐题输出距离和参数距离                     |
| 原 6.1 谱窗口              | 已有 [RiverValleyNTK](lean4/Paper1Theory/RiverValleyNTK.lean) 的 `continuum`、`source_formula` 与 [UnifiedTheory](lean4/Paper1Theory/UnifiedTheory.lean) 的 `spectral_window`、`mode_transport`、`unified_window`                                                     | 连续积分或有限几何频带，模态扰动另有限制。LLM 的有效核须独立估计                         | 实验三用早期固定库窗口预报保留窗口的降幅                         |
| 原 6.2、6.5 地板与曲率     | 已有 [DynamicAlpha](lean4/Paper1Theory/DynamicAlpha.lean) 的 `fixed_rate`、`fixed_curvature`、`floor_law`、`memory_split`、`training_tail`、`held_tail`                                                                                                               | 非负谱，留出多出不变正交能量。噪声平台可能产生相似形状                                   | 实验三比较已访问与永久留出固定库的相邻斜率变化                   |
| 原 6.3 谱序                | 已有 `DynamicAlpha.source_order`                                                                                                                                                                                                                                      | 同速率轴、归一化能量和所有二阶子式同序，不能直接比较两种学生的核                         | 实验三若同一学生有两组满足谱序的目标残差，盲测后窗次序，否则不判 |
| 原 6.4 速度变化            | 已有 `DynamicAlpha.rotating_rate` 以给定导数和内积恒等式为前提，代入时变对称核为解析                                                                                                                                                                                  | 固定读出和时钟，需独立测残差方向的核变化                                                 | 实验三在同库同残差上比较相邻核二次型与速度变化                   |
| 原 6.6 与命题 7            | 已有 `DynamicAlpha` 的 `online_split`、`routed_slope`、`routing_peak`、`crossed_split`。从割线到导数为解析                                                                                                                                                            | 正损失、正预算，等式是端点分解，无法独立识别因果                                         | 实验三用交叉表检验中段峰是否在固定库项消失                       |
| 原 5.4、5.5 轨迹风险       | 已有 [PairAndRollout](lean4/Paper1Theory/PairAndRollout.lean) 的 `chainKL`、`treeStep`、`treeCoverage`、`tailTransfer`、`censoredTransfer`、`exposure`、`trajectoryCertificate`。两步排序反例为解析                                                                   | 有限树、共同起始律、相应绝对连续性。轨迹证书还需截断密度比与尾项                         | 实验三同题比较按分子策略采样的累计 KL 和 token 均值排序          |
| 命题 5 方向商              | 本文解析。已有 `OPDThermodynamics.probeAmbiguity` 只证明同一向量响应可来自对称或反对称矩阵                                                                                                                                                                            | 分母远离零，$H$ 正定才有内积解释                                                         | 实验一独立测 $\mathcal K v-r_vv$ 的横向分量                      |
| 定理 6、推论 6.1 与 §4.5   | 本文解析，含非驻点递推、中心化、残差界和抽样误差。未形式化                                                                                                                                                                                                            | 固定 $K$、$C^3$、共同中心梯度。响应误差证书另需可信的收缩或曲率界                        | 实验一比较原始与中心化微调，用新库检验 $H_0z+\Gamma_0v$          |

**可复核的新增矩阵证明** 以下代码以 `G` 表示 $\Gamma$，沿用库中的 `block` 定义。$D$ 与 $H$ 的行列式可逆即足够。两个引理按原样通过 Lean 检查，未写入已有模块。它们允许任意实步长和自然数步数，未把可微性、正定性或动力学假设编码为矩阵恒等式。

```lean
import Paper1Theory.UnifiedBridge
open Matrix Paper1Theory.UnifiedBridge

variable {ι : Type} [Fintype ι] [DecidableEq ι]

theorem native_block (H G D : Matrix ι ι ℝ) (hu : IsUnit H.det)
    (du : IsUnit D.det) (η : ℝ) (S : ℕ) :
    let P := 1 - η • (D * H)
    1 - block P (D * G) η S = (1 - P ^ S) * (1 + H⁻¹ * G) := by
  intro P
  have u : IsUnit (D * H).det := by rw [det_mul]; exact du.mul hu
  have e : D * H + D * G = (D * H) * (1 + H⁻¹ * G) := by
    rw [mul_add, mul_one, ← Matrix.mul_assoc, Matrix.mul_assoc D H,
        mul_nonsing_inv H hu, mul_one]
  rw [block_factor (D * H) (D * G) u, e, Matrix.mul_assoc,
      ← Matrix.mul_assoc (D * H)⁻¹, nonsing_inv_mul _ u, one_mul]

theorem native_det (H G D : Matrix ι ι ℝ) (hu : IsUnit H.det)
    (du : IsUnit D.det) (η : ℝ) (S : ℕ) :
    let P := 1 - η • (D * H)
    (1 - block P (D * G) η S).det = (1 - P ^ S).det * (1 + H⁻¹ * G).det := by
  intro P
  rw [native_block H G D hu du, det_mul]

#print axioms native_block
#print axioms native_det
```

### 5.2 与五项相关工作的区别

比较以研究对象、已有结论和可区分的预测为准。下表不依据会议评审推断论文内容，也不主张隐函数求导、几何级数或对损失使用乘积法则本身具有优先权。

| 工作                                                                                                        | 已经回答的问题                                                                                                             | 本文进一步检验什么                                                                                                                 | 比较的限制                                                                                                    |
| ----------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| [Hong 等，Learning Dynamics of On-Policy Distillation，2611.08016](https://arxiv.org/abs/2611.08016)        | §3.2–3.4 研究教师信号如何改变学生输出、前缀访问如何影响后续表现，并直接检验离线准备。式 (5)–(6) 已区分条件变化与访问变化   | 相同上线规则下，冻结最优点的导数怎样决定有限复用的 $+1$ 条件？相邻初值释放后是否持续分离并各自返回？                               | 单步输出变化与多轮平衡回答不同问题。本文四格分解也不能独立证明多稳态                                          |
| [Perdomo 等，Performative Prediction，2002.06673](https://arxiv.org/abs/2002.06673)                         | 已定义策略诱导分布上的稳定解。定理 3.5、3.8 分别给出重复风险最小化和重复梯度下降在强凸、光滑、分布敏感度足够小时的收缩保证 | 对任意有限复用次数保留带符号的局部矩阵响应，区分单位乘子、振荡和非正规放大                                                         | 局部非退化临界点可能是鞍点。只有在诱导风险上确为最优时才符合其相应稳定解定义。本文没有一般全局收敛保证        |
| [Song 等，Scaling Laws for Collapse in Asynchronous GRPO，2607.01083v3](https://arxiv.org/abs/2607.01083v3) | 已研究带动作重要性比值的异步 GRPO 中崩塌与 $S\eta$ 的关系                                                                  | 无动作重要性加权的全词表 OPD，在共同实模态 $r<-1$ 时能否用独立估得的 $h,r$ 预报 $-1$ 边界？取 $r=0$ 时任意 $S$ 都允许 $0<\eta h<2$ | 异步滞后和同步复用的协议不同。同样的数量级也可来自同批噪声或有限位移，须测有符号乘子                          |
| [Ren 与 Sutherland，Learning Dynamics of LLM Finetuning，ICLR 2025](https://arxiv.org/abs/2407.10490)       | 从更新样本与观测样本之间的梯度相互作用分析微调后预测分布的变化，包括 SFT 和偏好优化                                        | 分别扰动评分参数和生成参数，再检验后者是否通过冻结训练改变下一轮的起点。实验一直接比较这两种导数                                   | 样本间的一阶影响可以很强而 $\Gamma=0$，例如固定训练来源。反过来，本文的总体局部导数也不解释每个样本的语义影响 |
| [Zhao 等，Semi-OPD，2610.11291](https://arxiv.org/abs/2610.11291)                                           | 初始学生生成一次，缓存教师评分，训练时重算当前学生对数概率。文中 17 个配对有 14 个报告优于在线 OPD，并考察初始输出重合度   | 在相同全词表损失与采样协议下，固定初始学生来源、固定教师来源和当前学生来源有何差异？切回同一在线规则后差异能保留多久？             | 固定来源仍有随学生变化的梯度。原文的采样目标、初始学生与生成预算不能直接移植为本文 Base 或 Inst 的因果效应    |

### 5.3 Qwen3 最小判别实验

**共同设计** 两个学生分别用 `Qwen3-1.7B-Base` 和 `Qwen3-1.7B`（Inst），教师统一为 `Qwen3-4B-Instruct-2507`。在各自谱系内做配对，不跨模型插值。下列数值是预先指定的实验设计，尚无本轮实验结果。以[现有检查点定义](../../../../research/studies/offline_fkl/basin_phase_portrait_probe.py)中的 B3、I3 为起点。B3 是 Base 教师库 FKL 预热 160 步、学习率分别为 $10^{-6}$ 和 $10^{-5}$ 的两个端点。I3 是 Inst 教师库和初始学生库 FKL 各预热 960 步的端点。I3 的有效 token 量可能不同，端点仅用来选方向。要归因于预热来源，另须匹配 token 预算。

预先划分训练题、选方向用的 64 道发现题、128 道从未训练的复核题。统一提示 ID、词表有效行、原生 RoPE、温度 1、top-p 1、关闭 top-k、双终止 ID 151643 与 151645、16,384 个生成位置及相同重复检测。以全词表 RKL、有效 token 均值为上线规则，另报 FKL。固定生成库评分时保留原始掩码。每个条件至少三组独立种子，组内配对。保存过滤前无填充的提示与回答 token ID、mask、可用的行为对数概率、生成权重版本、优化器状态和实际位移。保存每题分子与分母，按 §4.5 分开报告题目、再生成和训练种子的波动。主对比给出配对 95% 区间及各训练种子结果。三组种子只能粗估训练波动，跨零或分辨率不足时结论未定。

#### 实验一 分开改变生成者与评分者，检验有限步预测

**目标** 方向商能否预测真实向量响应，换一个固定预条件器是否仍指向同一局部解支？

1. 在两条弦上先扫 $\alpha=0,1/4,1/2,3/4,1$ 的对角场。对负转正的区间二分，用发现集选一个候选点并锁定。若没有可信变号，保留中点作局部测量，明确记录“未定位分界”。用弦方向和两个预先固定的正交方向，在复核题上以实测参数半径 $0.05,0.10$ 做 §4.1 的双侧交叉差分，另做同源空差分。报告 $a,b,r_v$、横向响应和对角差分闭合误差。
2. 从同一中心分别做原始和减去共同 $\widehat g_0$ 的冻结微调，$K=1,4,16$。分别取 $D=I$ 和由独立预校准批次估计后冻结的正对角 Adam 分母倒数，不带动量或衰减。各自在发现集用同一个非零参考梯度把步长调到相同的小位移，并核查冻结扰动是否衰减，随后锁定。设置两种对照，分别只扰动评分初值、同时扰动评分初值与生成者。用新的独立库估计 $H_0z+\Gamma_0v$。
3. **主检验**是在留出的 $K=16$ 比较单方向预测 $z=r_vv$ 与 §4.3 向量估计的残差。若冻结步尚未收缩到可忽略误差，用 $r_v(v-C_K(v))$ 预测中心化的有限步来源响应，避免把截断误差计入方向耦合。若标量残差显著高于空差分而向量预测可复现，否定该方向闭合。若两种 $D$ 的有限步响应不同，先检查 $C_K$ 的残留，不能直接否定定理 2。只有 $DHv\approx hv$、$\mathcal Kv\approx rv$ 均通过独立残差检查且 $r<-1$ 时，才在 $S=1,4,16$ 分别检验预测 $\eta_c$ 两侧的有符号乘子。无符合条件的模态就不作 $1/S$ 拟合。

#### 实验二 相邻初值在相同规则下释放

**目标** 区分跨界保持、共同回落和一次冲击后的恢复。实验一提供候选点，实验二独立检验它能否预测去向。

1. 从 $\alpha^\star$、$\alpha^\star\pm0.025$、$\alpha^\star\pm0.05$ 和两个端点出发，要求两侧均在弦内，否则缩小半径。另在中心做等长横向扰动。若实验一未定位分界，改用两个端点和中点检验回落，不把中点称为阈值。用同一组新初始化的 AdamW 状态，关闭权重衰减，固定学习率 $10^{-6}$、每批 64 题、每题一条、$S=1$。每步重采，连续 320 次更新。实际状态随训练演化，记录每步位移，不将其视为定理 2 的固定 $D$。
2. 初始及每个 outer 结束时在固定初始学生库和教师库读 RKL、FKL。另取同题固定前缀上两学生预测分布的平均 Jensen–Shannon 散度衡量输出距离，跟踪同侧跨种子距离。比较早窗 u1–40 与晚窗 u161–320，另报独立 Math5 原始分、严格分、累计 KL、重复和触顶。用最接近候选点两侧的真实预热检查点重复主对比，报告二者到弦的距离。
3. **主检验**为晚窗跨侧输出距离减同侧跨种子距离。若两个半径都保持超出种子波动的分离，且从 u320 两侧检查点分别向对侧移动间距的 5% 后，沿原规则再走 80 步各自返回原侧输出邻域，支持有限预算内的分界解释。若所有高位起点持续回落并接近低位对照，支持抹平。若早期损失突增后逐题输出也返回原先邻域，支持暂态恢复。若横向扰动改变结局，否定单坐标阈值。没有返回或未达平台时，不推断无限时间的根数。

#### 实验三 交叉评分定位斜率峰，复查轨迹风险

**目标** 检验在线曲线变陡是否由访问率变化解释，并确认按 token 排名是否保留到整条回答。

1. 复用实验二的轨迹，取 $t=20,40,80,160,320$ 个在线更新。各点在相同复核题上独立生成，每行回答交给全部五个评分者。对 RKL、FKL 分别建 $5\times5$ 表。用同一学生起点另跑固定初始学生库与固定教师库的相同 RKL 更新作为对照，其余训练设置不变。固定库分开记录已访问训练题与永久留出题，同时报告更新数、生成 token 数和训练 token 数。
2. 记四个相邻窗口的斜率为 $\alpha_1,\ldots,\alpha_4$。预先指定中段相对两端的对比 $C=(\alpha_2+\alpha_3-\alpha_1-\alpha_4)/2$。由命题 7，$C_{\rm on}=C_{\rm fixed}+C_{\rm route}$。**主检验**为 $C_{\rm on}>0$ 时，$C_{\rm route}$ 是否为正且固定库项未呈同向增量。若固定库项也升高，报告各自贡献。若换库项接近零而固定库项重现该峰，则否定仅靠前缀迁移的解释。没有在线峰就报告未复现。以双侧 95% 区间完全落入预设区间 $[-0.02,0.02]$ 判断斜率对比“接近零”，同时报告连续估计值。该容差只用于本设计，不能把不显著当作等效。
3. 对每个检查点从当前学生采样累计 RKL，从教师采样累计 FKL。各自比较每答累计量、总损失除以总有效 token 数、逐答先平均三种排名。交叉表中在学生前缀上评分的 FKL 只作条件诊断。若截断、覆盖缺口或缺失尾部不能控制，只报告共同视野内的风险。固定库谱序与核变化检验需要额外的核读数，最小实验不从这五个点反推完整谱。

三项实验的证据依次是局部向量预测能否复现、相同上线规则能否维持可重复的分离、在线斜率和路径风险是否支持同一解释。任何一步都允许得到未定结果。即使三项都符合预测，结论也限于所测的配对、训练规则和时间窗。
