# OPD 动力学与教师吸收｜中文讲解与文献对照

[英文专著 PDF（TeX 源）](theory_main.tex) · [LaTeX 入口](theory_main.tex) · [参考文献](references.bib) · [Lean 4 库入口](lean4/Paper1Theory.lean) · [学习率与复用](#lr-gap) · [Hong 等人对照](#hong) · [实验与探针](../reports/INDEX.md)

## 先看两个结局

学生写到哪里，教师就在哪里打分。今天学生多写了一类前缀，梯度就更偏向这类前缀。如果学完以后明天更容易再写出它，训练就在改变下一轮的课程。这种反馈既可能把学生带到教师附近，也可能让它反复练习一条容易走、却学不到关键能力的路。

**第一个结局是预热改变长期去向。** 想象学生只有一个旋钮，同时控制“能否走到某条推理分支”和“到那里后怎样答”。第 3 章让三个二元决策中的多数决定走哪一支。预热把旋钮推过中间的不稳定点，即使完全撤掉教师轨迹，学生也会自己走向高位。差一步或正好到分界，结局都不同。

**第二个结局是预热收益需要持续维持。** 第 2 章的 16-token 例子中，每条路径都有正概率。教师库上的最优点是 $49/64$。一旦恢复纯在线训练，学生每轮都往 $1/4$ 走。第 4 章让教师轨迹持续占一半，平衡点就升到 $53/80$。在这里撤锚并继续在线训练，它还会回到 $1/4$。只看到锚定期间的高分，还不能判定已越过分界。

| 想回答的问题                         | 读哪一章            | 最值得保存的量                               |
| ------------------------------------ | ------------------- | -------------------------------------------- |
| 换一批数据为什么会改变稳定性？       | 第 1 章，第 3 页起  | 采样响应、换源代价、复用步数与块内位移       |
| 教师附近有没有会把学生拉回来的区域？ | 第 2 章，第 15 页起 | 释放漂移、曲率、冻结内步的误差界             |
| 多长的预热能改变结局？               | 第 3 章，第 19 页起 | 中间根、双侧恢复、分支长度矩、停机梯度       |
| 预热后还要保留多少教师轨迹？         | 第 4 章，第 33 页起 | 实际梯度占比、撤锚路径、独立部署风险         |
| 同样初始 KL 为什么能学到的量不同？   | 第 5 章，第 37 页起 | 投影、梯度冲突、前缀缺口、全轨迹累计量       |
| 曲线变陡，是学快了还是换了题？       | 第 6 章，第 43 页起 | 同库斜率、交叉评分、训练与留出曲率、有效批数 |

第 49 页附录 A 汇总符号。第 50 页附录 B 属于 Paper 2。下文按章为定理、命题和引理统一编号。点击每个小标题中的页码可在支持页码跳转的阅读器中定位到原文。各章开头链接到源码，反引号内是可检索的声明名。绿色标注只覆盖所列声明的数学内容。标有“解析推导，待形式化”的部分有纸面证明，不能据此声称整个结论已通过 Lean。

## 第 1 章 从冻结前缀到反馈增益

![占有率反馈模型和 Qwen3 不同预热强度下的得分轨迹](figures/fig_01_feedback_phases.png)

> **案例 1 模型里的分界与实验里的分离。** 左图用两条响应曲线展示全局收缩和三根情形。三根情形的中间根排斥，那里 $\mathcal{G}>1$。只测一个点的增益不能判定全局有几个根。右图中，`Qwen3-1.7B-Base ← Qwen3-4B-Instruct-2507` 冷启动与强预热在在线 u640 的 Math5 24K 严格分分别为 0.93% 与 34.61%。弱预热 HQ666 从切换时的 16.38% 降至在线 u160 的 0.51%。图上的高低标记描述已观测时段，数学上的长期吸引性需要另作检验。

[设定](setup.tex) · [增益和换源](feedback.tex) · [稳定性](stability.tex) · [TeacherBasin](lean4/Paper1Theory/TeacherBasin.lean) · [OuterMap](lean4/Paper1Theory/OuterMap.lean) · [Stability](lean4/Paper1Theory/Stability.lean) · [UnifiedBridge](lean4/Paper1Theory/UnifiedBridge.lean)

### 1.1 更新时停止梯度，跨轮仍有反馈 定理 · 第 4 页（`theory_main.pdf#page=4`）

$F(x,y)$ 中 $x$ 负责采样，$y$ 接受梯度。二者相等时记 $G(x)=F(x,x)$。改变初始权重再重做整个训练操作，会同时改变条件损失和访问的前缀，所以 $J_G=H+\Gamma$。前者是固定库上学生对参数的响应，后者是各前缀梯度与访问概率导数的外积之和。若直接对总风险求导，还会多出损失乘采样得分的项。

在 $G(x)=0$ 的平衡点，冻结来源复用 $S$ 步时，初值扰动经 $P=I-\eta H$ 传播，每个内步还收到同一份来源扰动。展开得 $M_S=P^S-\eta\sum_{j=0}^{S-1}P^j\Gamma$。若冻结更新稳定，$S$ 趋大时极限为 $-H^{-1}\Gamma$。增加复用次数仍保留来源影响。

实验从同一检查点对同一方向做双侧扰动。只改评分权重估 $Hv$，只改生成权重并独立刷新估 $\Gamma v$。两臂统一温度、截断、停止规则和分母。复用随机批时内步参数泄露批次信息，总体雅可比不涵盖这种条件偏差。`TeacherBasin.online_derivative`、`score_identity` 与 `OuterMap.recurrence_solution`、`outerMap_inv_form`、`outerMap_tendsto_limit` 对应有限求和求导和矩阵递推。一般积分交换及整块非线性求导为解析推导，待形式化。

### 1.2 有限复用保留哪个分岔条件 定理 · 第 5 页（`theory_main.pdf#page=5`）

将前缀分成两组，组内分布固定。给第一组权重 $w$，冻住后优化得到 $\theta_w$。两组梯度之差 $c_w$ 表示冲突，$H_w^{-1}c_w$ 给出改变一单位权重将把最优点推向哪里。令 $W$ 为下一轮第一组的实际权重，$b_w$ 是其对数赔率的参数梯度。只有 $W(\theta_w)=w$ 时，以下量才是该自洽点的响应斜率。

$$
\mathcal{G}=w(1-w)b_w^\top H_w^{-1}c_w,\qquad
\frac{\det(I-M_S)}{\det(I-P^S)}=1-\mathcal{G}.
$$

$H_w$ 正定且 $\rho(P)<1$ 时，每个有限 $S\ge1$ 都在 $\mathcal{G}=1$ 出现特征值 $+1$。把两个分支的损失整体放大同一倍，$c_w$ 与 $H_w$ 同步放大，增益不变。实测先定分组和可辨识子空间，再解 $H_wv=c_w$，最后测 $b_w^\top v$。判断普通折叠还要查临界模态单重、二阶项非零和控制量横截。若要确认吸引支，还需检查其他模态的稳定性。动量或自适应分母需要增广状态。`UnifiedBridge.rank_one`、`block_factor`、`reuse_ratio`、`unit_crossing` 证明有限维行列式、块分解与单位乘子条件。Lean 使用 $H$ 可逆和 $\det(I-P^S)\ne0$。由谱半径推出非零、对最优点做隐函数求导仍是解析步骤。

### 1.3 用两个静态库排除一种在线解释 定理 · 第 5 页（`theory_main.pdf#page=5`）

$D(v,w)$ 是拿 $w$ 上学得的最优学生回到 $v$ 上评测，多付出的损失。令 $A=c^\top H^{-1}c$，则 $D(v,w)=\int_v^w(u-v)A(u)\,du$。若 $v<w$ 都自洽，沿同一光滑最优分支积分，再用 Cauchy–Schwarz 得

$$
[\ell(w)-\ell(v)]^2\le \bar{B}[D(v,w)+D(w,v)],\qquad
\bar{B}=\frac{1}{w-v}\int_v^w b_u^\top H_u^{-1}b_u\,du .
$$

这里 $\ell$ 表示对数赔率。换源代价度量冲突的大小，反馈还受到方向限制。若独立估出的灵敏度上界和代价仍装不下两端距离，应重新检查分组、组内漂移或最优分支连续性。把初始学生库与教师库的差换成自然停机与未停机两组的差，会破坏推理。

机器证明把区间切成小格，每格取一对经 $H^{-1/2}$ 变换的向量，再乘格宽的平方根。两个方向的代价相加后，格点离左右端点的距离之和恰好是 $w-v$。`UnifiedBridge.switch_bridge` 证明任意有限网格上的不等式，`bridge_limit`、`equilibrium_bridge` 在四个求和极限给定时得到上式。用微积分识别这些极限仍属解析推导。

### 1.4 组内分布也在变怎么办 命题 · 第 6 页（`theory_main.pdf#page=6`）

将额外导数写成 $E$。若 $\varepsilon=\|H^{-1/2}EH^{-1/2}\|_2<1$，把逆曲率换成 $(H+E)^{-1}$ 得到 $\mathcal{G}_E$。增益误差至多为 $w(1-w)\sqrt{A\,b^\top H^{-1}b}\,\varepsilon/(1-\varepsilon)$，可直接从 $z+Qz=x$ 推出。这里 $Q=H^{-1/2}EH^{-1/2}$，$x=H^{-1/2}c$。因 $\|z-x\|\le\varepsilon(\|x\|+\|z-x\|)$，移项便得到误差中的分式。若连续分支两端的 $\mathcal{G}-1$ 异号，且各自绝对值都超过误差上界，区间内始终满足范数条件，就能保证真实增益也穿过 1。未观测的正交方向仍可能把这个界放大。实验要报告剩余耦合的上界，单方向范数比无法替代它。`UnifiedBridge.drift_bound` 证明给定白化方程的扰动界，`drift_factor` 证明扰动行列式分解。白化解的构造与沿分支连续穿越的论证留在纸面。

### 1.5 保守步长能告诉我们多少 引理 · 第 6 页（`theory_main.pdf#page=6`）

在整块凸区域上，$\mu I\preceq H\preceq LI$ 且 $\|\Gamma\|\le\gamma<\mu$，可用 $0<\eta<2/(L+\gamma)$ 保证单步收缩。对 $H=hI$，加上正负两种同模反馈会分别收紧和放宽实际步长。同一曲率上界下，离线与在线这两个充分上限的比小于 2。实测若差一个数量级，还需检查状态漂移、裁剪、分母与噪声。`Stability.tightened_stability_bound`、`step_size_ratio_lt_two` 和 `counterexample_negative_feedback_widens_step` 覆盖标量界和例子，沿参数线段积分为解析推导。

在固定组内权重下，比较好分支每单位更新 $u_G>0$ 与坏分支 $u_B<0$。从 token 份额 $w_1$ 切到回答份额 $m>w_1$ 会把负漂移翻正，当且仅当 $w_1/(1-w_1)<-u_B/u_G<m/(1-m)$。真实逐回答归约还会改组内权重，需要独立一臂测量。

<a id="lr-gap"></a>

**为什么训练转到在线后常常要降学习率？** 先分清两个意思。离线的“稳态”指取样分布固定，方差的“稳态”指参数在许多次刷新后形成稳定的波动水平。离线也可能反复使用一批有偏差的样本。在线即使每次都算总体梯度，取样策略的变化也足以让系统失稳。下面先把两件事分开算，再加上离危险边界还有多远。

[英文推导](lr_gap.tex) · [NonStationaryLR 全部证明](lean4/Paper1Theory/NonStationaryLR.lean) · [Paper 2 的 Theorems 3–4](../../paper2-reuse-momentum-scheduling/README.md) · 只改第一块步长的图解（`theory_main.pdf#page=14`）

### 1.6 复用次数与稳定区间 定理 · 第 9 页（`theory_main.pdf#page=9`）

设这一轮从 $x$ 生成前缀，评分参数 $y$ 连续更新 $S$ 次。从一个平衡点看偏移量，设冻结梯度为 $F(x,y)=h(y-rx)$，$h>0$。这里 $h$ 是一个方向上的曲率，$r=-\Gamma/h$ 是冻结最优点对起点变化的响应。按 Paper 2 的记号 $\gamma=-\Gamma$。在 1.2 的一维二分支情形，$r$ 就是带符号的 $\mathcal{G}$。

这批数据想把学生拉到 $rx$。每步把相对该点的有符号偏移乘以 $a=1-\eta h$，刷新时相对于原点的乘子便是 $M_S=r+(1-r)a^S$。先看 $r<1$，只需解 $(-1-r)/(1-r)<a^S<1$。

| 反馈           | 严格稳定条件或保证                                                                           |
| -------------- | -------------------------------------------------------------------------------------------- |
| $0\le r<1$     | 任意 $S$ 都允许 $0<\eta h<2$。偶数次的上确界为 $2/h$，奇数次为 $[1+((1+r)/(1-r))^{1/S}]/h$。 |
| $-1<r<0$       | 同一奇偶公式仍成立，奇数次的上确界低于 $2/h$。两种奇偶都允许 $0<\eta h<1$。                  |
| $r=-1$         | 精确条件为 $0<a^S<1$。$\eta h=1$ 时乘子等于 $-1$。                                           |
| $r<-1$         | 正常从小步长增大时，首次失稳点由 1.7 给出。                                                  |
| $r=1$ 或 $r>1$ | 前者乘子恒为 1，后者要求 $1<a^S<(1+r)/(r-1)$。零附近都没有严格收缩区间。                     |

实验上用同一检查点、同一方向，在评分端和生成端分别做双侧微扰，判断 $r$ 的符号。还要看该方向是否近似不变。高维模态耦合或优化器动量明显时，单个投影不能代替完整稳定性检查。对应 `frozen_block`、`signed_test`、`benign`、`nonnegative`、`even_benign`、`odd_benign`、`edge_case`、`neutral`、`positive_excess`、`no_small_step`。

### 1.7 首次失稳何时按复用次数的倒数缩小 定理 · 第 9 页（`theory_main.pdf#page=9`）

强反相 $r<-1$ 的含义是，从原点右边稍微出发，冻结数据想把学生拉到左边更远的位置。当单步很小时，前几步还能停在中间。若每块都过度追逐冻结目标，偏移就会逐块反向放大。记 $q=(-1-r)/(1-r)\in(0,1)$，用同一个函数反解后面三种门槛。

$$
C_S(q)=\frac{1-q^{1/S}}{h},\qquad
\eta_c=C_S(q),\qquad
\lim_{S\to\infty}S\eta_c=\frac{1}{h}\log\frac{1-r}{-1-r}.
$$

对每个 $S\ge1$ 都有 $1-q\le hS C_S(q)\le-\log q$。把 $q^{1/S}$ 写成指数，再用 $e^x\ge1+x$，还得到一个随 $S$ 增大而趋于上界的下界 $(-\log q)q^{1/S}$。上下夹逼给出极限。这次碰到的是 **$-1$ 乘子**。1.2 的 $+1$ 条件仍然成立。

**“最大稳定步长”需要指定从哪一段取上确界。** 奇数次复用只有 $(0,\eta_c)$。偶数次还存在 $(2/h-\eta_c,2/h)$，内步会交替摆动。沿小步长向上扫时，首先撞到的仍是 $\eta_c$。稳定区间是开区间，等号不能算严格稳定。

1.5 的小于两倍只适用于同曲率上界、弱反馈的单步充分条件。精确标量模型下 $S=1$ 的在线上限是 $2/[h(1-r)]$，强反相时即使单步也能差两倍以上。比较同一 $h$ 下的冻结上限 $2/h$ 和在线首次上限，要相差至少 $K>2$ 倍，充要条件为 $(1-2/K)^S\le q$。例如 $S=16$ 时，十倍只要求 $q\ge0.8^{16}\approx0.02815$，即 $r\lesssim-1.058$。可先用独立估计的 $r$ 检查这个解释是否成立。

对应 `critical_range`、`root_range`、`anti_odd`、`anti_even`、`first_boundary`、`first_flip`、`cut_bounds`、`cut_limit`、`spectral_limit`、`gap_test`。

### 1.8 两个二元 token 就能实现强反相 命题 · 第 10 页（`theory_main.pdf#page=10`）

第一位取 $A=\pm1$，学生以 $\sigma(kx)$ 的概率采到正号。评分时第一位学生和教师的 logit 为 $ky$ 和 0，第二位学生和教师的 logit 为 $y$ 和 $-cA$。学生只有一个旋钮，第一位越倾向正号，第二位见到的教师就越想把旋钮往负方向拧。两个位置都枚举全部词表，两项 RKL 相加。

伯努利 RKL 对学生 logit $z$ 的导数是 $\sigma'(z)(z-t)$，$t$ 为教师 logit。保持第一位采样频率不动，求评分梯度得

$$
F(x,y)=k^2\sigma'(ky)y+\sigma'(y)\big[y+c(2\sigma(kx)-1)\big].
$$

原点有 $h=(k^2+1)/4$、$\Gamma=ck/8$。取 $k>0$ 且 $c>2(k^2+1)/k$ 就有 $r<-1$。例如 $k=1,c=6$ 时 $r=-3/2$，$S\eta_c\to2\log 5$。复用 16 步时 $h\eta_c\approx0.09570$，与冻结上限相差约 **20.90 倍**。这是可以逐项复算的模型值。路径全支撑，既没有动作重要性采样权重，也没有批噪声。排查实际不稳定时，去掉重要性权重之后仍需测前缀反馈。

`sigmoid_odds`、`bern_gradient`、`frozen_rkl`、`origin_jacobian`、`rkl_anti`、`binary_example` 从对数定义证明梯度和阈值。`example_block` 直接对这个非线性模型的整块更新求导，验证 1.6 的乘子。

### 1.9 批内复用为什么放大噪声 定理 · 第 10 页（`theory_main.pdf#page=10`）

先把反馈关掉，取 $r=0$。若每个新批的最优点都有一个随机偏移，复用同批相当于沿同一次抽样误差连走 $S$ 步。设各块偏移独立、中心化、方差为 $\nu$，且与入块状态独立。令 $u=a^S$，$|a|<1$。块末方差满足 $v_{n+1}=u^2v_n+(1-u)^2\nu$，长期趋于 $\nu(1-u)/(1+u)$。与每步重抽相比，倍率为

$$
R(S,a)=\frac{1+a}{1-a}\frac{1-a^S}{1+a^S}.
$$

固定 $S$ 让步长趋零，倍率趋于 $S$。固定 $0<a<1$ 让 $S$ 变大，倍率会饱和在 $(1+a)/(1-a)$。这两个实验回答不同问题。对正的 $a<1$，若能容忍的方差是 $t\nu$，$0<t<1$，精确上限为 $C_S((1-t)/(1+t))$。若 $t\ge1$，这个方差预算在该区间内自动满足。

每条梯度误差方差为 $\sigma_g^2$ 且批内独立时，$\nu=\sigma_g^2/(Bh^2)$。小预算 $t=V_{\max}/\nu\ll1$ 下，$\eta_{\mathrm{noise}}\sim 2BhV_{\max}/(\sigma_g^2S)$。可固定生成策略与更新次数，只比较反复用同一批和各步独立重抽，再看增大 $B$ 能否压低波动。对应 `stationary`、`variance_flow`、`noise_ratio`、`small_step_ratio`、`noise_budget`、`noise_cut`、`noise_scale`。Lean 从方差递推开始，抽样独立性需要另行核实。

### 1.10 一块之内何时越过安全阈值 引理 · 第 11 页（`theory_main.pdf#page=11`）

把危险方向上读到的量记为 $x_j$，上界为 $R$，剩余空间就是 $R-x_0$。只在到达边界前要求以下条件。若每步最多向外走 $D\eta$，则 $\eta<(R-x_0)/(DS)$ 保证这一块的所有内步都安全。若每步至少向外走 $d_0\eta>0$，则 $\eta\ge(R-x_0)/(d_0S)$ 保证最迟到第 $S$ 步就会触界。两边都能统一控制才有精确的量级结论。

取 $x_j=\|y_j-c\|$、$R=r_{\mathrm{basin}}$ 就得到球内保护界。仅测得步长范数大，无法断言在向外走。走出第 2 章证明的小球后也可能回到原点。要判定逃逸，可沿实测分界的法向记录带符号的位移，再确认下一次刷新是否改变了目标。对应 `safe_block`、`forced_exit`。

### 1.11 只改第一块就能改变最终去向 定理 · 第 11 页（`theory_main.pdf#page=11`）

令 $-1<r<0$，$0<a<1$。从 $-b$ 出发，设 $0<R<-rb$、$L>R$。每次刷新时若 $x<R$，本块的目标为 $rx$，否则为 $L$。整块保持选中的目标。原点附近始终收缩，但第一块结束的位置 $M_S(-b)$ 可能超过 $R$。精确门槛为

$$
\eta_{\mathrm{exit}}=C_S\left(\frac{-r-R/b}{1-r}\right).
$$

步长低于门槛时，若 $M_S\ge0$，状态就始终非正。若 $M_S<0$，第一次到右侧时离原点最远，错过阈值以后只会越来越近。步长达到门槛时，下一块会改追 $L$，此后在上侧收敛。等号也被上侧捕获。只保留线性规律、去掉阈值开关，同样的第一次过冲就会恢复。

**更强的对照是两组只在第一块取不同步长，之后完全一致。** 固定后续规则为阈下乘 $0\le m_0<1$、阈上按 $L+u_0(x-L)$ 更新，$0<u_0<1$。此时零点的真实吸引盆恰为 $(-\infty,R)$。固定确定性映射会保持自身的吸引盆。这里用一次不同的更新把状态推过后续规则的分界，因而可以严格讨论一次过冲造成的换盆。

第 14 页双轨迹图（`theory_main.pdf#page=14`）取 $h=b=L=1$、$r=-1/2$、$R=1/4$、$S=16$，门槛约为 $0.10594$。第一块用 $0.10$ 或 $0.11$，分别到达 $0.2220$ 与 $0.2675$。从第二块起都改用 $0.05$，前者趋于 0，后者趋于 1。若第一块加入等曲率、目标为零的教师梯度，$r$ 变成 $(1-\beta)r$。只要 $-(1-\beta)rb\le R$ 就能防止越界，本例取 $\beta\ge1/2$ 即可。实际锚定还应核对第 4 章的共享容量代价。

对应 `target_block`、`gate_range`、`gate_cut`、`no_escape`、`capture`、`reference_basin`、`pulse_selection`、`anchor_barrier`。例子明确设定了刷新时的阈值开关。真实模型是否有这样的分界，可以用首块短暂干预、恢复同一规则、检查两侧是否持久分离来检验。

### 1.12 三种限制哪一个先到 定理 · 第 12 页（`theory_main.pdf#page=12`）

**最便于比较的量是一块内走完了到冻结目标的几成。** 记这部分为 $d=1-(1-\eta h)^S$，另记 $p=1-r>0$。限定 $0<\eta h<1$，$d$ 随步长增加，由 0 走向 1。暂时不切换目标，加入方差为 $\nu$ 的独立目标偏移，块末更新为 $x_{n+1}=(1-pd)x_n+d\xi_n$。

| 问题                                  | 判据                                          | 哪个操作最有区分力                           |
| ------------------------------------- | --------------------------------------------- | -------------------------------------------- |
| 小扰动能否逐块衰减                    | $d<D_{\mathrm{spec}}=2/p$                     | 保持同一方向和曲率，测相邻两块的有符号响应   |
| 未切换过程的稳态方差是否至多为 $t\nu$ | 稳定时 $d\le D_{\mathrm{noise}}=2pt/(1+p^2t)$ | 改批量或改为每步重抽，检查波动是否按预测下降 |
| 无噪声时从 $-b$ 出发的第一块是否触界  | $d\ge D_{\mathrm{exit}}=(1+R/b)/p$            | 只改首块步长，比较恢复相同规则后的长期去向   |

稳态方差为 $\nu d/[p(2-pd)]$。当 $0<R<b$ 时，噪声和过冲两条阈值都小于谱阈值。只有落在 $(0,1)$ 的阈值 $D$ 才在这段步长里可达，反解都用 $C_S(1-D)$。**所以看到 $1/S$ 缩放，单凭斜率区分不了成因。**

两条更早的阈值可以直接排顺序。$D_{\mathrm{exit}}\le D_{\mathrm{noise}}$ 当且仅当 $t\ge (b+R)/[p^2(b-R)]$。沿用 1.11 的数字，分界是 $20/27$。保持允许方差不动，加大批量会降低 $\nu$、提高 $t$。当过冲先发生，继续加大批量无法移动无噪声越界线。这时缩短复用、降低首块步长或暂时锚定才直接改变越界条件。

对应 `response_coordinate`、`joint_stability`、`joint_variance`、`joint_flow`、`joint_noise`、`joint_exit`、`which_first`、`coordinate_cut`。这里比较的是三个观测目标。要把多次刷新都安全写成概率保证，还要说明波动尾部。

### 1.13 有限时间内每次刷新都安全 命题 · 第 13 页（`theory_main.pdf#page=13`）

设只关心接下来 $N$ 个块末。每次危险坐标 $X_n$ 的中心满足 $|\mu_n|\le A$，偏差尾部满足 $\Pr(|X_n-\mu_n|\ge z)\le2\exp(-z^2/(2v))$，$z>0$。给每一轮分配 $\delta/N$ 的失败概率，再用并集界。只要 $A+\sqrt{2v\log(2N/\delta)}\le R$，就以至少 $1-\delta$ 的概率保证所有这些块末都在 $(-R,R)$。跨轮可以相关。

若另有依据给出 $A=DS\eta$、$v=KS\eta/B$，并给漂移留出 $\tau R$、给随机波动留出其余距离，$0<\tau<1$，一个充分条件是

$$
\eta\le\min\left\{\frac{\tau R}{DS},\ \frac{(1-\tau)^2R^2B}{2KS\log(2N/\delta)}\right\}.
$$

固定其他常数，$(B,S)$ 从 $(64,1)$ 变成 $(256,16)$，两项分别缩为原来的 $1/16$ 和 $1/4$。若初始两项的比为 $1.6\mathbin{:}1$，较小者从噪声项切到漂移项，整体恰好缩至 $1/10$。这是条件算例。换了损失、优化器或起点就要重新估常数。实际使用时还要满足建立尾界所需的曲率限制。对应 `tail_radius`、`boundary_guard`、`split_budget`，Lean 处理给定尾界的有限带权概率空间。块内每步安全看 1.10，只关心一个终点且只知道二阶矩看 6.7。

### 怎样读历史实验中的十倍差异

- [Base 的干预复盘](../reports/2026-12-20-历史抹平盆地干预实验全面复盘.md)中，教师轨迹 Full-FKL 预热用 B64、S1，弱预热为 `1e-6 × 160`，强预热为 `1e-5 × 960`。接下来统一用在线 Full-RKL、B256、S16、`1e-6`，训练上限 16K。对齐在线 u160，冷启动、弱预热、强预热的 Math5 24K 严格分分别是 5.20%、0.51%、32.52%。起点改变足以影响后续成绩，尚不能把十倍配置差解释为同一曲率下测出的临界学习率比。
- [Inst 检查点数据](../reports/thm1_math5.json)的 `checkpoints[].macro` 中，RKL `1e-5` 在 u32 的重复停止率为 94.95%，严格分 2.49%。到 u80 变为 15.15% 和 44.36%，到 u160 为 17.84% 和 44.67%。`1e-6` 在 u32 的两项读数为 0.395% 和 45.08%。S16 下 u32 只过了两次刷新。后续恢复使暂态过冲值得检验。重复停止、触顶和正常停机是不同事件，单次重复率峰值不能证明穿过了不可逆分界。
- 最有区分力的实验是在同一检查点估计 $h,\Gamma$，先比较相同 $d$ 下不同 $S$ 的响应，再改变 $B$ 或批内重抽方式，最后只干预首块并恢复共同规则。若实际优化器带动量，还要同时对齐或记录其状态。

## 第 2 章 教师附近的吸引盆如何存在和消失

[本章正文](basin.tex) · [预热入球](entry.tex) · [TeacherBasin](lean4/Paper1Theory/TeacherBasin.lean) · [BasinEntry](lean4/Paper1Theory/BasinEntry.lean)

### 2.1 完全匹配时，为什么有一个共同中心 定理 · 第 15 页（`theory_main.pdf#page=15`）

假设每个相关前缀都能匹配教师。在点 $c$ 每个条件 KL 都达到零，每个参数梯度也为零。无论从哪个库取平均，$F(x,c)=0$，因而 $\Gamma(c)=0$。还需在可辨识方向有 $\mu I\preceq H(c)\preceq MI$，否则多组参数可以给出同一输出，无法保证回到指定参数点。

令 $\mathcal{R}(R,b,K)=Rb/(b+2KR)$。它确保半径 $r\le R$ 且 $Kr\le b/2$，把一半恢复力留给非线性误差。离散时取 $0<\eta<2/M$，$q_\eta=\max(|1-\eta\mu|,|1-\eta M|)$，$b_\eta=(1-q_\eta)/\eta$。

| 演化            | 可保证半径                           | 回到中心的速度                            |
| --------------- | ------------------------------------ | ----------------------------------------- |
| 连续流          | $\mathcal{R}(R,\mu,L_H+L_\Gamma)$    | 开球内距离至多乘 $e^{-\mu t/2}$           |
| 每步刷新        | $\mathcal{R}(R,b_\eta,L_H+L_\Gamma)$ | 每步乘数至多 $q_\eta+\eta(L_H+L_\Gamma)r$ |
| 每轮复用 $S$ 步 | $\mathcal{R}(R,b_\eta,L_B)$          | 每轮乘数至多 $(q_\eta+\eta L_Br)^S$       |

最后一行需要同时改变采样参数和学习参数时冻结 Hessian 的联合控制。每个内步都固定同一个中心，才让半径与 $S$ 无关。只在 $x=y$ 上测曲率无法代入 $L_B$。对应 `matched_gradient`、`matched_jacobian`、`radius_spec`、`teacher_flow`、`teacher_step`、`teacher_blocks`、`reuse_by_continuity`。

### 2.2 可实现也不能省略步长条件 命题 · 第 16 页（`theory_main.pdf#page=16`）

伯努利目标取 $1/2$，概率坐标中心的 Hessian 是 4。取临界步长 $1/2$，误差乘子 $1-1/[2x(1-x)]$ 的绝对值始终至少为 1。非中心起点即使每一步都留在合法概率区，也无法收敛到中心。实验要标明参数化，概率坐标的阈值不能移植到 logit。对应 `boundary_step`、`boundary_no_return`。

### 2.3 无法完全匹配时，怎样保证附近还有一个吸引点 定理 · 第 16 页（`theory_main.pdf#page=16`）

离线最优只要求残余梯度加权和为零。上线换权重后留下 $b=G(c)$，决定第一步往哪里走。$\Gamma$ 参与决定扰动怎样传播。两个固定等权分支分别要求 $1/4,3/4$，共享学生在 $1/2$ 左右受力抵消，虽然无法同时匹配，$b$ 与 $\Gamma$ 仍可同为零。

在半径 $r$ 内，如果任意两点的梯度差与线性预测 $A(x-y)$ 的误差最多为 $\delta\|x-y\|$，并且 $\delta<\mu$、$\|b\|<(\mu-\delta)r$、$0<\eta\le2/(M+\mu)$，则唯一在线零点满足 $\|z-c\|\le\|b\|/(\mu-\delta)$。复用还需每个冻结场都有统一割线误差 $a$ 且 $\delta+2a<\mu$，保证球改以 $z$ 为中心，半径缩到 $r-\|z-c\|$。反过来，$\|b\|>(\|A\|+\delta)r$ 能排除球内零点。两道界之间保留未定区。

预热用 FKL 而上线用 RKL 时，一阶驻点条件可能已经改变，应在上线损失下重算。对应 `residual_bounds`、`curvature_change`、`residual_survival`、`residual_blocks`、`no_nearby_zero`。

### 2.4 16 个二元 token 怎样摧毁高位吸引点 定理 · 第 17 页（`theory_main.pdf#page=17`）

教师首位报 1 的概率是 $15/16$，以后 15 位随首位分别报 $193/240$ 或 $1/240$。学生在全部位置共用一个概率。冻结首位成功率 $w$ 时最优概率为 $m(w)=1/16+3w/4$。离线代入教师权重得到 $49/64$，在线自洽方程 $x=m(x)$ 仅剩 $1/4$。

用普通概率梯度下降、步长 $1/32$，在 $[1/16,15/16]$ 内任意有限复用块到低点的距离至多乘 $31/32$，从离线最优释放后严格下降。路径全支撑、固定长度、全词表 FKL，仍会发生这种回落。实验应从不同高位检查点释放，并确认以后采用相同训练规则。对应 `offline_unique`、`projection_facts`、`only_root`、`collapse`、`projection_descent`。

### 2.5 什么证据能区分单稳与双稳 命题 · 第 17 页（`theory_main.pdf#page=17`）

一维连续保序自映射若固定 $z$，所有内部起点趋向它，当且仅当左边各点向右走，右边各点向左走。只要有一点反向或停住，保序性就阻止它越回来。两个严格吸引点之间还应有中间固定点。实测需要两侧受扰后返回、越界后改投另一侧，并检查同一投影值是否会因优化器历史不同而变号。有限时间平台无法独立证明双稳。对应 `attracts_iff`、`intervening_root`。

### 2.6 把吸引半径换成保守预热预算 引理 · 第 17 页（`theory_main.pdf#page=17`）

离线第 $K$ 步到离线最优的距离若至多 $\rho_F^K R_F+b_F$，两阶段中心相距 $\Delta$，只需使 $\rho_F^K R_F\le r-b_F-\Delta$。右边要有正余量。已经进球取零步，否则取对数再向上取整。在线收缩后，可用评价风险的 Lipschitz 常数换算达标步数。冷启动若在球外，这套界没有给它时间保证。两个充分步数之差也不能当作节省的真实算力。对应 `BasinEntry.offline_entry_and_contraction`、`nRho_sufficient`、`unified_step_savings_bound`，外部风险换算为解析推导。

<a id="routing"></a>

## 第 3 章 共享路由、长度和跨界

![Möbius 长度放大改写根数与真实 Qwen3 Math5 权重压缩](figures/fig_03_mobius_length_and_folds.png)

> **核心案例（Worked Case 2）**：左图展示同一多数门模型（$a=0.58, r=0.98$）仅改长度比 $\kappa$：`seq-mean`（$\kappa=1$）全局单稳唯一高根；`token-mean`（$\kappa=8$）凭空长出三个根（双稳态）；极端 $\kappa=32$ 时高根彻底消失（低位单稳，再长预热也救不回）。右图为 49,280 条真实 Math5 回答标定：`Base Cold u640` 在 $\kappa=40.2\times$ 下停机 token 份额被压碎至 `0.023%`，而 `Inst u32` 保留 `1.35%` 并自恢复到 `48.3%`。

[路由模型](routing.tex) · [长度相图](length.tex) · [停机](stopping.tex) · [自由门](exposure.tex) · [Bistability](lean4/Paper1Theory/Bistability.lean) · [Thm1Extensions](lean4/Paper1Theory/Thm1Extensions.lean) · [Thm1LLM](lean4/Paper1Theory/Thm1LLM.lean) · [Stopping](lean4/Paper1Theory/Stopping.lean) · [StrictCompletion](lean4/Paper1Theory/StrictCompletion.lean) · [UnifiedBridge](lean4/Paper1Theory/UnifiedBridge.lean)

### 3.1 三取二路由怎样形成两种长期行为 定理 · 第 19 页（`theory_main.pdf#page=19`）

前三次决策至少两次成功才进好分支，访问率 $m(x)=3x^2-2x^3$。教师前三步成功率 $b$，随后 $K$ 步在两支分别报 $r,c$。学生所有位置共享 $x$。在伯努利 Fisher 度量下，固定权重 $w$ 的 FKL 速度是 $a+dw-x$，其中 $a=(3b+Kc)/(K+3)$、$d=K(r-c)/(K+3)$。求完梯度再令 $w=m(x)$，得到三次漂移 $f$。

出现两稳一斥要求 $d>2/3$，且局部极小值小于零、局部极大值大于零。原因是中间斜率要先转正，然后两次转折都必须跨过横轴。若三个根为 $x_-<x_c<x_+$，在 $x_0<x_c$ 时预热目标 $z$ 必须高于 $x_c$，而且时间严格超过 $\log[(z-x_0)/(z-x_c)]$。例如 $b=0.9,r=0.95,c=0.05,K=60$ 时分界约 $0.4314$。保持前三个数不变，最小整数后缀长度是 33，单看峰值斜率却在 9 就已越线。

实验可以从中根附近选两个几乎相同的初始化，再让它们遵循同一个后续规则。`Bistability.three_roots_of_bistable`、`bistable_of_three_roots`、`warmup_threshold_gt`、`warmup_threshold_eq`、`warmup_never_crosses` 覆盖根数与严格跨越。自回归约化和完整连续相线论证为解析推导。

### 3.2 离线用 FKL、上线用 RKL 时分界要重算 引理 · 第 20 页（`theory_main.pdf#page=20`）

反向 KL 的冻结最优在对数赔率上取平均。设 $z=\ell(x)$，则速度为 $a_R+d_Rm(\sigma(z))-z$，导数为 $6d_Rx^2(1-x)^2-1$。峰值转正要求 $d_R>8/3$，再查两个极值异号。这里 $d_R$ 用目标的对数赔率差。沿用上例参数，中根概率约为 $0.4762$，高于 FKL 的中根。实验要用上线规则定边界，再沿离线解求到达时间。`Bistability.hasDerivAt_F_R`、`rkl_deriv_nonpos_of_le_eight_thirds` 覆盖导数和阈值一侧，完整 RKL 根数及跨损失切换为解析推导，待形式化。

### 3.3 增益超过 1 还缺什么 定理 · 第 23 页（`theory_main.pdf#page=23`）

对任意可微非降门，最优响应 $a+dm(x)$ 的最小 Lipschitz 常数是 $d\max m'$。小于 1 时全域收缩。大于 1 只保证漂移有上升段。若要求连续 $L$ 次都成功，$m=x^L$，漂移是凸的，在严格向内的两个端点之间只有一个根，尽管 $dL$ 可以很大。评估真实门要扫描整条有符号漂移曲线。对应 `Thm1Extensions.sharp_gain`、`gain_iff_rise`、`power_no_three`、`power_two_iff`。

### 3.4 怎样把一维结论提升到多个共享特征 定理 · 第 24 页（`theory_main.pdf#page=24`）

设 $T_i(x)=a_i+\sum_j D_{ij}m_j(x_j)$，各系数非负且映射留在单位立方体。冻结复用相当于在旧点和 $T(x)$ 间插值，后者权重为 $1-(1-\eta)^S$。对 $0<\eta\le1$，保序性与固定点都保留。找到 $T(u)\le u<v\le T(v)$ 就有两个不相交的不变盒。盒内唯一性可由加权行和严格小于 1 保证。缺少唯一性时，两坐标交换就能在盒内循环。

从低盒向逐坐标高于 $v$ 的目标预热，对每个未过线坐标求首次达到 $v_i$ 的步数，取最大值。这里进入闭盒允许等号，应向上取整。实验先查共享特征间影响是否同号，再用盒边的漂移余量约束允许的步误差。对应 `reuse_formula`、`reuse_traps`、`reuse_corners`、`weighted_unique`、`warmup_iff`、`swap_cycle`、`robust_traps`。

### 3.5 递归多数门和最少预热步数 定理 · 第 25 页（`theory_main.pdf#page=25`）

递归 $h$ 层的中心导数为 $(3/2)^h$。各行和同为 $d$，偏置居中时，$d\le(2/3)^h$ 使全立方体都趋向中心。严格超过后，对角线上出现两个吸引点和一个排斥点，两个外根在整个空间中也局部稳定。对角线外仍可有其他根。若计入 $3^h$ 个路由位置，后缀长度 $K$ 固定时目标差需大于 $(2/3)^h+2^h/K$，深度带来的稀释可能抵消放大。

沿对角线从 $x_0<x_c=1/2$ 向 $z>x_c$ 以 $0<\eta_{\mathrm{off}}<1$ 预热，最少步数为

$$
K^\star=1+\left\lfloor\frac{\log[(z-x_c)/(z-x_0)]}{\log(1-\eta_{\mathrm{off}})}\right\rfloor .
$$

正好等于分界会留在那里，因此这里取下整再加一。实验比较 $K^\star-1$ 与 $K^\star$ 时，还要计入阈值估计误差。对应 `majority_peak`、`majority_lift`、`consensus_switch`、`equal_weight_threshold`，嵌套盒推出 Lyapunov 稳定为解析推导。

### 3.6 为什么换一种归约就会多出两个根 定理 · 第 26 页（`theory_main.pdf#page=26`）

把每条回答的平均梯度乘以 $L^\alpha$ 再归一化。$\alpha=0$ 是逐回答等权，$\alpha=1$ 是逐 token 等权。坏支和好支的条件长度矩之比为 $\gamma_\alpha$，则好支训练份额等于 $m/[m+\gamma_\alpha(1-m)]$。当两支长度固定，$\gamma_\alpha=\kappa^\alpha$。例如两支回答数相同但坏支长八倍，好支只占 $1/9$ 的 token。随机长度下要先求条件矩，再做比值。

![相同有效目标下两种 KL 的长度分岔图](figures/opd-loss-folds.png)

两支有效目标固定在 $0.58,0.98$，路由沿用三取二。逐回答 FKL 的压缩常数是 $0.6$。固定权重求出最优概率 $x_D(w)$，再反求产生这个均衡所需的 $\log\gamma=\ell(m(x_D(w)))-\ell(w)$。一条水平线与曲线交三次就产生两稳一斥。折点由该式的导数为零定位。

| 损失 | 两种吸引点并存的 $\gamma$ 区间，端点取近似值 | $\gamma=8$ 的根        | $\gamma=32$ 的根       |
| ---- | -------------------------------------------- | ---------------------- | ---------------------- |
| FKL  | $(7.045,11.262)$                             | 0.7144、0.8779、0.9734 | 0.6020                 |
| RKL  | $(19.428,53.576)$                            | 0.9793                 | 0.6382、0.9026、0.9761 |

这两段互斥区间针对上述固定目标，换目标后需重新求折点。跨过第二个折点只剩低根，此时延长预热不能维持高位。真实训练先测分组后条件目标是否随归约改变。`Thm1LLM.seq_global`、`warp_signs`、`warp_bistable_cert` 和 `switch_iff` 覆盖指定 FKL 实例与给定三根后的切换。完整双损失相图为**解析推导，待形式化**。

### 3.7 如何在稳定约束下选长度指数 命题 · 第 27 页（`theory_main.pdf#page=27`）

两支样本数固定、平均梯度独立无偏、协方差迹为 $V_G,V_B$，均值差平方为 $C$。以固定 token 梯度为目标，权重 $w$ 的误差为 $C(w-w_1)^2+V_Gw^2+V_B(1-w)^2$。第一项是改变目标付出的代价，后两项是采样方差。无约束最优权重为 $(Cw_1+V_B)/(C+V_G+V_B)$，分母要为正。

若想从低位也能回到唯一高根，取首折点 $\gamma_-$，要求 $\alpha\log\kappa\le\log\gamma_- -\delta$。当 $\kappa>1$ 且可行区非空时，将无约束权重截到 $[w_{\bar{\alpha}},m]$，其中 $\bar{\alpha}$ 是允许的最大指数且不超过 1。反解得 $\alpha^*=[\ell(m)-\ell(w^*)]/\log\kappa$。用独立批检验偏差、方差和低位漂移。若同一检查点的组内方向随长度系统变化，重新估计倾斜协方差。`Thm1LLM.weighted_share` 覆盖固定长度份额。

令 $Q=C+V_G+V_B$。任意可行权重相对于最优值的额外误差至少为 $Q(w-w^*)^2$。因此选错权重的代价有可算的下界。`UnifiedBridge.risk_gap`、`clip_spec`、`projected_optimum` 证明配方与截断，`mass_interior`、`mass_order`、`mass_inverse`、`length_optimum` 证明反解、可行性和唯一最优性。独立无偏假设下的误差建模和折点裕量选择仍是解析步骤。

### 3.8 一次暴跌也可能是暂态 命题 · 第 27 页（`theory_main.pdf#page=27`）

让每步受到递减冲击 $b\mu^n$，$0\le\mu<1$，并把负值截到零。连续保序响应若只有一个根，轨道的上下极限都要落在它上面。若有低位屏障 $T(u)\le u$，跌进去后单靠负冲击衰减无法出来。实验要跟踪冲击消退后的变化，并测试同一控制量下的回程。对应 `shock_lock`、`shock_limit`、`excitable_vs_bistable`。

<a id="stopping"></a>

### 3.9 停机信号与严格分必须分别测量 命题 · 第 28 页（`theory_main.pdf#page=28`）

给所有终止 token 的 logit 加同一偏置，学生停机总概率为 $s$，教师为 $t$，终止组与继续组内部 RKL 之差为 $\Delta$。两种负梯度分别为 $t-s$ 和 $s(1-s)[\ell(t)-\ell(s)-\Delta]$。固定 $0<t<1$ 和组内分布，令 $s\to0$，前者趋于 $t$，后者趋于零。即使只分停和不停两个动作也有这个差异，此时 $\Delta=0$。共享参数会把其他前缀更新传过来，真实停机率还取决于能否到达这个位置。

严格分等于原始判对率减去答对却没有自然停机的比例。按相同问题和数据集权重，[Math5 记录](../reports/thm1_math5.json)中 Base 冷暖两臂在线第 320 步严格分为 0.7506% 和 33.4756%，差值的 84.46% 来自答对未停减少。这个算术占比不等于停机梯度的因果贡献。实验可分别干预二元偏置、组内选择和正文梯度。对应 `Stopping.kl_grouping_identity`、`hasDerivAt_eos_fkl`、`hasDerivAt_eos_rkl`、`rkl_stop_deriv_tendsto` 和 `StrictCompletion.strict_eq_raw_sub_unfinished_prob`。

### 3.10 独立前缀的学习时钟 引理 · 第 30 页（`theory_main.pdf#page=30`）

让每个前缀拥有独立条件分布，用未按访问率加权的乘积 Fisher 度量。累计访问 $\tau=\int\mu_t\,dt$ 决定学习量。FKL 使概率差乘 $e^{-\tau}$，RKL 使相对教师的对数赔率差乘同样因子。有限树、全支撑、持续访问下每个前缀最终都会学会。若度量本身也按访问率加权，逆度量会抵消这一因子。应同时记录访问量与参数共享方式。**解析推导，待形式化**。

### 3.11 罕见分支并不必然需要指数时间 引理 · 第 31 页（`theory_main.pdf#page=31`）

连续通过 $D$ 个门才能见到目标。每个学生门固定为 $a$，教师门固定为 $b>a$，达到同样末端误差所需时间比为 $(b/a)^D$。若每道门都能独立训练且教师总是继续，前面门一学会就提高后门曝光。此时末端误差减半的时间至多 $\log 2+D(1-a)$。教师本身也很少走到终点时没有这个线性保证。可比较锁住门、放开门和共享参数三个对照。**解析推导，待形式化**。

## 第 4 章 预热之后怎样留住收益

![不可实现教师吸引盆破坏与 β-锚定甜点窗口](figures/fig_02_teacher_basin_and_anchor.png)

> **核心案例（Worked Case 3）**：左图为 Lean 4 验证的 16-token 不可实现反例——从离线最优点 $c=49/64$ 切回纯在线 OPD（$\beta=0$）后严格单调滑回 $1/4$；持续混入教师轨迹则把平衡点沿 $z(\beta)=\frac{4+45\beta}{16(1+3\beta)}$ 平滑拉回（$\beta=0.50$ 走完 80% 距离）。右图展示共享容量部署税与安全甜点窗口 $(\beta_{\min},\beta_{\max})=(1/5,1/3)$（最优 $\beta^\star=5/21$），直观解释为何历史 50/50 混合（`TM`）在 `Polaris`（`-6.07 pp`）和 `Inst`（`-2.21 pp`）上伤及部署表现。

[锚定正文](anchor.tex) · [TeacherAnchor](lean4/Paper1Theory/TeacherAnchor.lean)

### 4.1 同时压低释放漂移和反馈 定理 · 第 33 页（`theory_main.pdf#page=33`）

固定教师库梯度在 $c$ 为零。混入比例 $\beta$ 后，原在线偏差和来源导数都乘 $1-\beta$，冻结曲率则变成两端曲率的加权平均。故平衡点与增益仍需重算。若拼接后按 token 求平均，真正的 $\beta$ 是教师有效 token 占比。

设在线端、教师端的最低曲率与割线误差分别为 $(\mu,e)$、$(\nu,d)$。想保护半径 $r$ 时，用 $D_0=\|b\|-(\mu-e)r$ 衡量在线端还差多少恢复力，用 $P_T=(\nu-d)r>0$ 衡量教师端能提供多少。充分检验的临界值为

$$
\beta_{\mathrm{crit}}(r)=\frac{[D_0]_+}{[D_0]_++P_T}.
$$

$D_0<0$ 时纯在线已足够，等于零时任意正比例可行，大于零时必须严格越过该界才通过检验。另查混合步长与复用的附加裕量 $\delta_\beta+2a_\beta<\mu_\beta$。实测先分别估计两端，再用混合步验证。对应 `bias_norm`、`feedback_scale`、`anchored_jacobian`、`margin_iff`、`anchor_survival`、`anchor_reuse`、`token_mean`。

### 4.2 只在快出界时触发 命题 · 第 34 页（`theory_main.pdf#page=34`）

从同一点试算在线步和教师步，到中心的距离为 $s,t$。若 $t<r$，取 $\beta\ge[s-r]_+/([s-r]_++r-t)$，由三角不等式就能保证下一步还在球内。教师步越深入，需要补的越少。这个下界针对距离上界，真实方向抵消时可能更省。每一步都符合条件可以保住区域，但不能推出收敛到某个点。若只用停机率做代理或 AdamW 混合不再是步的凸组合，需要重新校验。对应 `guard_iff`、`guarded_path`、`moving_weight`。

### 4.3 常量混合、周期交替和撤锚 定理 · 第 34 页（`theory_main.pdf#page=34`）

把第 2 章的两个伯努利梯度分子加权，分母仍是 $x(1-x)$。解出 $z(\beta)=(4+45\beta)/[16(1+3\beta)]$，离教师投影的距离是 $(33/64)(1-\beta)/(1+3\beta)$。当 $\beta=1/2$，已走完从低点到投影距离的五分之四。

在 $[1/4,49/64]$ 上每一步都是严格保序收缩。先走若干在线步再走若干教师步，周期起点收敛到唯一的 $p$，周期低点为 $q$，有 $1/4<q<p<49/64$。即使一比一交替，每个周期的高点也不同于常量一半混合的平衡点。撤锚后继续在线训练会从下一步起回落，冻结部署则没有更新。比较算法要对齐周期相位与 token 总预算，同时记录撤锚后的路径。对应 `model_formula`、`model_attracts`、`periodic_attractor`、`sawtooth`、`equal_duty_not_equal`、`phase_convergence`、`release`。

### 4.4 教师保留与部署风险的共同窗口 定理 · 第 35 页（`theory_main.pdf#page=35`）

在线自洽点到教师最优点的距离为 $D$。在仿射响应模型中，反馈系数 $\rho<1$，名义比例 $\beta$ 对应位移比例 $t=\beta/[1-(1-\beta)\rho]$。部署输出沿方向 $v_o$ 移动，记 $k=\|v_o\|^2$，$a$ 为该方向与待修正误差的内积。部署平方风险变化为 $kt^2-2at$。即使初始方向有利，走太远也能让风险上升。

对 $D,k>0$，要求距教师小于 $r$、风险增加小于 $\tau\ge0$，先计算 $t_-=\max(0,1-r/D)$ 和 $t_+=\min(1,(a+\sqrt{a^2+k\tau})/k)$。用 $\beta(t)=(1-\rho)t/(1-\rho t)$ 反解，得到 $\beta_{\min}=\beta(t_-)<\beta<\beta(t_+)=\beta_{\max}$。若 $t_-\ge t_+$，模型内没有这样的内点比例。还要与 4.1 的生存和复用界取交集，再查步长。部署集应独立于选比例的数据。对应 `equilibrium_iff`、`line_risk`、`safe_iff`、`window_nonempty`、`combined_window`、`optimal_anchor`。

<a id="pair"></a>

## 第 5 章 学生能接住多少，轨迹风险又是多少

[共享容量与前缀树](pair.tex) · [方差证明](variance.tex) · [PairAndRollout](lean4/Paper1Theory/PairAndRollout.lean) · [RiverValleyNTK](lean4/Paper1Theory/RiverValleyNTK.lean) · [UnifiedBridge](lean4/Paper1Theory/UnifiedBridge.lean)

### 5.1 可实现部分和优化误差要分开 定理 · 第 37 页（`theory_main.pdf#page=37`）

把共同评价库上的教师目标位移记成 $h$，学生可走的线性空间为 $U$，实际走到 $x$。平方风险降幅等于 $\|P_Uh\|^2-\|P_Uh-x\|^2$。前一项是容量允许的最高降幅，后一项是还没做到的部分。给空间增加新方向 $g$，新增容量取决于去掉已有投影之后的方向与残差有多对齐。新方向很大却和残差正交，也没有新增收益。

实测可以用梯度 Gram 矩阵解正规方程，估计捕获能量，再比较真实学习率和预算得到的下降。若只有一条更新射线，最优非负步的收益为 $[\langle h,g\rangle]_+^2/\|g\|^2$。该推导需要固定读出和度量。两种 KL 在精确匹配处共享 Fisher 曲率，远处 RKL 可以有负曲率。对应 `riskSplit`、`gramCapture`、`expansionFrontier`、`schurPrice`、`rayOracle`、`orderedBudget`，曲率例见 `RiverValleyNTK.rkl_hessian` 和 `negative_curvature`。

### 5.2 初始 KL 完全相同，最优降幅仍相差十倍 定理 · 第 37 页（`theory_main.pdf#page=37`）

两组前缀占比为一成和九成，学生每组共享一个 logit，初始概率都是 $1/2$。甲教师处处要求 $r\ne1/2$。乙教师只改第二组，在等量前缀上分别要求 $r$ 和 $1-r$。两位教师在每个前缀的初始 RKL 都相同。甲可以全部学会，乙在占九成的组内恰好相互抵消，最优学生仍报 $1/2$。设初始 KL 为 $L_0$，可降幅分别是 $L_0$ 和 $L_0/10$。

比较配对时要看带方向的梯度或目标投影，不能只排序初始 KL。十倍是可达最优值的构造，有限步数未必达到。对应 `tiedPrefixes`、`tenfoldKL`、`binaryStrict`。

### 5.3 R2 反例为什么连全支撑离线库也会受损 定理 · 第 38 页（`theory_main.pdf#page=38`）

继续用互补教师和单一共享学生。部署端等权，最优学生报 $1/2$。训练库第一类占 $w$ 时，最优概率满足 $\ell(t)=(2w-1)\ell(r)$。向等权库添加任意正权重的不平衡教师库，便有 $w\ne1/2$，部署 RKL 严格增加 $\mathrm{KL}(\mathrm{Bern}(t)\Vert\mathrm{Bern}(1/2))$。两边所有前缀都可见，来源固定，$\Gamma=0$。

如果两类目标相同，完全相同的覆盖偏移可以没有代价。应把增加覆盖、重加权旧前缀和降低估计方差拆成不同干预。对应 `oddsSolution`、`pairOptimum`、`coverageConflict`，新增数据量换算为权重是解析代数。

<a id="coverage"></a>

### 5.4 R1 前缀树覆盖证书怎样使用 定理 · 第 38 页（`theory_main.pdf#page=38`）

同一提示分布、词表、停止规则和视野下，把路径概率写成各步条件概率的乘积，取对数后按分子策略求期望。累计 RKL 要按学生到达概率平均，累计 FKL 要按教师到达概率平均。某个固定库上的条件 KL 只有满足相应权重才能直接相加。

把深度 $d$ 的真实前缀质量记成 $p_d$，库质量记成 $\nu_d$。缺口 $E_C=\sum_h[p_d(h)-C\nu_d(h)]_+$ 衡量把库最多放大 $C$ 倍仍不够的质量。向下走一层，旧缺口只收一次，新缺口只在尚有重叠的质量上累加。若单步损失没有统一上界，选择 $\tau$ 后拆成三部分。

1. 按真实访问质量统计超出 $\tau$ 的尾部。
2. 截断后的缺口最多贡献 $\tau E_C$。
3. 重叠部分用库内均值乘 $C$，或用截断密度比和损失的二阶矩做 Cauchy–Schwarz，取较小者。

逐层相加才得到轨迹风险上界。库上从未出现的高损失前缀可以任意昂贵，尾部没有观测或矩假设时应留空。Kish 有效样本比例是归一权重二阶矩的倒数，熵有效比例看的是相对均匀权重的 KL。两者都需要说明换测度方向。对应 `chainKL`、`treeStep`、`treeCoverage`、`tailTransfer`、`trajectoryCertificate`、`empiricalESS`。

### 5.5 为什么每 token 更像教师，整条回答反而偏得更远 命题 · 第 39 页（`theory_main.pdf#page=39`）

一个两步反例就够了。教师首步以一半概率继续，第二步双方完全相同。学生 A 和 B 的继续率分别为 0.1、0.95。路径 RKL 从约 0.368 增到 0.495，但除以期望长度 1.1、1.95 后从约 0.335 降到 0.254。先逐条取平均也会反序。例子是**解析推导，待形式化**，链式法则见 `chainKL`。

[历史重放 CSV](../reports/pair_rollout_results/replay.csv) 中，训练采用 B256、复用 16、学习率 $10^{-6}$，重放按各自题批每题另采一条，温度与 top-p 为 1，上限 16384，有复读检测。RKL 臂 u0 到 u944 的逐回答 token 均值从 0.4048 降至 0.2141，平均累计量从 661.1 升至 1278.0 nat，平均长度从 1767 增至 5719。题批不同，不能解释为同题因果变化。对照时同时记录固定前缀、自然长度、累计量、复读和触顶。

<a id="hankel"></a>

### 5.6 四个读数怎样否决一种静态谱解释 定理 · 第 39 页（`theory_main.pdf#page=39`）

假设等距时钟上损失是常数加若干非负衰减模态。四个读数形成相邻降幅 $x,y,z$。差分消去常数，$xz-y^2$ 等于带权速率差平方和的一半，因此非负。任意阶 Hankel 矩阵的二次型也都是平方和。若 $x\ge y\ge z>0$ 却违反该条件，允许任意实数截距时，修复四个原读数所需的最小最大改动为

$$
\epsilon_*=\frac{y^2-xz}{2(x+2y+z)}.
$$

交替加减同一误差让三个差分恰好成等比数列。若另要求截距非负，需要复查它。增加第五个读数后，两个正权不同速率可以用二阶递推反解。分母接近零时应优先检验递推残差。拟合 $F+Ae^{-\alpha x}$ 还要说明速率坐标，原始速率与对数速率的局部信息行列式衰减阶数不同。

[41 对汇总](../reports/pair_rollout_results/pairs.csv)中，按 16 步间隔，`descending_16` 合计 244，`extra_16` 合计 119。违反条件排除了无误差的静态非负谱插值。噪声、时钟变化和优化器状态也会造成违反，不能据此指认特征学习。对应 `hankelIdentity`、`hankelPSD`、`repairMinimum`、`sharpRepair`、`repairedLevels`、`pronyTwo`、`pronyResidual`、`fisherWindow`、`fisherLogRate`。任意阶扩展与改进的常数为解析推导。

### 5.7 全词表匹配消掉哪部分方差 引理 · 第 40 页（`theory_main.pdf#page=40`）

固定前缀时，教师标签交叉熵梯度的条件均值正是 FKL 梯度。被去掉的方差为教师类别协方差经学生雅可比映回参数空间的结果。若某方向在教师支撑上给所有动作相同的 logit 改变，沿该方向不会严格降方差。实验应在同一前缀上抽多个独立标签，比较同一方向的条件方差。**解析推导，待形式化**。

### 5.8 为什么自回归整批不能直接套上一个结论 引理 · 第 42 页（`theory_main.pdf#page=42`）

之前采到的标签会影响未来前缀和停止长度。正文的两步例子中，随机分母让原本零均值的残差均值变为 $1/8$。即使长度固定，负交叉协方差也能让采样梯度的方差为零，而全词表梯度仍有 $1/16$ 的方差。先冻结整套前缀和权重，再按各位置教师条件律重新抽标签，条件期望证明才重新成立。比较训练估计器时要注明标签是否还用于生成后续前缀。**解析推导，待形式化**。

<a id="scaling"></a>

## 第 6 章 吸收速度如何随训练改变

![静态谱耗尽 SFT vs RL 序与在线占有率路由倒 U 加速](figures/fig_04_dynamic_alpha_and_routing.png)

> **核心案例（Worked Case 4）**：左图展示单调似然比谱序定理——当 RL 教师能量集中在快模态、SFT 教师能量拖入慢尾时，任意有限预算 $t>0$ 下必然 $R_{\rm SFT}(t)>R_{\rm RL}(t)$（对应仓内 41 对 `u320` 中位残余：`+SFT` `16.7%` vs `RL` `4.6%`）。右图为 Lean 4 验证的在线路由构造（$B=1+1/t, H=65B, p=1/(1+t^4)$）：哪怕每类固定前缀都在严格减速（$\alpha_{\rm static}=\frac{1}{1+t}\downarrow$），前缀分布迁移也能在在线曲线上造出超过 `3.0` 的剧烈倒 U 型表观加速峰。

[谱与动态指数](scaling.tex) · [DynamicAlpha](lean4/Paper1Theory/DynamicAlpha.lean) · [UnifiedTheory](lean4/Paper1Theory/UnifiedTheory.lean) · [RiverValleyNTK](lean4/Paper1Theory/RiverValleyNTK.lean) · [UnifiedBridge](lean4/Paper1Theory/UnifiedBridge.lean)

先区分三个量。$h=-L'/L$ 是每单位时间消去的剩余损失比例，$\alpha_{\mathrm{loc}}=th$ 是 log-log 图上斜率的相反数，$\kappa=-t\alpha_{\mathrm{loc}}'$ 是该图的曲率。两个正预算之间的割线只给对数时间上的平均指数。这里的 $\alpha$ 和 $\kappa$ 已经换了含义，别代入第 3 章的长度式。

### 6.1 为什么有限窗口也能看起来像幂律 定理 · 第 43 页（`theory_main.pdf#page=43`）

把共同评价空间的教师残差投到固定对称半正定核上。各方向的平方误差以两倍特征值衰减。若第 $k$ 个方向的速率正比于 $k^{-a}$、初始能量正比于 $k^{-b}$，$a>0,b>1$，连续积分代换后给出指数 $(b-1)/a$。教师决定能量放在哪里，学生、前缀与度量决定哪些方向快。换教师能在同一核上改变下降曲线。

有限几何频带也能给出上下常数夹住的幂律窗口。证明中选一个刚好衰减到常数比例的频带，分别控制两侧尾和。若累计扰动在补偿衰减后不超过初始幅值的 $\delta<1$ 倍，平方能量界再乘 $(1\pm\delta)^2$。超过最慢频带以后不能继续沿用窗口指数。对应 `RiverValleyNTK.continuum`、`source_formula` 与 `UnifiedTheory.spectral_window`、`mode_transport`、`unified_window`。

### 6.2 每步变慢和曲线变陡可以同时成立 定理 · 第 44 页（`theory_main.pdf#page=44`）

固定谱 $L(t)=\sum_i w_i e^{-r_it}$，按剩余能量归一化取平均。快方向先消耗，均速的导数恰为负方差。

$$
h=\mathbb{E}_t r,\quad h'=-\operatorname{Var}_t(r),\quad
\kappa=t\left(t\operatorname{Var}_t(r)-\mathbb{E}_t r\right).
$$

单一指数就给出恒定 $h$ 和持续增长的 $th$。加上地板 $F$，令 $q=S/(S+F)$，局部指数变成 $q\alpha_S$，曲率增加一项 $q(1-q)\alpha_S^2$，原曲率同时乘 $q$。若 $S=A(t+s)^{-p}$，折平条件为 $pt(1-q)>s$。实验报告窗口、分母、地板与移位，避免由一个拟合数解释全过程。对应 `fixed_rate`、`fixed_curvature`、`floor_law`、`floor_turn`。

### 6.3 什么条件能支持 SFT 教师更慢的判断 定理 · 第 44 页（`theory_main.pdf#page=44`）

把两位教师的初始能量分别归一化到共同速率轴。设 $a$ 为候选慢源，$b$ 为快源。若对所有模态对有 $(a_i b_j-a_j b_i)(r_j-r_i)\ge0$，且至少一对严格，则每个正预算都满足 $L_a>L_b$ 和 $\alpha_a<\alpha_b$。直观上，越快的方向越偏向快源。训练对两组都乘同一个指数因子，任意成对差只多乘正数，次序就一直保持。

只有方差大并不够。四分之一地板加四分之三速率 2，在 $t=\log 2$ 的残差是 $7/16$，低于纯速率 1 的 $1/2$。两组都有一半地板时，慢组剩余模态速率为 1，快组为 2。在 $t=\log 4$ 慢组局部指数反而更大，因为快组更早接近地板。对应 `gap_sum`、`gap_tilt`、`source_order`、`source_counterexamples`、`residual_bound`。

[共同协议](../../../experiments/teacher-transfer/protocols/fixed-state.md)下，各学生冻结自身初始前缀，Math 留出 64 题，RKL 固定 H1024 分母，AdamW、B16、复用 16、学习率 $10^{-6}$。同尺寸追加 SFT 的 6 对、追加 RL 且未追加 SFT 的 11 对，在第 320 步的残留比例中位数分别为 16.73% 和 4.59%。晚窗 $[160,320]$ 的斜率中位数分别为 0.403 和 0.398。标签没有控制所有谱系差异，下一步应在同一核基上测能量比，再用未参与拟合的预算验次序。

### 6.4 核旋转要多强才能提高每步相对速度 定理 · 第 45 页（`theory_main.pdf#page=45`）

令 $e'=-K(t)e$，$m=\langle e,Ke\rangle/\|e\|^2$。微分 $h=2m$ 得

$$
h'=\frac{2\langle e,K'e\rangle-4\|Ke-me\|^2}{\|e\|^2}.
$$

分子中第一项是当前残差方向获得的核增益，第二项是快方向耗尽的代价。只有前者超过后者，每步比例速度才真的提高。核整体放大也贡献第一项，所以要固定学习率时钟、前缀、评价度量和残差方向，对比相邻核的二次型。单看表示相似度不够。对应 `rotating_rate`、`rate_flow`、`alignment_threshold`。Lean 使用 $y=Ke$ 的导数和对称性条件，实际网络是否满足需独立验证。

### 6.5 同一学生，训练和留出曲率为何反号 定理 · 第 45 页（`theory_main.pdf#page=45`）

训练可见的误差是 $S=Ae^{-rt}$，留出集还看到训练无法改变的正交能量 $F$。令 $q=S/(F+S)$，训练曲率为 $-rt$，留出曲率为 $qrt[rt(1-q)-1]$。恰在 $rtF>F+S$ 时反号。有限谱中训练最慢活跃速率为正时最终训练曲率为负。留出有正地板且仍有正速率模态时最终曲率为正。

在上述 41 对中，比较 $[32,80]$ 和 $[160,320]$，39 对留出斜率变小，31 对训练斜率变大，两者同时成立有 29 对。训练池的 320 题包含当时尚未用到的题，应把已访问、未来访问与永久留出分开，按第一次访问后的更新数对齐。对应 `memory_split`、`moment_limit`、`training_tail`、`held_tail`。

### 6.6 在线倒 U 峰可能只是路由改变 定理 · 第 45 页（`theory_main.pdf#page=45`）

对 $L_{\mathrm{on}}=\sum_i p_i\ell_i$ 求导。固定此刻访问率后，条件损失变化贡献 $-t\sum_i p_i\ell_i'/L_{\mathrm{on}}$，访问率变化贡献 $-t\sum_i p_i'\ell_i/L_{\mathrm{on}}$。用永久冻结的初始库斜率做差无法隔离后者。

设低损失 $B=1+1/t$、高损失 $65B$，高损失份额 $1/(1+t^4)$。任何固定权重的指数都等于 $1/(1+t)$，持续下降。在线指数多出 $256t^4/[(1+t^4)(65+t^4)]$。在 $1/2,2,4$ 三个时刻，中间值超过 3，另外两个都小于 2。这个倒 U 示例只证明有中段峰，不声称全域单峰。

实验对同题的两个学生检查点各采一批，互相评分得到四格。依 PDF 的下标，行是生成库，列是评分学生。先各行做列差再平均，得到固定库换学生的贡献。再各列做行差，得到换库的贡献。对 log 值这样分解恰好相加，除以 log 预算比就得到割线。对应 `online_split`、`routed_slope`、`routing_peak`、`crossed_split`、`window_product`。

### 6.7 排斥分界会放大早期噪声 定理 · 第 46 页（`theory_main.pdf#page=46`）

在局部模型 $y_{j+1}=\lambda y_j+S(\mu+\xi_j)$ 中，$y$ 是离分界的有符号距离。噪声中心化、不相关、等方差。第一个批的误差被后续所有块放大。有效独立批数为

$$
N_J=\frac{(\sum_{k=0}^{J-1}\lambda^k)^2}{\sum_{k=0}^{J-1}\lambda^{2k}}
=\frac{\lambda+1}{\lambda-1}\frac{\lambda^J-1}{\lambda^J+1}\quad(\lambda\ne1).
$$

$\lambda=1$ 时为 $J$。$\lambda=1.2$ 时上限是 11，任何有限 $J\ge1$ 都严格小于 11。把不同批的增益依次相乘，得到每个噪声到终点的权重，算出终点均值 $m_J$ 和方差 $v_J$。若累计模型误差最多为 $D$ 且 $m_J>D+\sqrt{(1-\delta)v_J/\delta}$，Cantelli 界保证终点在上侧的概率至少为 $1-\delta$。它不保证首次穿越时间，也不保证以后不回落。

实验可在早晚各加同样小脉冲，核对响应比。参数与增益应事前独立标定，离开局部窗口就停止外推。`UnifiedBridge.neutral_count` 和 `geometric_count` 证明 $\lambda=1$ 与 $\lambda>1$ 的精确批数和排斥区严格上界。令 $s=m_J-D>0$，`cantelli` 给出 $\Pr(X>0)\ge1-v_J/(v_J+s^2)$，`terminal_guard` 将它换成上述 $1-\delta$ 保证。允许有界余项与噪声相关。机器证明适用于给定矩的任意有限带权分布。递推的矩计算、$0<\lambda<1$ 和一般概率空间仍用纸面证明。`RiverValleyNTK.alignment_threshold` 只覆盖无放大情形下 $TSV+D^2<(T\mu)^2$ 两边除以 $TV>0$ 的等价变换。

<a id="clock"></a>

## 附录 B 优化器时钟与移动河谷

[时钟公式](clock.tex) · [跟踪与协方差](lyapunov.tex) · [有限窗观测](clock_figure.tex)

把 $x=\log u,y=\log\eta$ 分别视为更新和学习率坐标。若 $L=F+S_0+N$ 且 $S_0=Ae^{-a(x+py)}$，局部时钟比为 $p-(N_y-pN_x)/(aS_0-N_x)$。常数地板消掉了，但噪声或跟踪代价改变斜率比。比较两个学习率要在同一状态附近测导数。跨运行拟合出的时钟需要另报窗口和失败外推。

若谷底每步移动 $d$，误差满足 $e_{j+1}=re_j-d$，$|r|<1$ 时长期滞后为 $-d/(1-r)$。若同一批目标偏差复用 $S$ 次，每块间独立，则稳态方差为 $v(1-r^S)/(1+r^S)$。动量、裁剪和分母变化都会改变这些简化式。对应 `UnifiedTheory.clock_derivatives`、`clock_ratio`、`gain_stability`、`boundary_equilibrium` 及 `RiverValleyNTK.tracking_transient`、`block_second`、`variance_limit`。矩阵有色噪声极限为解析推导。这些公式属于 Paper 2，不能直接推出某个 OPD 训练的最佳学习率。

## 相关文献全景与投稿边界

下面逐篇对照[书目库](references.bib)的 29 项。带会议的条目按发表年列出，预印本按仓内核验的版本列出。经典书刊沿用出版信息。一个有用的阅读顺序是先问论文的因变量是什么，再看它在什么时间尺度上成立，最后检查它能否回答“撤掉教师数据以后会怎样”。

### 最接近的工作 Hong 等人的转换与广播分析

<a id="hong"></a>

**[Learning Dynamics of On-Policy Distillation](https://arxiv.org/abs/2611.08016)**（2026，arXiv:2611.08016）。Guan Zhe Hong、Sumeet R. Motwani、Liang Chen、Yangchen Pan、Junchi Yu、Jialin Yu、Philip H. S. Torr、Yi Ren。

设某条前缀上教师希望学生提高一个动作的概率。学生的参数方向可能很难实现这个要求，其他前缀的要求也可能抵消它。即使局部真的学会了，提高这个动作的概率还会把后面的生成带去另一组前缀。Hong 等人把前半段叫作转换（conversion），把祖先动作对后续访问与终局结果的影响叫作广播（broadcast）。这两段都是本书必须承认的先例。

| 对照的问题                   | Hong 等人的结果与原文位置                                                                           | 本书继续追问的量                                                                                                             |
| ---------------------------- | --------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| 一次更新能兑现多少教师要求？ | §3.1 式 (2) 与附录 C.2 给出瞬时响应和有限单步余项。§3.2 式 (4) 按请求强度、可达性与一致性分解转换。 | 1.2 先让冻结最优点随权重移动，再求移动后重新生成该权重的导数。这里出现逆曲率和带符号的回传，考察的是更新反复发生后的自洽性。 |
| 到访频率改变了多少？         | §3.3 式 (5)、(6) 和附录 C.5 已分开条件变化与路由变化，C.6 处理来源归一化。                          | 6.6 以当下总损失归一并换到对数时间，构造固定混合全部减速、在线斜率仍出现中段峰的例子。乘积求导和拆分本身已有先例。           |
| 祖先动作怎样影响终点？       | 式 (8) 和 C.7 追踪端点变化。式 (9) 和 C.8 用后续价值差表述祖先决策怎样影响下游访问和终局表现。      | 1.2–1.4 计算反馈绕回生成者后是否达到单位增益，并用双向换源代价约束这种响应。2.1–2.5 继续检验能否形成吸引盆以及它何时消失。   |
| 离线准备何时有用？           | §3.4 和图 8 已直接考察离线准备给后续 OPD 带来的延迟收益。                                           | 3.1–3.7 给出门深、归约、KL 方向与严格跨界步数。4.1–4.4 分开一次越界、持续混合、周期交替和撤锚回落，另加部署预算。            |

**一个能区分两种问题的计算。** 若冻结风险的最优点满足 $\nabla R_w(\theta_w)=0$，隐函数求导给出 $\theta'_w=H_w^{-1}c_w$。重新采样时权重的导数为 $w(1-w)b_w^\top$。两者相乘，才得到 1.2 在自洽点的 $\mathcal{G}$。单步有很强的转换，仍可能因重采样方向正交而得到零反馈。对任意有限复用次数，归一行列式在 $\mathcal{G}=1$ 处为零，还需横截性和非退化条件才能称为普通折叠。

**写引言时可用的表述。** Hong 等人说明学生如何兑现教师信号，以及局部动作如何改变后续生成。这里进一步研究多轮反馈决定的平衡点和稳定域。在指定自回归模型中，我们能计算预热需要跨过的分界，并能构造任何有限预热最终失效、必须持续锚定才能留在高位的例子。上述判断不依赖对真实大模型已经双稳的推断。

### 部署会改变下一轮数据 从自洽点到有限复用

**[Performative Prediction](https://arxiv.org/abs/2002.06673)**（ICML，2020，arXiv:2002.06673）。Juan C. Perdomo、Tijana Zrnic、Celestine Mendler-Dünner、Moritz Hardt。

重复风险最小化会把部署后的分布再送回学习器。文中区分对自己诱导的分布最优与复合风险最优，并给出灵敏度足够小时的收缩条件。1.1–1.3 在二分支下保留反馈的符号和方向，3.3 用反例解释为何保守范数条件失效以后仍可能只有一个根。

**[Stochastic Optimization for Performative Prediction](https://arxiv.org/abs/2006.06887)**（NeurIPS，2020，arXiv:2006.06887）。Celestine Mendler-Dünner、Juan C. Perdomo、Tijana Zrnic、Moritz Hardt。

研究数据随机性和模型重新部署频率怎样影响决策依赖分布下的随机优化。1.1 将每次刷新前的 $S$ 次冻结内步显式展开，1.2 得到所有有限 $S$ 共用的单位乘子条件。其他乘子和收敛速度仍随 $S$ 变化。

**[Scaling Laws for Collapse in Asynchronous GRPO](https://arxiv.org/abs/2607.01083v3)**（2026，arXiv:2607.01083v3）。J. Song、H. Xu、J. Xiao、C. Bao、J. Shi、P. Feng、Y. Han、W. Wang、E. Yang、T. Shi。姓名沿用仓内核验记录的首字母写法。

Song 等人在带动作重要性采样的异步 GRPO 中研究了 $S\eta$ 与塌缩的关系。报告创新点时应承认这一标度已有先例。1.6–1.8 在无动作重要性采样的全词表 OPD 中给出正反两类结果，既有统一稳定区间，也有强反相导致的精确首次失稳。1.9–1.13 再区分相关噪声、有限区域越界和固定后续训练下的吸引点选择，并给出哪条约束先达到的判据。相同的 $S\eta$ 现象可以由不同机制产生。

**[Outside the Echo Chamber: Optimizing the Performative Risk](https://arxiv.org/abs/2102.08570)**（ICML，2021，arXiv:2102.08570）。John Miller、Juan C. Perdomo、Tijana Zrnic。

直接优化部署后的复合风险需要考虑分布响应，稳定部署点可能偏离风险最低点。1.1 中在线更新对采样者停止反传，第 5 章另外固定部署评价分布。报告训练平衡与部署风险时要写清这两个口径。

**[Stochastic Optimization with Decision-Dependent Distributions](https://arxiv.org/abs/2011.11173)**（Mathematics of Operations Research，2023，arXiv:2011.11173）。Dmitriy Drusvyatskiy、Lin Xiao。

把决策依赖分布下的随机迭代与受控偏差、收缩及收敛速度联系起来。1.5 和 2.3 将强单调余量与采样扰动分开，计算局部残差可容许的半径。2.4 展示余量耗尽后确实会丢失目标附近的平衡。

**[On the Computational Complexity of Performative Prediction](https://arxiv.org/abs/2601.20180)**（2026，arXiv:2601.20180）。Ioannis Anagnostides、Rohan Chauhan、Ioannis Panageas、Tuomas Sandholm、Jingming Yan。

研究一般实例中求稳定解及优化部署风险的计算复杂性。3.5、3.6 能求出分界，依赖低维门函数和可消元的固定点方程。复杂性结论不限制这些特例的显式求解，特例也不能给出通用高维求解器。

### 自生成监督、失败方式与长度归约

**[A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://arxiv.org/abs/1011.0686)**（AISTATS，2011，arXiv:1011.0686）。Stéphane Ross、Geoffrey J. Gordon、J. Andrew Bagnell。

DAgger 在学习者访问的状态上查询专家，聚合数据，并用无遗憾学习分析分布偏移下的模仿误差。5.4 计算自回归前缀树上漏掉多少风险，4.1 的教师锚定则直接改变下一次训练的数据混合。两处都要区分谁生成前缀和谁提供标签。

**[MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)**（ICLR，2024，arXiv:2306.08543）。Yuxian Gu、Li Dong、Furu Wei、Minlie Huang。

MiniLLM 通过反向 KL 与序列策略梯度处理学生生成的文本。3.2、3.6 比较冻结访问率下的条件 FKL 与 RKL，3.9 又单独限制为停机二元偏置。把下游回报项加回完整序列梯度后，原标量根方程需要重推。

**[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)**（ICLR，2024，arXiv:2306.13649）。Rishabh Agarwal、Nino Vieillard、Yongchao Zhou、Piotr Stanczyk、Sabela Ramos、Matthieu Geist、Olivier Bachem。

GKD 用教师反馈训练学生自己的生成，也研究与已有数据混合以及不同散度。混合数据训练已有明确先例。4.1–4.4 给出教师轨迹权重的充分阈值、边界触发条件、撤锚行为和固定部署分布的容许区间。换用其他离线来源要重查中心是否仍为最优点。

**[When Students Fail to Learn from Teachers: Learning Dynamics of On-Policy Distillation](https://arxiv.org/abs/2611.27125)**（2026，arXiv:2611.27125）。Xinnan Zhang、Zeyi Liao、Siliang Zeng、Zhongruo Wang、Jiaxiang Li、Xinyan Zhao、Huan Sun、Mingyi Hong。

分析抽样 token 与教师要求失配带来的学习失败，包括虚假一致与重复生成。与 Hong 等人的文章题名相近，引用时应保留题名前半句和编号。3.9 的二分梯度能在同一前缀上测，2.4 的全支撑反例则在用精确条件分布时仍会回落。

**[Why On-Policy Distillation Sometimes Fails: Vanishing Learning Signals](https://arxiv.org/abs/2610.11247)**（2026，arXiv:2610.11247）。Lei Zhao、Qichao Zhao、Bowen Zuo、Qishi Zhan。

讨论学习信号过早衰减及教师和学生来源差异下的训练平台。3.8、3.10、3.11 说明长暂态、稀少曝光和上游门自身的学习都能改变恢复时间。区分这些解释要同时看固定库梯度与分支到访率。

**[On the Geometry of On-Policy Distillation](https://arxiv.org/abs/2606.07082)**（2026，arXiv:2606.07082）。Zhennan Shen、Yanshu Li、Qingyu Yin、Chak Tou Leong、Zhilin Wang、Yanxu Chen、Rongduo Han、Sunbowen Lee、Yi R. Fung。

从参数更新的几何结构分析 OPD，报告早期形成的低维更新子空间。3.4 的高维推广需要序保持与边界内指。低秩没有给出交叉偏导的符号，也不能排除低维方向只控制格式或 EOS。

**[On the Impossibility of Unbiased and Length-Invariant Policy Optimization with Outcome Rewards](https://arxiv.org/abs/2607.23364)**（2026，arXiv:2607.23364）。F. Ding、Y. Zhang、Y. Liao、Z. Zeng、H. Yang。

在终局奖励的策略优化中讨论无偏性与长度不变性的冲突，使用每 token 权重 $L^{\alpha-1}$ 的连续族。3.6、3.7 把对应的整条权重 $L^\alpha$ 代入反馈映射，并在闭环约束下最小化给定的估计风险。幂权族已有先例，最优指数依赖方差模型与容许的折点余量。仓内核验记录只给出本条五位作者的姓和名字首字母，书目保留这一写法。

### 单调动力系统和多数门

**Systems of Differential Equations Which Are Competitive or Cooperative. II. Convergence Almost Everywhere**（SIAM Journal on Mathematical Analysis, 16(3), 423–439，1985）。Morris W. Hirsch。

研究满足相应强单调性等条件的连续系统的几乎处处收敛。3.4 只在有序盒内使用逐坐标比较。线性化有正耦合并不自动满足连续定理的全部假设，更不能据此排除任意离散更新的周期。

**Monotone Dynamical Systems: An Introduction to the Theory of Competitive and Cooperative Systems**（American Mathematical Society, Mathematical Surveys and Monographs 41，1995）。Hal L. Smith。

系统整理合作系统的序保持、比较原理与长期动力学。3.4 把抽象序条件落实到两个具体边界上的坐标漂移。先验证冻结步和完整块的单调性，再判断盒能否保持。

**Multi-Stability in Monotone Input/Output Systems**（Systems & Control Letters, 51, 185–202，2004）。David Angeli、Eduardo D. Sontag。

正反馈互联中的静态输入输出特性可以揭示多稳态。1.2 的自洽图与此思路相通。3.1 和 3.5 具体指定自回归决策、共享参数和预热映射，使临界增益和最少离线步数可以计算。

**[A Lattice-Theoretical Fixpoint Theorem and Its Applications](https://doi.org/10.2140/pjm.1955.5.285)**（Pacific Journal of Mathematics, 5, 285–309，1955，DOI 10.2140/pjm.1955.5.285）。Alfred Tarski。

完备格上的保序自映射有不动点，且可讨论极端不动点。3.4 在分开的盒中利用此类序结构。若只知有两个不动点，还需要单独证明吸引性和可达性。

**[Analysis of Boolean Functions](https://doi.org/10.1017/CBO9781139814782)**（Cambridge University Press，2014，DOI 10.1017/CBO9781139814782）。Ryan O'Donnell。

布尔函数分析用影响度与偏置传播研究多数函数。3.5 利用三取二在中心的放大因子 $3/2$，与学生响应斜率 $d$ 相乘。递归门本身来自经典构造，阈值还依赖叶子独立性和指定的共享训练规则。

### 学生与教师的配对、保真度和可降幅

**[Does Knowledge Distillation Really Work?](https://arxiv.org/abs/2106.05945)**（NeurIPS，2021，arXiv:2106.05945）。Samuel Stanton、Pavel Izmailov、Polina Kirichenko、Alexander A. Alemi、Andrew Gordon Wilson。

蒸馏后的准确率和复现教师分布的保真度可以分离，容量与优化都影响匹配。5.1–5.2 在同一初值和同一初始 KL 下把最优可降幅精确拉开十倍。实际测量要让教师差向量与学生可更新方向一起进入比较。

**[Distillation Scaling Laws](https://arxiv.org/abs/2502.08606)**（ICML，2025，arXiv:2502.08606）。Dan Busbridge、Amitis Shidani、Floris Weers、Jason Ramapuram、Etai Littwin、Russell Webb。

蒸馏缩放律用教师质量、学生规模和训练数据等预测学生损失。5.2–5.3 固定一部分总量后考察其余几何自由度。平均预测可以有效，同时个别配对可能因共享参数上的冲突而在加教师样本后变差。

### 核谱、训练时钟和特征学习

**[Spectrum Dependent Learning Curves in Kernel Regression and Wide Neural Networks](https://arxiv.org/abs/2002.02561)**（ICML，2020，arXiv:2002.02561）。Blake Bordelon、Abdulkadir Canatar、Cengiz Pehlevan。

核回归的学习曲线取决于谱和目标能量，各模态按不同速度学到。6.1–6.2 固定评价对象，沿训练时间对残余谱重新归一。随样本量的泛化曲线与随更新步的训练曲线要分开报告。

**[Spectral Bias and Task-Model Alignment Explain Generalization in Kernel Regression and Infinitely Wide Neural Networks](https://arxiv.org/abs/2006.13198)**（Nature Communications，2021，arXiv:2006.13198）。Abdulkadir Canatar、Blake Bordelon、Cengiz Pehlevan。

研究核谱偏置与任务对模型特征的对齐怎样共同决定泛化。6.3 给出更强、可反驳的谱质量比单调条件，保证每个时刻的相对速度次序。只比较初始平均速率会遗漏后期反转。

**[Universal Scaling Laws in the Gradient Descent Training of Neural Networks](https://arxiv.org/abs/2105.00507)**（NeurIPS，2021，arXiv:2105.00507）。Maksim Velikanov、Dmitry Yarotsky。

在线性化训练及相应谱正则条件下，从算子和目标的尾部行为推导渐近训练幂律。6.1 追踪有限上下截断造成的偏差，6.2 区分瞬时斜率和每步速度。某段割线近似恒定不能识别无限时间的谱尾。

**[Neural Networks as Kernel Learners: The Silent Alignment Effect](https://arxiv.org/abs/2111.00034)**（ICLR，2022，arXiv:2111.00034）。Alexander Atanasov、Blake Bordelon、Cengiz Pehlevan。

在研究的网络与初始化条件下，核与目标的对齐可能早于可见的降损。6.4 问这种变化在当下是否足以抵消快模态的耗尽。测核矩阵的总体相似度不足以得到残差方向上的二次型。

**[A Kernel-Based View of Language Model Fine-Tuning](https://arxiv.org/abs/2210.05643)**（ICML，2023，arXiv:2210.05643）。Sadhika Malladi、Alexander Wettig、Dingli Yu、Danqi Chen、Sanjeev Arora。

研究语言模型微调在何种设置下可由核方法预测，提示任务形式和参数变化范围都会影响近似。5.6 和 6.4 分别给出静态非负混合的可检验限制与时变核的速度条件。一次静态检验失败还可能来自库变动、噪声或时钟改变。

**[How Feature Learning Can Improve Neural Scaling Laws](https://arxiv.org/abs/2409.17858)**（ICLR，2025，arXiv:2409.17858）。Blake Bordelon、Alexander Atanasov、Cengiz Pehlevan。

可解模型中，特征学习在特定困难任务区间能提高渐近缩放指数。6.4 给出给定残差系统中每步相对速度增加的瞬时充要条件。6.5–6.6 则解释正曲率和中段斜率峰为何也能出现在其他机制下。有限窗口指数不能判断任务所属的渐近区间。

### SFT 与 RL 产生的教师差异

**[RL's Razor: Why Online Reinforcement Learning Forgets Less](https://arxiv.org/abs/2509.04259)**（2025，arXiv:2509.04259）。Idan Shenfeld、Jyothish Pari、Pulkit Agrawal。

分析在线强化学习为何在相应任务上遗忘较少，讨论策略更新与原行为保留的关系。6.3 所需的是教师相对学生的函数残差在学生训练算子上怎样分布。教师自身遗忘少，仍可能把有限差异集中到学生的慢方向。

**[Reinforcement Learning Finetunes Small Subnetworks in Large Language Models](https://arxiv.org/abs/2505.11711)**（2025，arXiv:2505.11711）。Sagnik Mukherjee、Lifan Yuan、Dilek Hakkani-Tür、Hao Peng。

报告强化学习微调的有效更新可以集中到较小的参数子网络。参数稀疏度经过学生雅可比投影后未必对应快速模态。6.3 的反例说明，应在匹配的学生、前缀库和时间窗上比较残余速率，不能拿训练标签代替谱序。

## 复核入口

在本书目录运行 `make check` 会调用 Tectonic、BibTeX 和 PDF 后端，检查最终日志和公式写法。已有完整字体和宏包缓存时可用 `make check TECTONIC_FLAGS='--only-cached --reruns 4'`。`TECTONIC` 可覆盖可执行文件路径。编译会读取相邻 `latex` 中的字体和文献样式。

核对形式化范围时，从每条结论末尾的绿色声明反查各章链接的 `.lean` 文件，先读变量和假设，再读结论。例如 1.2 的有限维行列式和 1.11 的共同后续规则已形式化，前者的隐函数求导仍保留解析标注。[库入口](lean4/Paper1Theory.lean)只导入部分模块。在已准备好依赖的 `lean4` 目录，可按文件运行 `lake env lean Paper1Theory/TeacherAnchor.lean`，遇到本地模块依赖时先构建相应模块。检查声明依赖时可在导入后使用 `#print axioms` 加完整声明名。

两个新增模块可分别用 `lake build Paper1Theory.UnifiedBridge` 与 `lake build Paper1Theory.NonStationaryLR` 构建。前者的 20 条声明覆盖 1.2–1.4、3.7、6.7，后者的 55 条声明覆盖 1.6–1.13。两份源文件末尾逐条运行 `#print axioms`，允许的依赖为 `propext`、`Classical.choice` 和 `Quot.sound`。一条书中定理往往包含多个辅助声明。

核对实验量时，[入口索引](../reports/INDEX.md)列出保留的数据和脚本。读者可用同一批前缀先验证权重与条件损失，再用独立生成验证访问率。只有前一项时，只报告固定库结论。
