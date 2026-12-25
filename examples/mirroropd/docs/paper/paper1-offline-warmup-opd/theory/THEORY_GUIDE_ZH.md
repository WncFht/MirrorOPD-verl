# OPD 动力学与教师吸收｜中文讲解与文献对照

[理论总览（SSOT）](README.md) · [英文专著源码](theory_main.tex) · [参考文献](references.bib) · [Lean 4 库入口](lean4/Paper1Theory.lean) · [学习率与复用](#lr-gap) · [Hong 等人对照](#hong) · [实验与探针](../reports/INDEX.md)

## 先看两个结局与全书导航

学生写到哪里，教师就在哪里打分。前缀访问分布随参数演化形成跨轮闭环：预热既可能把学生推过不稳定分界进入高位吸引盆（第 3 章多数门模型），也可能在不可实现教师下于撤锚后严格滑回低位均衡（第 2 章 16-token 模型：教师库最优 $49/64$，纯在线收敛回 $1/4$；第 4 章半锚定升至 $53/80$，撤锚仍回 $1/4$）。

| 想回答的问题                 | 读哪一章              | 核心保存量与关键结论                                                                     |
| ---------------------------- | --------------------- | ---------------------------------------------------------------------------------------- |
| 换一批数据为何改变稳定性？   | 第 1 章（第 3 页起）  | 采样响应 $\Gamma$、换源代价、复用步数 $S$ 与首次失稳门槛 $C_S(q)$                        |
| 教师附近是否存在吸引盆？     | 第 2 章（第 15 页起） | 释放漂移 $b=G(c)$、曲率余量、16-token 不可实现反例                                       |
| 多长的预热能改变结局？       | 第 3 章（第 19 页起） | 多数门三根分界、长度幂权 $\gamma_\alpha$、停机梯度与严格分                               |
| 预热后还要保留多少教师轨迹？ | 第 4 章（第 33 页起） | 临界锚定比 $\beta_{\mathrm{crit}}$、周期交替、部署甜点窗口 $(\beta_{\min},\beta_{\max})$ |
| 同样初始 KL 为何可学量不同？ | 第 5 章（第 37 页起） | 投影容量、十倍反例、前缀树覆盖证书、四点 Hankel 检验                                     |
| 曲线变陡是学快了还是换题了？ | 第 6 章（第 43 页起） | 固定谱耗尽、MLR 谱序、核旋转、路由倒 U 峰、排斥噪声放大                                  |

第 49 页附录 A 汇总符号，第 50 页附录 B 属于 Paper 2。下文按章保留统一编号与 Lean 4 可检索声明名；标注“解析推导”的步骤留于纸面，不宣称全定理已机器验证。

## 第 1 章 从冻结前缀到反馈增益

![占有率反馈模型和 Qwen3 不同预热强度下的得分轨迹](figures/fig_01_feedback_phases.png)

> **案例 1**：左图对比全局收缩与三根响应（中间根排斥，$\mathcal{G}>1$）。右图显示 `Qwen3-1.7B-Base ← Qwen3-4B-Instruct-2507` 在线 `u640` 的 Math5 严格分：冷启动 `0.93%`、强预热 `34.61%`，弱预热 `HQ666` 从 `16.38%` 跌回 `u160` 的 `0.51%`。

[设定](setup.tex) · [增益和换源](feedback.tex) · [稳定性](stability.tex) · [TeacherBasin](lean4/Paper1Theory/TeacherBasin.lean) · [OuterMap](lean4/Paper1Theory/OuterMap.lean) · [Stability](lean4/Paper1Theory/Stability.lean) · [UnifiedBridge](lean4/Paper1Theory/UnifiedBridge.lean)

- **1.1 停梯度不消除跨轮反馈（第 4 页）**：记生成者 $x$、评分者 $y$ 的场为 $F(x,y)$，对角场 $G(x)=F(x,x)$ 的雅可比为 $J_G=H+\Gamma$。在平衡点处冻结复用 $S$ 步给出外层乘子 $M_S=P^S-\eta\sum_{j=0}^{S-1}P^j\Gamma$（$P=I-\eta H$），$\rho(P)<1$ 时 $S\to\infty$ 极限为 $-H^{-1}\Gamma$。Lean：`TeacherBasin.online_derivative`、`score_identity`、`OuterMap.recurrence_solution`、`outerMap_inv_form`、`outerMap_tendsto_limit`。
- **1.2 有限复用保留的分岔条件（第 5 页）**：两固定组权重 $w$ 的冲突梯度差为 $c_w$、对数赔率梯度为 $b_w$，自洽点 $W(\theta_w)=w$ 处标量反馈增益满足

$$
\mathcal{G}=w(1-w)b_w^\top H_w^{-1}c_w,\qquad \frac{\det(I-M_S)}{\det(I-P^S)}=1-\mathcal{G}.
$$

每个有限 $S\ge 1$ 都在 $\mathcal{G}=1$ 处出现特征值 $+1$。Lean：`UnifiedBridge.rank_one`、`block_factor`、`reuse_ratio`、`unit_crossing`。

- **1.3 双静态库换源桥（第 5 页）**：设 $D(v,w)=\int_v^w(u-v)c_u^\top H_u^{-1}c_u\,\mathrm{d}u$ 为换源超额损失，沿光滑自洽支满足 $[\ell(w)-\ell(v)]^2\le\bar B[D(v,w)+D(w,v)]$（$\bar B=\frac{1}{w-v}\int_v^w b_u^\top H_u^{-1}b_u\,\mathrm{d}u$）。Lean：`UnifiedBridge.switch_bridge`、`bridge_limit`、`equilibrium_bridge`。
- **1.4 组内漂移扰动界（第 6 页）**：组内导数 $E$ 满足 $\varepsilon=\Vert H^{-1/2}EH^{-1/2}\Vert_2<1$ 时，增益误差受控于 $|\mathcal{G}_E-\mathcal{G}|\le w(1-w)\sqrt{A\,b^\top H^{-1}b}\,\varepsilon/(1-\varepsilon)$。Lean：`UnifiedBridge.drift_bound`、`drift_factor`。
- **1.5 保守步长界（第 6 页）**：$\mu I\preceq H\preceq LI$ 且 $\Vert\Gamma\Vert\le\gamma<\mu$ 时，单步收缩充分界为 $\eta<2/(L+\gamma)$，离线与在线保守上限之比小于 2；实测若差一个量级须查反相反馈、噪声或过冲。Lean：`Stability.tightened_stability_bound`、`step_size_ratio_lt_two`、`counterexample_negative_feedback_widens_step`。

<a id="lr-gap"></a>

### 1.6–1.13 为什么转到在线常要降学习率（`lr_gap.tex` · [NonStationaryLR](lean4/Paper1Theory/NonStationaryLR.lean)）

设冻结场 $F(x,y)=h(y-rx)$（$h>0$，$r=-\Gamma/h$），块乘子 $M_S=r+(1-r)a^S$（$a=1-\eta h$）。统一使用反解函数 $C_S(q)=(1-q^{1/S})/h$（满足 $1-q\le hSC_S(q)\le-\log q$）：

1. **稳定区间与强反相 $1/S$ 缩放（1.6–1.7，第 9 页）**：$0\le r<1$ 允许全段 $0<\eta h<2$；$-1<r<0$ 允许 $0<\eta h<1$；强反相 $r<-1$ 时记 $q=(-1-r)/(1-r)\in(0,1)$，首次失稳（$-1$ 乘子）精确发生在 $\eta_c=C_S(q)$，且 $\lim_{S\to\infty}S\eta_c=\frac{1}{h}\log\frac{1-r}{-1-r}$。仅 $S=16,r\lesssim-1.058$ 即可产生 10 倍步长差。Lean：`frozen_block`、`benign`、`anti_odd`、`anti_even`、`first_boundary`、`cut_bounds`、`cut_limit`、`gap_test`。
2. **2-token 强反相构造（1.8，第 10 页）**：两位置全词表 RKL、单共享旋钮满足 $F(x,y)=k^2\sigma'(ky)y+\sigma'(y)[y+c(2\sigma(kx)-1)]$；取 $k=1,c=6$ 得 $r=-3/2$，无重要性权重、无批噪声时 $S=16$ 的首次上限仍比冻结上限窄 **20.90 倍**。Lean：`bern_gradient`、`frozen_rkl`、`origin_jacobian`、`rkl_anti`、`binary_example`、`example_block`。
3. **批内复用噪声放大（1.9，第 10 页）**：$r=0$、块偏移方差 $\nu$ 时，复用 $S$ 步的稳态方差倍率为 $R(S,a)=\frac{1+a}{1-a}\frac{1-a^S}{1+a^S}$（$\eta\to 0$ 时趋于 $S$）；方差预算 $t\nu$（$t<1$）对应上限 $C_S((1-t)/(1+t))$。Lean：`variance_flow`、`noise_ratio`、`small_step_ratio`、`noise_cut`。
4. **块内越界与首块过冲换盆（1.10–1.11，第 11 页）**：向外步速受 $D\eta$ 控制时 $\eta<(R-x_0)/(DS)$ 保安全。分段阈值模型（$-1<r<0$，起点 $-b$，过 $R$ 后改追 $L$）的首块越界门槛为 $\eta_{\mathrm{exit}}=C_S((-r-R/b)/(1-r))$；两组仅首块步长不同（0.10 vs 0.11）、后续完全一致时可分道趋向 0 与 1。Lean：`safe_block`、`forced_exit`、`gate_cut`、`no_escape`、`capture`、`pulse_selection`、`anchor_barrier`。
5. **三门槛统一排序与有限视野概率守卫（1.12–1.13，第 12–13 页）**：在块进展坐标 $d=1-(1-\eta h)^S$（$p=1-r>0$）下，谱阈值 $D_{\mathrm{spec}}=2/p$、噪声阈值 $D_{\mathrm{noise}}=2pt/(1+p^2t)$、过冲阈值 $D_{\mathrm{exit}}=(1+R/b)/p$ 全部产出 $1/S$ 标度，单看斜率不能辨因；加大批量仅松动 $D_{\mathrm{noise}}$ 而移不动 $D_{\mathrm{exit}}$。对 $N$ 轮次高斯尾界，分配 $\tau R$ 给漂移与 $(1-\tau)R$ 给方差得 $\eta\le\min\{\frac{\tau R}{DS},\,\frac{(1-\tau)^2R^2B}{2KS\log(2N/\delta)}\}$。Lean：`response_coordinate`、`joint_noise`、`joint_exit`、`which_first`、`boundary_guard`、`split_budget`。

## 第 2 章 教师附近的吸引盆如何存在和消失

[本章正文](basin.tex) · [预热入球](entry.tex) · [TeacherBasin](lean4/Paper1Theory/TeacherBasin.lean) · [BasinEntry](lean4/Paper1Theory/BasinEntry.lean)

- **2.1–2.2 完全匹配中心与步长条件（第 15–16 页）**：逐前缀可实现点 $c$ 满足 $F(x,c)\equiv 0$、$\Gamma(c)=0$。在 $\mu I\preceq H(c)\preceq MI$ 下，连续流、单步刷新与 $S$ 步复用均存在显式吸引半径 $\mathcal{R}(R,b,K)=Rb/(b+2KR)$（复用需联合 Hessian 光滑常数 $L_B$）。即便完全可实现，概率坐标伯努利模型在临界步长 $\eta=1/2$ 处仍不收缩。Lean：`matched_gradient`、`teacher_flow`、`teacher_step`、`teacher_blocks`、`boundary_no_return`。
- **2.3 不可实现残差下的生存界（第 16 页）**：离线最优 $c$ 上线产生释放漂移 $b=G(c)$。若半径 $r$ 内梯度割线误差 $\delta<\mu$ 且 $\Vert b\Vert<(\mu-\delta)r$，则球内存在唯一在线零点 $z$ 满足 $\Vert z-c\Vert\le\Vert b\Vert/(\mu-\delta)$；反之 $\Vert b\Vert>(\Vert A\Vert+\delta)r$ 排除球内零点。Lean：`residual_survival`、`residual_blocks`、`no_nearby_zero`。
- **2.4 16-token 不可实现反例（第 17 页）**：全支撑、固定长度、全词表 FKL 共享单概率模型中，冻结响应为 $m(w)=1/16+3w/4$，教师库最优 $49/64$，但在线唯一自洽点仅为 $1/4$；任意有限复用块释放后均单调滑回 $1/4$。Lean：`offline_unique`、`only_root`、`collapse`、`projection_descent`。
- **2.5–2.6 单双稳判据与保守预热步数（第 17 页）**：一维保序映射双稳须有双向受扰回返与中间排斥根，有限时间平台不足以证双稳；离线收敛至 $\rho_F^KR_F\le r-b_F-\Delta$ 给出保守入球步数。Lean：`attracts_iff`、`intervening_root`、`BasinEntry.offline_entry_and_contraction`、`nRho_sufficient`。

<a id="routing"></a>

## 第 3 章 共享路由、长度和跨界

![Möbius 长度放大改写根数与真实 Qwen3 Math5 权重压缩](figures/fig_03_mobius_length_and_folds.png)

> **案例 2**：同一多数门（$a=0.58,r=0.98$）在 `seq-mean`（$\kappa=1$）下全局单稳唯一高根，`token-mean`（$\kappa=8$）长出双稳三根，$\kappa=32$ 时高根消失；右图 49,280 条 Math5 回答中，`Base Cold u640` 在 $\kappa=40.2\times$ 下停机份额压至 `0.023%`，`Inst u32` 保有 `1.35%` 并自恢复。

[路由模型](routing.tex) · [长度相图](length.tex) · [停机](stopping.tex) · [自由门](exposure.tex) · [Bistability](lean4/Paper1Theory/Bistability.lean) · [Thm1Extensions](lean4/Paper1Theory/Thm1Extensions.lean) · [Thm1LLM](lean4/Paper1Theory/Thm1LLM.lean) · [Stopping](lean4/Paper1Theory/Stopping.lean) · [StrictCompletion](lean4/Paper1Theory/StrictCompletion.lean)

- **3.1–3.2 三取二多数门与跨损失重算（第 19–20 页）**：访问率 $m(x)=3x^2-2x^3$、FKL 速度 $a+dm(x)-x$ 出现两稳一斥须 $d>2/3$ 且极值异号，预热时间须严格大于 $\log[(z-x_0)/(z-x_c)]$；上线换 RKL 时峰值条件变为 $d_R>8/3$，中根上移（例中 `0.4314 → 0.4762`），必须按上线规则定界。Lean：`Bistability.three_roots_of_bistable`、`warmup_threshold_gt`、`hasDerivAt_F_R`。
- **3.3–3.5 一般门、高维协作盒与递归多数门（第 23–25 页）**：$d\max m'>1$ 仅保证漂移上升段，不保证三根（如 $m=x^L$ 仅单根）。高维正耦合 $T_i(x)=a_i+\sum_j D_{ij}m_j(x_j)$ 由 $T(u)\le u<v\le T(v)$ 给出两个不变盒；$h$ 层递归多数门中心导数 $(3/2)^h$，沿对角线严格越过 $x_c=1/2$ 的最少步数为 $K^\star=1+\lfloor\log[(z-x_c)/(z-x_0)]/\log(1-\eta_{\mathrm{off}})\rfloor$。Lean：`Thm1Extensions.sharp_gain`、`power_no_three`、`reuse_traps`、`majority_lift`、`equal_weight_threshold`。
- **3.6–3.8 长度幂权 $L^\alpha$、最优指数与暂态暴跌（第 26–27 页）**：按 $L^\alpha$ 加权使好支份额变形为 $m/[m+\gamma_\alpha(1-m)]$（$\gamma_\alpha=\kappa^\alpha$）。在目标 $(0.58,0.98)$ 下，FKL 双稳区为 $\gamma\in(7.045,11.262)$、RKL 为 $(19.428,53.576)$，超过右折点高根彻底消失。结合偏差–方差代价 $C(w-w_1)^2+V_Gw^2+V_B(1-w)^2$ 与首折点安全裕量可闭式解出投影最优指数 $\alpha^*$；衰减冲击 $b\mu^n$ 下单稳系统必恢复，仅一次暴跌不足以证双稳。Lean：`Thm1LLM.seq_global`、`warp_bistable_cert`、`UnifiedBridge.length_optimum`、`shock_limit`。

![相同有效目标下两种 KL 的长度分岔图](figures/opd-loss-folds.png)

<a id="stopping"></a>

- **3.9–3.11 停机梯度消失、独立时钟与顺序曝光（第 28–31 页）**：给全部 EOS token 加统一偏置，FKL 负梯度为 $t-s$，RKL 负梯度为 $s(1-s)[\ell(t)-\ell(s)-\Delta]$；当 $s\to 0$ 时前者趋于 $t>0$，后者**消失为零**。严格分恒等于原始判对率减答对未停率（`Base u320` 冷暖差中 `84.46%` 为答对未停减少）。无共享独立树中累计访问决定学习时钟，顺序开闸把深度 $D$ 的指数时间 $(b/a)^D$ 降至线性 $\log 2+D(1-a)$（3.10–3.11 为解析推导）。Lean：`Stopping.hasDerivAt_eos_fkl`、`hasDerivAt_eos_rkl`、`rkl_stop_deriv_tendsto`、`StrictCompletion.strict_eq_raw_sub_unfinished_prob`。

## 第 4 章 预热之后怎样留住收益

![不可实现教师吸引盆破坏与 β-锚定甜点窗口](figures/fig_02_teacher_basin_and_anchor.png)

> **案例 3**：16-token 反例中，持续混入教师比例 $\beta$ 将均衡沿 $z(\beta)=\frac{4+45\beta}{16(1+3\beta)}$ 拉向教师投影（$\beta=0.5$ 恢复 80%）；右图展示共享容量部署税与安全甜点窗口 $(\beta_{\min},\beta_{\max})=(1/5,1/3)$，解释为何 50/50 混合（`TM`）常损部署表现。

[锚定正文](anchor.tex) · [TeacherAnchor](lean4/Paper1Theory/TeacherAnchor.lean)

- **4.1–4.2 临界锚定比例与边界触发守卫（第 33–34 页）**：混入教师比例 $\beta$ 将在线释放漂移与反馈同步缩为 $1-\beta$，保护半径 $r$ 的充分阈值为 $\beta_{\mathrm{crit}}(r)=[D_0]_+/([D_0]_++P_T)$（$D_0=\Vert b\Vert-(\mu-e)r,\,P_T=(\nu-d)r$）；若按 token 拼接求平均，真实比例为教师有效 token 占比。仅在出界风险处触发的自适应守卫下界为 $\beta\ge[s-r]_+/([s-r]_++r-t)$。Lean：`margin_iff`、`anchor_survival`、`token_mean`、`guard_iff`、`guarded_path`。
- **4.3–4.4 周期交替、撤锚与部署甜点窗口（第 34–35 页）**：周期交替在线步与教师步收敛至锯齿吸引子 $1/4<q<p<49/64$，即使 1:1 交替其高点也不等于常量 $\beta=1/2$；撤锚后立刻单调滑回。考虑部署二次风险变化 $kt^2-2at$（位移比 $t=\beta/[1-(1-\beta)\rho]$），反解 $\beta(t)=(1-\rho)t/(1-\rho t)$ 得同时满足距教师 $<r$ 与风险增量 $<\tau$ 的精确甜点窗口 $(\beta_{\min},\beta_{\max})$。Lean：`periodic_attractor`、`equal_duty_not_equal`、`release`、`combined_window`、`optimal_anchor`。

<a id="pair"></a>

## 第 5 章 学生能接住多少，轨迹风险又是多少

[共享容量与前缀树](pair.tex) · [方差证明](variance.tex) · [PairAndRollout](lean4/Paper1Theory/PairAndRollout.lean) · [RiverValleyNTK](lean4/Paper1Theory/RiverValleyNTK.lean)

- **5.1–5.3 可实现投影、十倍反例与全支撑覆盖冲突（第 37–38 页）**：平方风险降幅精确分解为容量上限减优化残差 $\Vert P_Uh\Vert^2-\Vert P_Uh-x\Vert^2$。两组前缀共享参数时，两位教师可具有完全相同的初始逐前缀 RKL $L_0$，最优可降幅却相差精确 **10 倍**（$L_0$ vs $L_0/10$）。在互补教师下，向等权部署库加入任意正权重不平衡教师样本（哪怕全支撑、$\Gamma=0$）都会严格恶化部署 RKL。Lean：`riskSplit`、`tenfoldKL`、`coverageConflict`。

<a id="coverage"></a>

- **5.4–5.5 前缀树覆盖证书与 Per-Token 方向反转（第 38–39 页）**：由链式法则，整条轨迹 KL 等于按分子策略访问率加权的各层条件 KL 之和。定义深度 $d$ 质量缺口 $E_C=\sum_h[p_d(h)-C\nu_d(h)]_+$，截断阈值 $\tau$ 将轨迹风险拆为超尾部分、缺口贡献 $\tau E_C$ 与重叠区乘 $C$ 上界。仅需两步反例即可证：学生 B 的 per-token RKL 低于学生 A（`0.254 < 0.335`），真实轨迹总 RKL 却更高（`0.495 > 0.368`）；仓内历史重放中 RKL `u0→u944` 的 per-token 均值从 `0.4048` 降至 `0.2141`，累计轨迹 KL 却随均长（`1,767 → 5,719`）暴涨至 `1,278.0 nats`。Lean：`chainKL`、`treeCoverage`、`trajectoryCertificate`、`empiricalESS`。

<a id="hankel"></a>

- **5.6–5.8 四点 Hankel 检验与全词表方差消减边界（第 39–42 页）**：无误差静态非负衰减谱在等距四读数上必满足相邻降幅 $xz-y^2\ge 0$；违背时的最小最大修复量为 $\epsilon_*=(y^2-xz)/[2(x+2y+z)]$（41 对 16 步窗中 `119/244` 组递减段违背）。固定前缀下全词表 FKL 相对采样标签 CE 严格消去条件标签协方差（5.7）；但自回归整批上旧标签改变后续前缀与随机长度分母，该 Rao-Blackwell 结论失效（5.8，解析推导）。Lean：`hankelIdentity`、`hankelPSD`、`repairMinimum`、`pronyTwo`。

<a id="scaling"></a>

## 第 6 章 吸收速度如何随训练改变

![静态谱耗尽 SFT vs RL 序与在线占有率路由倒 U 加速](figures/fig_04_dynamic_alpha_and_routing.png)

> **案例 4**：左图为单调似然比谱序定理（`+SFT` 慢尾残余恒大于 `RL`，对应 41 对 `u320` 中位数 `16.73%` vs `4.59%`）；右图为在线路由构造，哪怕所有固定库斜率严格递减，在线曲线仍可现超 `3.0` 的倒 U 表观加速峰。

[谱与动态指数](scaling.tex) · [DynamicAlpha](lean4/Paper1Theory/DynamicAlpha.lean) · [UnifiedTheory](lean4/Paper1Theory/UnifiedTheory.lean) · [NonStationaryScaling](lean4/Paper1Theory/NonStationaryScaling.lean)

记相对速率 $h=-L'/L$、局部指数 $\alpha_{\mathrm{loc}}=th$、对数曲率 $\kappa=-t\alpha_{\mathrm{loc}}'$：

- **6.1–6.3 有限频带幂律、谱耗尽与 MLR 谱序（第 43–44 页）**：速率 $k^{-a}$、能量 $k^{-b}$ 产出指数 $(b-1)/a$，有限几何频带即产生上下界夹逼的幂律窗。固定谱满足 $h'=-\operatorname{Var}_t(r)\le 0$，但 $\kappa=t(t\operatorname{Var}_t(r)-\mathbb{E}_tr)$ 允许每步变慢与 log-log 变陡并存；加地板 $F$ 后斜率乘 $q=S/(S+F)$。当快源与慢源满足单调似然比 $(a_ib_j-a_jb_i)(r_j-r_i)\ge 0$ 时，任意有限预算 $t>0$ 恒有 $L_a>L_b$ 且 $\alpha_a<\alpha_b$。Lean：`RiverValleyNTK.continuum`、`UnifiedTheory.spectral_window`、`fixed_rate`、`floor_law`、`source_order`。
- **6.4–6.5 核旋转阈值与训练/留出反号曲率（第 45 页）**：时变核 $e'=-K(t)e$ 令 $h'=(2\langle e,K'e\rangle-4\Vert Ke-me\Vert^2)/\Vert e\Vert^2$，仅当残差方向的核对齐增速超过快模态耗尽方能真实加速。留出集含正交地板 $F$ 时，训练曲率为 $-rt<0$，留出曲率在 $rtF>F+S$ 后翻正（41 对中 `29` 对同时满足训练变陡与留出变平）。Lean：`rotating_rate`、`alignment_threshold`、`memory_split`、`training_tail`、`held_tail`。
- **6.6–6.7 在线路由倒 U 峰与排斥分界噪声放大（第 45–46 页）**：在线局部指数分解为固定访问条件降速项与访问率路由项之和；即便任意固定混合均满足 $\alpha_{\rm static}=1/(1+t)\downarrow$，路由项仍可制造超过 `3.0` 的倒 U 峰（须用 2×2 交叉评分表分解）。排斥分界 $y_{j+1}=\lambda y_j+S(\mu+\xi_j)$（$\lambda>1$）将有效独立批数永久封顶于 $N_J<\frac{\lambda+1}{\lambda-1}$（如 $\lambda=1.2$ 封顶 `11`），由 Cantelli 界给出终点守卫。Lean：`online_split`、`routing_peak`、`crossed_split`、`UnifiedBridge.geometric_count`、`cantelli`、`terminal_guard`。

<a id="clock"></a>

## 附录 B 优化器时钟与移动河谷（Paper 2 预备）

[时钟公式](clock.tex) · [跟踪与协方差](lyapunov.tex) · [NonStationaryScaling](lean4/Paper1Theory/NonStationaryScaling.lean)

在 $x=\log u,y=\log\eta$ 坐标下，$L=F+S_0+N$（$S_0=Ae^{-a(x+py)}$）的局部时钟比为 $p-(N_y-pN_x)/(aS_0-N_x)$，常数地板消去但噪声/超额改变表观时钟压缩（`NonStationaryScaling.clock` 给出双点精确判据 $p_{01}<1\iff k_0<k_1$）。移动谷底误差 $e_{j+1}=re_j-d$ 具稳态滞后 $-d/(1-r)$，复用 $S$ 次的块方差为 $v(1-r^S)/(1+r^S)$。Lean：`UnifiedTheory.clock_ratio`、`RiverValleyNTK.variance_limit`。

<a id="hong"></a>

## 相关文献全景与投稿边界（29 篇书目核对）

### 最接近先例：Hong 等人（2026，arXiv:2611.08016）

Hong 等人[^hong26]将教师信号拆为单步**转换（conversion）**与祖先动作的下游**广播（broadcast）**，并在 §3.3–3.4 讨论访问变化与离线准备。本书明确承认这两项先例，并向前推进至**多轮闭环不动点、稳定域与撤锚归宿**：

| 比较维度   | Hong 等人（2026）        | 本书新增量与可检判据                                                                                            |
| ---------- | ------------------------ | --------------------------------------------------------------------------------------------------------------- |
| 响应与反馈 | §3.1–3.2 单步转换分解    | 1.2 隐函数最优点响应 $\mathcal{G}=w(1-w)b_w^\top H_w^{-1}c_w$ 与任意有限 $S$ 共享的 $+1$ 分岔条件               |
| 路由与斜率 | §3.3 条件/访问率一阶拆分 | 6.6 对数时间归一化与固定全减速下的倒 U 峰构造，及 2×2 交叉评分表分解                                            |
| 离线准备   | §3.4 图 8 观察延迟收益   | 第 2–4 章严格区分跨盆阈值 $K^\star$、16-token 不可实现回落、持续锚定窗 $(\beta_{\min},\beta_{\max})$ 与撤锚定律 |

### 六大文献脉络边界速览

1. **决策依赖分布与异步塌缩**：Perdomo 等[^perdomo20]、Mendler-Dünner 等[^mendler20]、Miller 等[^miller21]、Drusvyatskiy & Xiao[^drusvyatskiy23] 与 Anagnostides 等[^anagnostides26] 建立 performative prediction 的自洽点与复杂度框架；Song 等[^song26] 在带重要性采样的异步 GRPO 中报告 $S\eta$ 塌缩。本书 1.6–1.13 在无重要性采样的全词表 OPD 中给出强反相 $1/S$ 精确门槛、2-token 构造及谱/噪声/过冲三界排序。
2. **自生成蒸馏、失败机制与长度归约**：DAgger[^ross11]、MiniLLM[^gu24]、GKD[^agarwal24] 建立在策略采样与混合数据先例；Zhang 等[^zhang26]、Zhao 等[^zhao26]、Shen 等[^shen26] 分析采样失配、信号消失与低维几何；Ding 等[^ding26] 引入 $L^{\alpha-1}$ 幂权族。本书将其接入闭环根数相图（3.6–3.7）、EOS 梯度消失（3.9）与树覆盖证书（5.4）。
3. **单调动力系统与多数门**：Hirsch[^hirsch85]、Smith[^smith95]、Angeli & Sontag[^angeli04]、Tarski[^tarski55] 与 O'Donnell[^odonnell14] 提供序保持与布尔放大工具；3.1–3.5 将其落实为具体自回归共享权重模型与显式步数阈值。
4. **师生配对与蒸馏缩放**：Stanton 等[^stanton21] 与 Busbridge 等[^busbridge25] 揭示保真度与精度分离及平均缩放律；5.1–5.3 补充同初始 KL 下的十倍可降幅反例与全支撑覆盖冲突。
5. **核谱动力学与特征学习**：Bordelon/Canatar/Pehlevan 系列[^bordelon20][^canatar21][^atanasov22][^bordelon25]、Velikanov & Yarotsky[^velikanov21] 与 Malladi 等[^malladi23] 建立核谱学习曲线与静默对齐；5.6 与 6.1–6.6 给出四点 Hankel 否决、核旋转瞬时加速充要条件与训练/留出反号曲率。
6. **SFT 与 RL 教师差异**：Shenfeld 等[^shenfeld25] 与 Mukherjee 等[^mukherjee25] 研究 RL 遗忘与参数稀疏度；6.3 以谱质量比单调性（MLR）刻画教师函数残差与学生算子的对齐次序。

## 复核入口

- **LaTeX 专著检查**：在本目录执行 `make check`（有缓存时加 `TECTONIC_FLAGS='--only-cached --reruns 4'`）。
- **Lean 4 形式化构建**：`lean4/` 目录共 18 个模块。在 `lean4/` 目录运行 `lake build Paper1Theory` 可统一构建 `Paper1Theory.lean` 导入的 9 个轻量核心模块（含 `UnifiedBridge`、`NonStationaryLR` 与新合入的 `NonStationaryScaling`）；其余 9 个独立 `module` 文件（`DynamicAlpha`、`OPDThermodynamics`、`PairAndRollout`、`RiverValleyNTK`、`TeacherAnchor`、`TeacherBasin`、`Thm1Extensions`、`Thm1LLM`、`UnifiedTheory`）可按 `lake build Paper1Theory.<Module>` 或 `lake env lean Paper1Theory/<Module>.lean` 单独核验。含 `#print axioms` 的 12 个模块均仅依赖 `propext`、`Classical.choice`、`Quot.sound`。

### 参考文献

[^hong26]: G. Z. Hong et al. Learning Dynamics of On-Policy Distillation. arXiv 2026. [arXiv:2611.08016](https://arxiv.org/abs/2611.08016)

[^perdomo20]: J. C. Perdomo et al. Performative Prediction. ICML 2020. [arXiv:2002.06673](https://arxiv.org/abs/2002.06673)

[^mendler20]: C. Mendler-Dünner et al. Stochastic Optimization for Performative Prediction. NeurIPS 2020. [arXiv:2006.06887](https://arxiv.org/abs/2006.06887)

[^miller21]: J. Miller et al. Outside the Echo Chamber: Optimizing the Performative Risk. ICML 2021. [arXiv:2102.08570](https://arxiv.org/abs/2102.08570)

[^drusvyatskiy23]: D. Drusvyatskiy, L. Xiao. Stochastic Optimization with Decision-Dependent Distributions. MOR 2023. [arXiv:2011.11173](https://arxiv.org/abs/2011.11173)

[^anagnostides26]: I. Anagnostides et al. On the Computational Complexity of Performative Prediction. arXiv 2026. [arXiv:2601.20180](https://arxiv.org/abs/2601.20180)

[^song26]: J. Song et al. Scaling Laws for Collapse in Asynchronous GRPO. arXiv 2026. [arXiv:2607.01083v3](https://arxiv.org/abs/2607.01083v3)

[^ross11]: S. Ross, G. J. Gordon, J. A. Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS 2011. [arXiv:1011.0686](https://arxiv.org/abs/1011.0686)

[^gu24]: Y. Gu et al. MiniLLM: On-Policy Distillation of Large Language Models. ICLR 2024. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)

[^agarwal24]: R. Agarwal et al. On-Policy Distillation of Language Models. ICLR 2024. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)

[^zhang26]: X. Zhang et al. When Students Fail to Learn from Teachers: Learning Dynamics of OPD. arXiv 2026. [arXiv:2611.27125](https://arxiv.org/abs/2611.27125)

[^zhao26]: L. Zhao et al. Why On-Policy Distillation Sometimes Fails: Vanishing Learning Signals. arXiv 2026. [arXiv:2610.11247](https://arxiv.org/abs/2610.11247)

[^shen26]: Z. Shen et al. On the Geometry of On-Policy Distillation. arXiv 2026. [arXiv:2606.07082](https://arxiv.org/abs/2606.07082)

[^ding26]: F. Ding et al. On the Impossibility of Unbiased and Length-Invariant Policy Optimization with Outcome Rewards. arXiv 2026. [arXiv:2607.23364](https://arxiv.org/abs/2607.23364)

[^hirsch85]: M. W. Hirsch. Systems of Differential Equations Which Are Competitive or Cooperative. II. SIAM J. Math. Anal. 1985.

[^smith95]: H. L. Smith. Monotone Dynamical Systems. AMS 1995.

[^angeli04]: D. Angeli, E. D. Sontag. Multi-Stability in Monotone Input/Output Systems. Syst. Control Lett. 2004.

[^tarski55]: A. Tarski. A Lattice-Theoretical Fixpoint Theorem and Its Applications. Pacific J. Math. 1955. [DOI](https://doi.org/10.2140/pjm.1955.5.285)

[^odonnell14]: R. O'Donnell. Analysis of Boolean Functions. Cambridge Univ. Press 2014. [DOI](https://doi.org/10.1017/CBO9781139814782)

[^stanton21]: S. Stanton et al. Does Knowledge Distillation Really Work? NeurIPS 2021. [arXiv:2106.05945](https://arxiv.org/abs/2106.05945)

[^busbridge25]: D. Busbridge et al. Distillation Scaling Laws. ICML 2025. [arXiv:2502.08606](https://arxiv.org/abs/2502.08606)

[^bordelon20]: B. Bordelon, A. Canatar, C. Pehlevan. Spectrum Dependent Learning Curves in Kernel Regression and Wide Neural Networks. ICML 2020. [arXiv:2002.02561](https://arxiv.org/abs/2002.02561)

[^canatar21]: A. Canatar, B. Bordelon, C. Pehlevan. Spectral Bias and Task-Model Alignment Explain Generalization. Nature Comm. 2021. [arXiv:2006.13198](https://arxiv.org/abs/2006.13198)

[^velikanov21]: M. Velikanov, D. Yarotsky. Universal Scaling Laws in the Gradient Descent Training of Neural Networks. NeurIPS 2021. [arXiv:2105.00507](https://arxiv.org/abs/2105.00507)

[^atanasov22]: A. Atanasov, B. Bordelon, C. Pehlevan. Neural Networks as Kernel Learners: The Silent Alignment Effect. ICLR 2022. [arXiv:2111.00034](https://arxiv.org/abs/2111.00034)

[^malladi23]: S. Malladi et al. A Kernel-Based View of Language Model Fine-Tuning. ICML 2023. [arXiv:2210.05643](https://arxiv.org/abs/2210.05643)

[^bordelon25]: B. Bordelon, A. Atanasov, C. Pehlevan. How Feature Learning Can Improve Neural Scaling Laws. ICLR 2025. [arXiv:2409.17858](https://arxiv.org/abs/2409.17858)

[^shenfeld25]: I. Shenfeld, J. Pari, P. Agrawal. RL's Razor: Why Online Reinforcement Learning Forgets Less. arXiv 2025. [arXiv:2509.04259](https://arxiv.org/abs/2509.04259)

[^mukherjee25]: S. Mukherjee et al. Reinforcement Learning Finetunes Small Subnetworks in Large Language Models. arXiv 2025. [arXiv:2505.11711](https://arxiv.org/abs/2505.11711)
