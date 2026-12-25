# Paper 1 理论总览：原生算子、同步复用动力学与纯分布匹配边界

2026-12-25 更新 · [英文专著源码](theory_main.tex) · [中文专著导读](THEORY_GUIDE_ZH.md) · [Lean 4 形式化库](lean4/Paper1Theory.lean) · [离线预热实验总览](../../../experiments/offline-fkl-warmup/README.md) · [实验报告索引](../reports/INDEX.md)

本页作为 Paper 1 理论线的单一事实源（SSOT），整合了双参数原生闭环算子理论、同步刷新与数据复用 $(M,E)$ 统一动力学、OPD 主流加权与截断方法的四层算子分类、纯分布匹配链式法则与 `Thinking-30B` 来源切换决策矩阵，以及经 2026-12-24/25 全量日志复算与战略审计后钉死的**已证伪/已取代论断登记表**。完整定理分章导读与 29 篇书目对照见 [中文专著导读](THEORY_GUIDE_ZH.md)；形式化证明统一收口于 [Lean 4 库目录](lean4/Paper1Theory.lean)（共 18 个模块，其中 `Paper1Theory.lean` 直接导入并构建含 `NonStationaryScaling` 在内的 9 个轻量核心模块，其余 9 个独立 `module` 文件按模块单独构建）。

---

<a id="operator"></a>

## 1. 双参数原生闭环算子理论

在在线策略蒸馏（On-Policy Distillation, OPD）中，把**生成前缀的参数 $x$** 与**接受监督的参数 $y$** 解耦是分析非稳态闭环的唯一干净入口。设提示服从固定分布，在前缀 $h$ 上教师分布为 $q_h$、学生分布为 $p_{y,h}$，单步条件损失为全词表前向或反向 KL（$\ell_F(y;h)=\mathrm{KL}(q_h\Vert p_{y,h})$、$\ell_R(y;h)=\mathrm{KL}(p_{y,h}\Vert q_h)$），生成者 $x$ 诱导前缀访问测度 $d_x$（按 token 归约时 $d_x(A)=\mathbb{E}_x[\sum_{i\le L}\mathbf{1}_{h_i\in A}]/\mathbb{E}_x L$），定义双参数总体梯度场与对角在线场：

$$
F(x,y)=\mathbb{E}_{d_x}\!\left[\nabla_y\ell(y;h)\right],\qquad G(\theta)=F(\theta,\theta).
$$

固定来源（stationary，如离线教师池或冻结初始学生池 $S_0$）满足 $d_x\equiv\nu$、$\partial_1 F\equiv 0$；在线刷新（non-stationary）每轮改用当前学生生成前缀，梯度对采样者停梯度，但跨轮仍形成闭环反馈。在对角点 $(\theta,\theta)$ 定义学习者曲率 $H=\partial_2 F$、生成者反馈 $\Gamma=\partial_1 F=\mathbb{E}_{d_\theta}[g(\theta,h)\nabla\log d_\theta(h)^\top]$、总雅可比 $J_G=H+\Gamma$，以及坐标无关的**原生闭环响应算子**（在 $G(\theta_\star)=0$ 且 $\det H\ne 0$ 处）：

$$
\mathcal{K}(\theta_\star)=-H(\theta_\star)^{-1}\Gamma(\theta_\star)=\mathrm{d}Y(\theta_\star),
$$

其中 $Y(x)$ 为冻结方程 $F(x,Y(x))=0$ 的隐函数响应支。该算子满足四条核心结构定理：

1. **有限复用分岔不变性（Native Theorem 1）**：每轮冻结生成者 $x$ 并以步长 $\eta$ 连续更新 $S$ 步，外层块雅可比为 $M_S=P^S+(I-P^S)\mathcal{K}$（$P=I-\eta H$），严格满足

$$
\det(I-M_S)=\det(I-P^S)\det(I-\mathcal{K}),\qquad \ker(I-M_S)=\ker(I-\mathcal{K})=\ker J_G\quad(\det(I-P^S)\ne 0).
$$

对任意有限复用步数 $S\ge 1$，静态折叠（$+1$ 特征值）条件完全由 $\mathcal{K}$ 决定，不需要任何低秩假设；若 $\rho(P)<1$，则 $S\to\infty$ 时 $M_S\to\mathcal{K}$。

2. **固定正定预条件不变性（Native Theorem 2）**：对任意固定对称正定预条件矩阵 $D\succ 0$，冻结步算子 $P_D=I-\eta DH$ 保持完全相同的分解 $I-M_{S,D}=(I-P_D^S)(I-\mathcal{K})$，无需 $D$ 与 $H$ 可交换。真实 AdamW 中，只要保持二阶矩连续正定、无权重衰减，静态折叠方程仍由 $G=0$ 决定，但动量 $\beta_1$ 会改变 $-1$ 振荡阈值（标量下 $\eta d(1-\beta_1)j=2(1+\beta_1)$），而解耦权重衰减 $\lambda_{\rm wd}>0$ 会移动平衡点至 $D_\star G(\theta_\star)+\lambda_{\rm wd}\theta_\star=0$。
3. **秩一约化与组内漂移误差界（Native Proposition 3）**：当采样律为两固定分布的凸组合 $d_x=w(x)d_G+(1-w(x))d_B$ 时，$\mathcal{K}$ 至多秩一，唯一非零特征值为标量反馈增益 $\mathcal{G}=w(1-w)b_w^\top H_w^{-1}c_w$；若组内分布亦随 $x$ 漂移产生额外项 $E$ 且白化范数 $\delta=\Vert H_w^{-1/2}EH_w^{-1/2}\Vert_2<1$，则 $|\mathcal{G}_E-\mathcal{G}|\le w(1-w)\sqrt{(c_w^\top H_w^{-1}c_w)(b_w^\top H_w^{-1}b_w)}\,\delta/(1-\delta)$。
4. **可实现极限与三项免求逆探针**：若逐前缀可精确匹配教师（$p_{\theta_\star,h}=q_h$），则逐项梯度 $g(\theta_\star,h)=0$，所有来源共享该零点且 $\Gamma(\theta_\star)=0$。在不可实现的大模型检查点上，无需显式求逆 $H^{-1}$，可通过同检查点同方向双侧微扰（评分端微扰测 $Hv$、生成端微扰刷新测 $\Gamma v$，实现见 [native_operators/](../../../../research/studies/native_operators/)）分别核验有符号反馈比、双向换源代价和固定库交叉评分斜率。

---

<a id="sync-reuse"></a>
<a id="regimes"></a>

## 2. 同步刷新与数据复用 $(M,E)$ 统一动力学

为将 Vanilla OPD、MirrorOPD reuse $S$、Fresh Lazy OPD、PPO 多批多轮与 Semi-OPD 纳入同一坐标系，引入两个独立时钟：**同步周期内采样的独立新批数 $M$** 与**每批数据的复用次数 $E$**，每轮同步总内步数为 $U=ME$。

| 算法 / 训练协议                 | $(M, E)$ 参数化         | 退化极限与机制特征                                              |
| ------------------------------- | ----------------------- | --------------------------------------------------------------- |
| 标准在线蒸馏（Vanilla OPD）     | $M=1,\,E=1$             | 每步刷新生成策略，每批只用一次（总步 $U=1$）                    |
| MirrorOPD reuse $S$             | $M=1,\,E=S$             | 单批反复更新 $S$ 次后同步，刷新与复用的时间尺度耦合             |
| 新批延迟刷新（Fresh Lazy OPD）  | $M>1,\,E=1$             | 每步换新批但延迟 $M$ 步才同步生成策略，解耦样本新鲜度与策略刷新 |
| PPO 多批多轮                    | $M>1,\,E>1$             | 批优先或遍优先复用同一生成快照的 $M$ 批数据                     |
| 固定 $S_0$（Semi-OPD / 离线池） | $M=\infty$ 或永久不刷新 | 生成者锁定在 $x_0$，总体上 $\Gamma\equiv 0$，保留有限池经验方差 |

![同步刷新与数据复用统一机制及协议映射](figures/unified-sync-reuse/fig1_coupled_mechanism_protocols.png)

### 2.1 确定性总体复谱相图

在平衡点附近线性化 $F(x,y)=Hy+\Gamma x$（$H$ 可逆，令 $A=H+\Gamma$），一个同步周期执行 $U=ME$ 步总体梯度下降得到 $M_U=P^U+(I-P^U)\mathcal{K}$。

- **逐步刷新（$U=1$）**：严格稳定当且仅当 $A$ 的全部特征值 $\lambda$ 满足 $\operatorname{Re}\lambda>0$ 且 $\eta<\min_\lambda 2\operatorname{Re}\lambda/|\lambda|^2$。
- **周期刷新（$U\ge 2$，共同模态 $H=hI,\,\mathcal{K}=kI$）**：令 $z=\eta h$，块乘子为 $m_U(z,k)=(1-z)^U+[1-(1-z)^U]k$。强反相反馈 $k<-1$（对应一维记号 $r<-1$）时，令 $q=(-1-k)/(1-k)\in(0,1)$，从零出发的首次失稳阈值按 $1/U$ 收缩：

$$
\eta_c(U)=\frac{1-q^{1/U}}{h},\qquad \lim_{U\to\infty}U\eta_c(U)=\frac{1}{h}\log\frac{1-k}{-1-k}.
$$

当 $k$ 取虚数或复数（非对称反馈旋转）时，稳定域可分裂为多段区间；且存在精确二维非交换反例（$H=\begin{pmatrix}1 & 3/4\\ 3/4 & 1\end{pmatrix}$），满足 $U=1$ 在 $\eta=1$ 下发散，而偶步延迟刷新 $U=2j$ 反而严格收缩。

![复反馈谱上的确定性稳定相图](figures/unified-sync-reuse/fig2_phase_diagram_complex_k.png)

### 2.2 有限样本随机动力学与 $(M,E)$ 解耦

总体确定性动力学只依赖乘积 $U=ME$，但引入每批有限样本随机误差 $\xi_m$（批次间独立、批内固定复用 $E$ 次）后，$M$ 与 $E$ 彻底分化：

1. **批内误差相干放大**：同批复用 $E$ 次使该批采样噪声在参数上线性叠加，稳态方差相对每步独立重抽被放大至 $R(E,a)=\frac{1+a}{1-a}\frac{1-a^E}{1+a^E}$（小步长极限 $R\to E$）。因此保持总步数 $U=ME$ 不变，用 Fresh Lazy（增大 $M$、令 $E=1$）替代单批高复用（$M=1,E=U$），在不改变确定性反馈乘子的前提下可将随机方差天花板压低约 $E$ 倍。
2. **三项稳定界排序**：在单轮相对进展坐标 $d=1-(1-\eta h)^U$ 下，谱失稳 $D_{\rm spec}=2/(1-k)$、稳态噪声预算 $D_{\rm noise}$ 与首块过冲换盆 $D_{\rm exit}$ 全部通过 $C_U(1-D)$ 反解出 $1/U$ 标度。仅观测到 $\eta_{\max}\propto 1/S$ 无法单凭斜率区分成因，必须配对改变批量 $B$ 与复用 $E$ 加以鉴别。

![(M,E) 解耦、最大步长与随机方差天花板对比](figures/unified-sync-reuse/fig3_me_decoupling_eta_max_variance.png)

![仓内实证综合：稳态与非稳态反馈、复用与来源切换证据](figures/unified-sync-reuse/fig4_empirical_evidence_synthesis.png)

---

<a id="taxonomy"></a>

## 3. OPD 主流加权与截断方法的四层算子分类

面对大量提出“改目标加权、截断或桥接采样”的 OPD 变体（共梳理 26 种方法），不能笼统地将所有加权算法都解释为“等效降学习率”。基于双参数算子方程，这些方法严格落入**四个不同干预层次**，对应完全不同的数学性质与失效边界：

| 干预层次                       | 数学改造对象                               | 代表方法                                                                             | 单步与长程动力学效应                                                                                                                                                       |
| ------------------------------ | ------------------------------------------ | ------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **第一层：全局标量尺度**       | $G\mapsto cG$（固定常数）                  | 固定 $\beta$ 冻结几何 Mirror RKL、冻结算术混合 FKL                                   | 连续流与无裁剪 SGD 下**严格等价于缩放步长 $c\eta$**；在 AdamW 下常数 $c$ 被二阶矩 $\sqrt{\hat v}$ 近似抵消，仅在梯度裁剪区（$\Vert G\Vert>\tau$）与 $S>1$ 锚定内环产生差异 |
| **第二层：条件目标几何**       | $g(h)\mapsto\tilde g(h)$                   | TOP-D（算术混合 RKL）、DistiLLM（SKL/SRKL）、可微混合目标、Hellinger / $\alpha$-散度 | 对低概率比 $r=q/p\ll 1$ 施加非线性软下界 $\log(1-\alpha)$，实质性改变局部梯度方向与词表 Hessian，**不可归约为学习率缩放**                                                  |
| **第三层：前缀测度与监督分配** | $d_x\mapsto\tilde d_x$ 或逐位置权重 $w(h)$ | IW-OPD、TRB/SAKI（几何行为桥）、Fast OPD、SH-OPD、长度幂权 $L^\alpha$                | 改写有效训练 Gram 算子与路径路由反馈 $\Gamma$；需注意实用 IW-OPD 对轨迹误差取绝对值、对数与全轨迹归一化，引入未来动作依赖，已偏离原论文的序列信任域投影                    |
| **第四层：随机估计器**         | $\widehat G\mapsto\widehat G'$             | Sampled-token $k_1$ RKL、Blockwise IPW、部分 IER/REVO 方差缩减                       | 无偏条件下保持总体场 $F(x,y)$ 不变，但剧烈改变梯度方差、$B_{\rm noise}$ 与 AdamW 矩状态；$k_1$ 采样估计器的方差远高于全词表 RKL                                            |

**定理 A（标量缩放退化充要条件）**：在单步冻结条件下，修改目标分布 $\tilde q$ 产生的新梯度 $\tilde g(\theta;h)$ 处处共线于原梯度 $c\,g(\theta;h)$ 的充要条件为：对 RKL，目标混合必须是**几何混合**（$\tilde q\propto p^{1-\beta}q^\beta$）且目标在求导时冻结；对 FKL，目标混合必须是**算术混合**（$\tilde q=(1-\alpha)p+\alpha q$）且目标冻结。一旦改为可微混合目标、跨散度混用（如算术混合配 RKL），或在 $S>1$ 复用块中锁定旧学生作为锚点，即立刻脱离标量缩放退化类。

---

<a id="scaling"></a>
<a id="distribution-matching"></a>

## 4. 纯分布匹配链式法则与 `Thinking-30B` 来源切换决策矩阵

2026-12-25 的战略审计明确了 OPD 的研究定位：**OPD 的数学本质是无验证器的序列分布匹配**，不应在训练目标中引入外部 verifier 或 `acc` 引导信号。但常规按 token 平均的训练指标隐藏了关键的测量错位：

### 4.1 序列级 KL 链式法则与 Per-Token 假象

在共同提示分布、词表与截断视野下，整条轨迹的真实序列级 Reverse KL 与 Forward KL 严格满足链式分解：

$$
D_{\rm KL}(P_\theta\Vert Q)=\mathbb{E}_{y\sim P_\theta}\!\left[\sum_{t=1}^{T(y)}\ell_R(\theta;h_t)\right],\qquad
D_{\rm KL}(Q\Vert P_\theta)=\mathbb{E}_{y\sim Q}\!\left[\sum_{t=1}^{T(y)}\ell_F(\theta;h_t)\right].
$$

- **静态池（Fixed Bank）**：期望长度 $\mathbb{E}[T]$ 为常数，因此 per-token KL 与真实序列级 KL 仅差固定比例常数，**两者共享完全相同的幂律斜率 $\alpha$**。
- **在线非稳态（On-Policy）**：训练中优化的是按 batch token 归一的逐位置损失 $\bar\ell_R$，但策略更新同时拉长生成长度 $\mathbb{E}_{P_\theta}[T]$。当长度膨胀速度超过 $\bar\ell_R$ 下降速度时，出现“**per-token RKL 严格呈幂律下降，而真实序列级 $D_{\rm KL}(P_\theta\Vert Q)$ 暴涨**”的背离——仓内 `Inst` 7K EMA 对照中，在线 `Current` 的 per-token RKL 按 $\alpha\approx 0.11$ 平滑下降，真实序列级 KL 却在第 2 轮暴涨 `+131%`（`679 → 1,566 → 1,279 nats`，7K 截断 `44%`）；`Thinking-30B M0` 同样呈现 token RKL 下降而序列 RKL 反升至 `1.12×`（[Fig 1](../../../experiments/offline-fkl-warmup/figures/fig1_static_vs_online_powerlaw.png) 与 [Fig 5](../../../experiments/offline-fkl-warmup/figures/fig5_ema_and_sequence_length_drift.png)）。

### 4.2 双向来源切换矩阵（`Qwen3-1.7B ← Qwen3-30B-A3B-Thinking-2507`）

为在**零 verifier、等更新预算（`220` 步）、同学习率（`1e-6`）**下因果分离“近期 rollout 来源”与“初始化/预热历史”以及“AdamW 重启混杂”，我们在 `Thinking-30B` 配对上设计并跑完了完整的 $2\times 2$ 双向切换矩阵（切换点 `u110`，外加同源重启对照 `M1-R`）：

| 分支                    | 前 110 步 → 后 110 步       |            终点 `S0` 批 RKL | Math5 32K 均分（`Stop / Cap%`）      | OOD3 均分（`GPQA / IF / LCBv5`）          | 理论归类结论                                                     |
| ----------------------- | --------------------------- | --------------------------: | ------------------------------------ | ----------------------------------------- | ---------------------------------------------------------------- |
| `u0` 基线               | 无训练                      |            `0.2745`（`u1`） | `60.27%`（`96.4% / 3.3%`）           | `46.40%`（`35.4 / 69.3 / 34.5`）          | 初始学生基准                                                     |
| **`M0`**（Vanilla OPD） | `Current → Current`         |               —（在线漂移） | `57.72% → 55.97%`（`66.0% / 33.3%`） | `46.06% → 45.26%`（`35.7 / 70.8 / 29.3`） | 持续长度膨胀与跨库负迁移                                         |
| **`M1`**（Semi-OPD）    | `Frozen S0 → Frozen S0`     |           `0.2192 → 0.2171` | `62.12% → 61.15%`（`79.7% / 20.1%`） | `46.75% → 46.18%`（`35.9 / 70.8 / 31.9`） | 稳态轨道，停机与能力同步优于 `M0`                                |
| **`M2`**（正向切换）    | `Frozen S0 → Current`       |              —（跳离 `S0`） | **`57.35%`**（`68.5% / 30.9%`）      | **`45.98%`**（`37.4 / 69.3 / 31.3`）      | **一次性预热被洗掉**，切回在线后迅速贴合 `M0` 轨道               |
| **`M3`**（逆向切换）    | `Current → Frozen S0`       |           `0.2908 → 0.2205` | **`61.48%`**（`78.7% / 21.0%`）      | **`47.81%`**（`37.6 / 71.7 / 34.1`）      | **彻底逆转 `M0` 退化**，32 步消去 `86%` 损失差并回落至 `M1` 轨道 |
| **`M1-R`**（同源重启）  | `S0 → S0`（重初始化 AdamW） | `0.2106 → 0.2089`（`u142`） | 同源对照（32 步无跳变）              | —                                         | 排除 AdamW 重启混杂（与 `M1` 同点差仅 `0.0017 nats`）            |

该 $2\times 2$ 矩阵给出干净的对称因果证据：**近期 rollout 来源主导模型所处的分布匹配轨道与停机/精度表现，且来源切换在双向均高度可逆**。因此对已对齐学生而言，一次性离线预热无法在切回纯在线后永久改变终态；真正有效的纯分布匹配算法必须持续锚定或周期切换前缀测度（如固定 $S_0$ / 混合源 / 周期性回拉），而不是依赖单次前期暖启。

---

<a id="probes"></a>
<a id="audit"></a>
<a id="falsified"></a>

## 5. 已证伪与已取代论断登记表（2026-12-24/25 审计定案）

以下 6 条曾出现在早期草稿、图注或探索笔记中的论断，经全量原始日志逐条复算、checkpoint 实测与战略复审后已正式推翻或收紧边界，后续论文正文与实验汇报**禁止继续沿用旧表述**：

| #   | 已被推翻或过度外推的旧论断                                                                                 | 严格复算后的实证反证与修正边界                                                                                                                                                                                                                                                                                                    |
| --- | ---------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | “AdamW 内禀时钟指数 $\gamma^*$ 从 `0.82` 单调退化至 `0.42`，是基本物理常数”                                | 数值序列成立，但 $\gamma^*=d/a$ 只是步数弹性与学习率弹性的经验比值；LR 相关的加性噪声地板即可产生同等压低效果，**未识别为 AdamW 本征时钟律**。横轴应统一称为“累计学习率时间 $\tau=\sum_s\eta_s$”                                                                                                                                  |
| 2   | “`FKL → RKL` 交接触发 Clock Reset；`Base` 存在精确临界点 $\tau_c=10^{-3}$；`Inst` 上更低 RKL 代表更好预热” | ① 交接瞬间上跳 100% 源于**换 rollout bank**（固定 bank 换 `FKL→RKL` 反而立刻降 `-30%`，双向纯换 bank 同 loss 均跳升 `+9%–+24%`）；② `Base` 交接临界值仅被夹在区间 $(4.8\times 10^{-4},1.6\times 10^{-3}]$，无精确单点 $\tau_c$；③ `Inst T-Warm` 最终 RKL 比 `S0-Warm` 低 `9.6%`，Math5 严格分反而低 `-2.32 pp`、复读高 `+13.1 pp` |
| 3   | “小模型容量耗尽导致强特征跷跷板；所有严重复读崩塌都源于在线非稳态或数据复用”                               | ① 多组实验中 `@Initial` 与 `@Teacher` 两座冻结库可同步改善，强容量耗尽版被证伪；② **100% 稳态零复用**的 `Inst S0-RKL (1e-5)` 在 `u160` 同样爆发跨领域失停复读崩塌（Math5 `9.02%`, `Rep 64.1%`）并在 `u320/u1058` 自恢复至 `45.1%/47.2%`                                                                                           |
| 4   | “`Base` 弱预热到强预热的 `+28.7 pp` 阶跃主要是深层推理能力相变”                                            | 逐条原始 token 复核证实，弱预热 `1e-6 u160 → OPD` 的 `6,160` 条回答 `0` 次输出 `im_end`（`151645`），强短预热 `1e-5 u160 → OPD` 为 `3,638` 次；两者 `Raw` 差仅 `+0.76 pp`，**`97.3%` 的严格分差距来自 EOS `[151643, 151645]` 停机语义是否稳住**                                                                                   |
| 5   | “Stage II 应引入带 verifier / `acc` 筛选的分支 C（只采学生错、教师对的分支）作为 OPD 改进算法”             | **已否决**。引入 verifier 或准确率信号违背 OPD 纯无验证器分布匹配的设定，且与 RLVR/拒绝采样混杂；算法改进严格限定在纯概率测度与采样动力学框架内                                                                                                                                                                                   |
| 6   | “冻结 `@Teacher` 上的 RKL 近似序列级 FKL；per-token 下降可代表整体分布靠近”                                | `@Teacher` 上的 RKL 既不是序列 FKL（方向相反）也不是学生序列 RKL（前缀测度不同）；且在长度漂移下，逐题均值 per-token KL 与真实序列和 $D_{\rm KL}(P_\theta\Vert Q)$ 方向可完全反转（见第 4.1 节）                                                                                                                                  |

---

## 6. 形式化与代码复核入口

- **Lean 4 统一形式化库**（[Paper1Theory.lean](lean4/Paper1Theory.lean)，目录共 18 模块）：`Paper1Theory.lean` 直接导入并由 `lake build Paper1Theory` 统一构建 9 个轻量核心模块（`StrictCompletion`、`OuterMap`、`Stability`、`BasinEntry`、`Bistability`、`Stopping`、`UnifiedBridge`、`NonStationaryLR` 与新合入的 `NonStationaryScaling`）；其余 9 个独立 `module` 文件（`DynamicAlpha`、`OPDThermodynamics`、`PairAndRollout`、`RiverValleyNTK`、`TeacherAnchor`、`TeacherBasin`、`Thm1Extensions`、`Thm1LLM`、`UnifiedTheory`）按 `lake build Paper1Theory.<Module>` 独立构建。带 `#print axioms` 的 12 个模块（含 `UnifiedBridge`、`NonStationaryLR`、`NonStationaryScaling` 及 9 个独立模块）均仅依赖标准公理 `propext`、`Classical.choice`、`Quot.sound`。
- **原生算子测量代码**：已独立为纯解耦研究包 [research/studies/native_operators/](../../../../research/studies/native_operators/)，通过 `python -m examples.mirroropd.research native_operators.run_study --help` 调用。
- **规范实验图集**：由单一 CLI `python -m examples.mirroropd.research offline_fkl.plotting` 一键重建 6 张规范主图并经 `fv.audit` 零告警验收，实验明细见 [离线预热实验总览](../../../experiments/offline-fkl-warmup/README.md)。
