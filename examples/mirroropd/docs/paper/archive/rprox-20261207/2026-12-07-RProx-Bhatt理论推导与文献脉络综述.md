# 高复用全词表在线蒸馏的理论推导、信息几何机制与文献脉络综述（长期维护参考）

> **文档定位**：本文档独立于投稿论文正文长期维护，完整记录本课题（`RProx-Bhatt` / `RProx-Rényi`）的第一性原理数学推导、与 Fisher–Rao 几何及自然梯度（NGD）的精确边界、历史文献谱系与撞车核查、候选替代方案的定量对比，以及已核验的 8×H800 实验与 FP64 数值审计证据。论文双语主稿见 [README.md](README.md)。最后更新：2026-12-07。

---

## 1. 研究问题在历史谱系中的坐标

高复用全词表在线蒸馏（High-Reuse Full-Vocabulary On-Policy Distillation, OPD）的核心矛盾可以归结为一个跨学科交汇点上的优化问题：在第 $m$ 轮外层迭代中，冻结当前学生参数 $\theta_m$ 并生成一批轨迹状态 $\mathcal{S}_m$（含 $N$ 个位置），随后在这批固定状态上连续执行 $K \gg 1$ 步小批量梯度更新，使全词表学生分布 $p_{\theta,s} = \operatorname{softmax}(z_s(\theta)) \in \Delta_V$ 逼近冻结教师分布 $q_s \in \Delta_V$，同时受限于冻结外层起点锚点 $a_{m,s} = p_{\theta_m, s} \in \Delta_V$。

要看清本课题在历史上的准确位置，必须同时放在**五条独立演化、近年才在 LLM 后训练中交汇的学术脉络**里审视：

| 学术脉络                    | 代表奠基工作                                                                                                                                                                 | 解决的核心子问题                                               | 直接搬到高复用全词表 OPD 时的缺口                                                                                                                  |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| **信息几何与统计距离**      | Bhattacharyya (1943)[^bhattacharyya43]；Rao (1945)[^rao45]；Cichocki & Amari (2010)[^cichocki10]；Nielsen & Boltz (2010)[^nielsen10]                                         | 概率单纯形上的内蕴度量、对称散度与分布质心                     | Hellinger 与精确 Fisher–Rao 距离在低重叠区产生 $O(C)$ 欧氏 logit 梯度坍缩，不配自然梯度预条件在普通 AdamW 下难以拉回漏模                           |
| **稳健 M-估计与几何中位数** | Huber (1964)[^huber64]；Charbonnier et al. (1994)[^charbonnier94]；Weiszfeld (1937)[^weiszfeld37]；Fletcher et al. (2009)[^fletcher09]；Song & Dhariwal (2024)[^song24]      | 抑制重尾离群样本主导共享参数聚合（$L_2 \to L_1$/Pseudo-Huber） | 直接用于连续特征或两点测地和（$d(p,q)+\lambda d(p,a)$ 会退化为端点）；缺少与概率单纯形近端锚点的耦合分析                                           |
| **近端点法与策略镜像下降**  | Rockafellar (1976)[^rockafellar76]；Teboulle (1992)[^teboulle92]；TRPO/PPO[^schulman15][^schulman17]；MDPO (2020)[^tomar20]；FR-PPO (2025)[^lascu25]；PMD-mean (2026)[^xu26] | 稳定离策略多步复用下的信赖域更新                               | 经典 MDPO 依赖线性化冻结优势与动作级重要性采样；PMD-mean 用平均奖励近似序列 $\log Z$；线性 KL 均值无法按位置自适应调节锚点刚度                     |
| **广义散度知识蒸馏**        | MiniLLM (2024)[^gu24]；GKD (2024)[^agarwal24]；f-DISTILL (2023)[^wen23]；DistiLLM (2024)[^ko24]；ABKD (2025)[^wang25]                                                        | 调节单位置上的寻模（RKL）与覆模（FKL）权衡                     | 聚焦单位置教师散度，缺少面向 $K \gg 1$ 复用的滚动近端锚点与跨位置重尾聚合控制；混合散度（JS、Skew-KL）在融合核下需三遍词表扫描                     |
| **几何化与方向化在线蒸馏**  | GeoSD (2026)[^jukic26]；SR-OPSD (2026)[^sun26]；BinaryOPD (2026)[^lin26]；TOP-D (2026)[^xie26]；EOPD/TIDE/TIP (2026)                                                         | 缓解自蒸馏预测漂移、离策略陈旧性或梯度幅值爆炸                 | GeoSD 面向自蒸馏且需 K-FAC 自然梯度；SR-OPSD 锚定初始策略 $\pi_0$ 的单目标几何插值；BinaryOPD 舍弃幅值尺度，在开环高复用下无法区分已对齐与错位位置 |

**诚实的新颖性界定**：单个数学积木（Bhattacharyya 质心、Pseudo-Huber/Charbonnier 势能、IRLS 逆残差加权、滚动锚点近端点法）均有明确先例。本方案（`RProx-Bhatt`）真正可辩护的贡献是**在面向普通一阶优化器（AdamW）的高复用全词表 OPD 中，将对称对数重叠近端和 $B(p,q)+\lambda B(p,a)$ 与单标量联合平方根 $\sqrt{2h_s+\varepsilon^2}$ 耦合，并给出 $O(1)$ 词表工作区显存的两遍五归约精确流式算法**。这一组合引出一个高度可证伪的科学预言：按教师与锚点的**联合分歧度**统一加权整行位置（Coupled），是否比仅对教师加根号而保留线性锚点（Hybrid）或仅拟合单目标精确中点更能提升高复用下的推理与泛化前沿。

---

## 2. 相关工作深度综述与精准对照

### 2.1 在线蒸馏与策略镜像下降：MDPO、Kimi PMD-mean 与非线性 PPM 的精确区别

在结果奖励强化学习（RL）中，MDPO[^tomar20] 的每轮内层子问题写作：

$$\min_{p} \; -\big\langle p,\, A_m \big\rangle + \frac{1}{\eta} \mathrm{KL}(p \,\|\, a_m),$$

其中优势向量 $A_m$ 在内层冻结，且动作期望 $\langle p, A_m\rangle$ 只能通过动作级重要性采样 $\mathbb{E}_{v \sim a_m}[\frac{p(v)}{a_m(v)} A_m(v)]$ 近似。Kimi 风格的 PMD-mean[^xu26] 在序列级策略优化中面对不可计算的配分函数 $\log Z = \log \sum_y a_m(y)\exp(\eta R(y))$，以样本平均奖励 $\bar{R}$ 替代 $\log Z$，隐式诱导出 KL 与 $\chi^2$ 混合正则。

而在全词表 OPD 中，内层每步都会对当前参数 $\theta^{(k)}$ 重新前向计算完整分布 $p_{\theta^{(k)}, s}$，并直接优化非线性教师散度 $D(p_{\theta,s}, q_s) + \lambda D(p_{\theta,s}, a_{m,s})$。二者的精确代数关系如下：

1. **线性化 MDPO 与非线性近端点法（PPM）何时重合？** 仅当 $D$ 为 Bregman 散度 $D_F(p, t) = F(p) - F(t) - \langle \nabla F(t), p - t\rangle$ 时，两项之和可以精确改写为单锚点 Bregman 散度加 $p$ 的仿射函数：
   $$D_F(p, q) + \lambda D_F(p, a_m) = (1+\lambda) D_F(p, a_m) + \big\langle \nabla F(a_m) - \nabla F(q),\, p \big\rangle + \mathrm{const}(q, a_m).$$
   在分类单纯形上取负熵生成函数 $F(p) = \sum_v p_v \log p_v$ 即得 RKL 的特例：
   $$\mathrm{KL}(p \,\|\, q) + \lambda \mathrm{KL}(p \,\|\, a_m) \equiv -\big\langle p,\, \log q - \log a_m \big\rangle + (1+\lambda)\mathrm{KL}(p \,\|\, a_m).$$
   这说明，在 RKL 下“内层重算非线性教师散度”与“冻结线性对数比奖励的 MDPO”代数恒等；一旦跳出 Bregman 散度（如 Bhattacharyya $B$）或施加非线性外层复合（如 $\sqrt{\cdot}$），内层重算就严格属于 **Rockafellar (1976)[^rockafellar76] / Teboulle (1992)[^teboulle92] 意义下的广义非线性近端点法（Generalized Nonlinear PPM）**。
2. **全词表解析求和消除了动作级 IS 方差，但保留状态访问偏移**：对单个前缀 $s$ 枚举全部 $V$ 个词表动作，动作级重要性采样方差与配分函数近似误差均为零；但外层 rollout 采样的前缀分布仍停留在 $d_{\pi_{\theta_m}}$，因此 $K \gg 1$ 时依然存在状态访问偏移（visitation shift）。

### 2.2 最接近的三篇 2026 年工作：GeoSD、SR-OPSD 与 BinaryOPD

1. **GeoSD（Jukić & Titov, 2026, arXiv:2607.06855）[^jukic26]**——结构上最接近的先驱。GeoSD 针对“特权上下文在线自蒸馏”（学生与看到提示的自教师同源）中的预测漂移问题，组合了三项机制：平方 Hellinger 教师损失 $H^2(p, q) = 1 - \sum_v \sqrt{p_v q_v}$、相对周期刷新检查点的 Fisher–Rao 近端惩罚，以及 K-FAC 自然梯度预条件。
    - **本质差异一（优化器与低重叠梯度）**：GeoSD 使用平方 Hellinger，其欧氏 logit 梯度带有前置重叠因子 $C = \sum_v \sqrt{p_v q_v}$，在学生未支撑的词上主动衰减梯度（适合过滤不可靠自教师）；它在参数更新上依赖 K-FAC 自然梯度来抵消 Fisher 曲率坍缩。相反，我们的场景是**强外部教师 + 普通 AdamW（无 K-FAC）**：必须通过 $-\log C$ 消掉前置因子 $C$，把低重叠漏模的欧氏 logit 梯度保在 $O(1)$。
    - **本质差异二（跨位置联合平方根权重）**：GeoSD 将教师项与锚点项线性相加；我们把两项共同放入平方根内，通过单一标量权重 $w_s = (2B_q + 2\lambda B_a + \varepsilon^2)^{-1/2}$ 同步控制重尾离群与外层起点的对齐选择性锚点刚度。
2. **SR-OPSD（Sun et al., 2026, arXiv:2608.09745）[^sun26]**——面向自蒸馏的参考锚定 Rényi 投影。SR-OPSD 将自教师与**冻结初始策略 $\pi_0$** 做几何插值得到单目标分布 $\tilde{q} \propto q^{1-\beta} \pi_0^\beta$，再最小化前向 Rényi 散度 $D_\rho(\tilde{q} \,\|\, p)$。
    - **本质差异**：SR-OPSD 的目标几何插值本质上是 RKL 质心（对 $\pi_0 \approx 0$ 位置有乘性压制），且锚定初始策略 $\pi_0$ 会限制长程优化上限；我们的锚点是**滚动外层策略 $a_m = p_{\theta_m}$**，采用对称 Bhattacharyya 质心（支撑不相交时仍保持正质量），并显式保留双目标分歧度对行权重的调节。
3. **BinaryOPD（Lin et al., 2026, arXiv:2609.33791）[^lin26]**——零幅值方向奖励。BinaryOPD 用采样 token 的符号奖励 $\operatorname{sign}(\log(q/p)) \in \{-1, +1\}$ 取代 KL 幅值（其 Sec. 4.1 原始方法不含死区，Sec. 5 才做阈值消融）。
    - **严谨辨析**：当符号项被 detach 时，BinaryOPD 的分类期望得分梯度在无平局点处对应全变差（TV）的下降方向，但原标量期望并非一般散度族的代数 $r=0$ 极限。从设计谱系看，它代表了“完全丢弃幅值、只留方向”的极端点——在高频闭环在线刷新（$K=1$）下有效，但在开环多步复用（$K \gg 1$）下无法区分已对齐位置（$B \approx 10^{-4}$）与严重错位位置（$B \approx 5$），导致已对齐位置承受与错位位置同量级的符号抖动。

### 2.3 广义散度 KD 与稳健损失先例

f-DISTILL[^wen23] 系统比较了 FKL、RKL、JS 与 TVD；GKD[^agarwal24] 将在线前缀与广义 JS 引入序列蒸馏；DistiLLM[^ko24] 采用偏斜混合 KL 与离策略回放；ABKD（ICML 2025 Oral）[^wang25] 在离线全词表 KD 中利用 $\alpha$-$\beta$ 散度平衡“困难集中”与“置信集中”（其 $\alpha=\beta=0.5$ 即平方 Hellinger）；FR-PPO[^lascu25] 在强化学习中以 Fisher–Rao / Hellinger 几何替代平坦 Euclidean 线性化以获得单调改进界；Song & Dhariwal（ICLR 2024）[^song24] 在扩散一致性蒸馏中证明 Pseudo-Huber 损失 $\sqrt{\|x-y\|_2^2 + c^2} - c$ 相比 $L_2$ 可大幅提升抗离群稳定性。这些工作分别在各自维度建立了基石，但均未针对 LLM 高复用全词表 OPD 的共享参数聚合失衡给出统一标量解。

---

## 3. 与 Fisher–Rao 几何的精确关系：不用自然梯度（NGD）为何仍有效

在大语言模型（数十亿至数百亿参数）训练中，直接计算、存储或求逆参数空间 Fisher 信息矩阵 $F(\theta) \in \mathbb{R}^{P \times P}$ 以执行自然梯度下降（$\Delta\theta = -\eta F(\theta)^{-1} g$）代价极高，即使是 K-FAC 等块对角近似也会引入额外的显存、通信与数值脆弱性。**本方案全程只使用标准一阶优化器（AdamW），完全不计算也不求逆参数空间 Fisher 矩阵。**

“Fisher–Rao”在本方案中通过**输出概率单纯形 $\Delta_V$ 的几何结构**以三种零 NGD 开销的方式起作用：

### 3.1 第一层：输出单纯形上的精确等距与测地距离（损失函数自带几何）

对单个 token 位置的输出概率分布 $p \in \Delta_V^\circ$，分类流形上的规范 Fisher–Rao 黎曼度量为

$$g^{\mathrm{FR}}_p(\delta p, \delta p) = \sum_{v=1}^{V} \frac{(\delta p_v)^2}{p_v}.$$

作平方根坐标变换 $x_v = 2\sqrt{p_v}$，则 $x$ 落在半径为 $2$ 的单位超球面正卦限（$\|x\|_2 = 2$），且

$$\|dx\|_2^2 = \sum_{v=1}^{V} \left(\frac{dp_v}{\sqrt{p_v}}\right)^2 = \sum_{v=1}^{V} \frac{(dp_v)^2}{p_v} = g^{\mathrm{FR}}_p(dp, dp).$$

即 $p \mapsto 2\sqrt{p}$ 是全局精确等距映射。由此直接得到两点间的精确 Fisher–Rao 测地弧长 $d_{\mathrm{FR}}(p, t) = 2\arccos C$（$C = \sum_v \sqrt{p_v t_v}$）。我们的 Bhattacharyya 散度满足精确展开：

$$B(p, t) = -4\log C = -4\log\cos\!\left(\frac{d_{\mathrm{FR}}}{2}\right) = \frac{1}{2} d_{\mathrm{FR}}(p,t)^2 + \frac{1}{48} d_{\mathrm{FR}}(p,t)^4 + O\!\left(d_{\mathrm{FR}}^6\right).$$

在 logit 坐标 $z \in \mathbb{R}^V$ 下，softmax 映射的 Jacobian 与分类 Fisher 信息矩阵恰好相等：

$$S(p) \triangleq \operatorname{diag}(p) - p p^\top = \frac{\partial p}{\partial z} = \mathbb{E}_{v \sim p}\!\left[\nabla_z \log p_v \, \nabla_z \log p_v^\top\right].$$

因此，在 $p = t$ 处，$\nabla_z^2 B(p, t)\big|_{p=t} = S(t)$ 精确匹配输出分布的分类 Fisher 信息矩阵，且当 $\lambda = 1$ 时单位置最优解 $p^* \propto (\sqrt{a} + \sqrt{q})^2$ 就是球面上**精确的 Fisher–Rao 测地线中点**。这一切都只依赖标量求和 $C = \sum_v \sqrt{p_v t_v}$，不需要任何矩阵构造或求逆。

### 3.2 第二层：反向传播自动完成“无 NGD 的 Fisher 曲率拉回（Pullback）”

对比自然梯度法与近端点法把 Fisher 信息引入参数空间的两种截然不同的路径：

- **自然梯度法（NGD / K-FAC）**：将参数空间 Fisher 矩阵的逆 $F(\theta)^{-1}$ 乘在梯度前面（$\Delta\theta = -\eta F(\theta)^{-1}\nabla_\theta \mathcal{L}$），显式修改优化器步进方向。
- **近端点法（我们的做法）**：将输出单纯形上的 Fisher–Rao 距离 $B(p_{\theta,s}, a_{m,s})$ 直接写入标量损失函数，然后只跑普通反向传播和 AdamW。

观察外层起点 $\theta = \theta_m$（即所有位置均满足 $p_{\theta,s} = a_{m,s}$）处，锚点项对参数空间 Hessian 的精确贡献。令 $J_s = \frac{\partial z_s}{\partial \theta} \in \mathbb{R}^{V \times P}$。因 $\nabla_{z_s} B(p_s, a_{m,s})\big|_{p_s=a_{m,s}} = 0$，链式法则中的网络二阶导项 $\nabla_\theta^2 z_s$ 精确为零，锚点项诱导的参数空间 Hessian 增量完全由输出 Fisher 矩阵的拉回给出：

$$\Delta H_{\mathrm{anchor}}(\theta_m) = \frac{1}{N} \sum_{s=1}^{N} \lambda \, w_s(d_s)\, J_s^\top S(a_{m,s}) J_s, \qquad w_s(d_s) = \frac{1}{\sqrt{2 B(a_{m,s}, q_s) + \varepsilon^2}}.$$

等价地，任意参数位移 $\Delta\theta = \theta - \theta_m$ 在损失面上自动感受到的局部二次信赖域势能为：

$$\frac{1}{2}\Delta\theta^\top \Delta H_{\mathrm{anchor}}(\theta_m)\Delta\theta = \frac{1}{2N}\sum_{s=1}^{N} \lambda w_s(d_s) \cdot \Delta z_s^\top S(a_{m,s}) \Delta z_s \approx \frac{1}{2N}\sum_{s=1}^{N} \lambda w_s(d_s)\, d_{\mathrm{FR}}(p_{\theta,s}, a_{m,s})^2.$$

普通一阶 AdamW 在这个损失地形上执行多步内层更新，会自动被推离那些引发大输出 Fisher 漂移的参数方向——而且已对齐位置（$d_s \approx 0$）因为 $w_s \approx 1/\varepsilon$ 自动获得比困难位置高数倍至数十倍的拉回曲率，全程零矩阵求逆。

### 3.3 第三层：为何普通 AdamW 必须用 $-\log C$，而 GeoSD 必须配 K-FAC（双度量定理）

这一推导直接解释了本方案与 GeoSD[^jukic26] 之间最深刻的几何分水岭。设任意可微重叠损失为 $f(C)$（$C = \sum_v \sqrt{p_v t_v}$），记护航分布 $m_v = \sqrt{p_v t_v} / C$。对 logit $z$ 求导并分别计算**欧氏 logit 梯度范数**（AdamW 实际接收的梯度）与**内蕴 Fisher 对偶范数** $\|g\|_{F^+} = \sqrt{g^\top S(p)^+ g}$（自然梯度看到的步长）：

$$\nabla_z f(C) = \frac{1}{2} C f'(C)(m - p), \qquad \|\nabla_z f(C)\|_{F^+} = \frac{1}{2}|f'(C)|\sqrt{1 - C^2}.$$

在镜像二分类分布 $p=(x,1-x),\, t=(1-x,x)$（$x = C^2 / [2(1+\sqrt{1-C^2})]$）上，FP64 精确计算得到下表（每格为 **欧氏 logit 范数 / 内蕴 Fisher 范数**）：

| 重叠度 $C$ |        平方 Hellinger $2(1-C)$ |      Hellinger $\sqrt{2(1-C)}$ |   精确 Fisher–Rao $2\arccos C$ |   线性 Bhattacharyya $-4\log C$ | 开根号 PFRM（$\varepsilon=0.1$） |
| ---------: | -----------------------------: | -----------------------------: | -----------------------------: | ------------------------------: | -------------------------------: |
|  $10^{-6}$ | $7.07\times 10^{-7}$ / `1.000` | $2.50\times 10^{-7}$ / `0.354` | $7.07\times 10^{-7}$ / `1.000` | **`1.414`** / $2.00\times 10^6$ |  **`0.135`** / $1.90\times 10^5$ |
|  $10^{-4}$ | $7.07\times 10^{-5}$ / `1.000` | $2.50\times 10^{-5}$ / `0.354` | $7.07\times 10^{-5}$ / `1.000` | **`1.414`** / $2.00\times 10^4$ |  **`0.165`** / $2.33\times 10^3$ |
|  $10^{-2}$ | $7.07\times 10^{-3}$ / `1.000` | $2.51\times 10^{-3}$ / `0.355` | $7.07\times 10^{-3}$ / `1.000` |           **`1.414`** / `200.0` |            **`0.233`** / `32.94` |
|      $0.5$ |              `0.306` / `0.866` |              `0.153` / `0.433` |              `0.354` / `1.000` |               `1.225` / `3.464` |                `0.520` / `1.470` |
|   $0.9999$ |            `0.0100` / `0.0141` |              `0.354` / `0.500` |              `0.707` / `1.000` |             `0.0200` / `0.0283` |                `0.192` / `0.272` |

结论极其清晰：

1. 对 Hellinger 和精确 Fisher–Rao，其**内蕴 Fisher 范数**在 $C \downarrow 0$ 时仍保持 $O(1)$，因此配上自然梯度预条件 $F^{-1}$（如 GeoSD 的 K-FAC）依然能移动低重叠位置；但它们直接喂给普通一阶优化器（AdamW）的**欧氏 logit 梯度**却乘了前置因子 $C$，在 $C=10^{-6}$ 时坍缩到 $10^{-7}$ 量级，根本拉不动漏模。
2. 取对数 $B = -4\log C$ 使 $C f'(C) = -4$，**直接在标量损失内部解析消掉了导致梯度消失的因子 $C$**，从而在零 NGD、零 K-FAC 的普通 AdamW 下依然保有 $O(1)$ 的漏模恢复梯度，再借由外层平方根把极端离群梯度平稳压缩。

---

## 4. 第一性原理推导：如何一步步推导出 `RProx-Bhatt`

本节给出完整的公理化推导链，说明公式中的每一个符号都不是拍脑袋拼凑，而是由高复用全词表 OPD 的四条数学约束唯一筛选出来的。

### 4.1 步骤一：外层近端代理框架

给定第 $m$ 轮冻结状态集 $\mathcal{S}_m$、教师分布 $q_s$ 与外层起点锚点 $a_{m,s} = p_{\theta_m, s}$，为在固定前缀上允许 $K \gg 1$ 步内层更新且不依赖线性化步长条件 $\eta \le 1/L$，构造广义非线性近端点代理目标：

$$\mathcal{L}(\theta; \theta_m) = \frac{1}{N} \sum_{s \in \mathcal{S}_m} \rho\Big( D(p_{\theta,s}, q_s) + \lambda D(p_{\theta,s}, a_{m,s}) \Big), \qquad \lambda > 0.$$

只要 $D(p, t) \ge 0$（当且仅当 $p=t$ 取等）且 $\rho$ 严格递增，任何使代理目标不升的内层结果 $\theta_{m+1}$ 都自动满足固定状态静态风险单调下降：

$$F_\rho(\theta_{m+1}) \triangleq \frac{1}{N}\sum_{s\in\mathcal{S}_m} \rho(D(p_{\theta_{m+1},s}, q_s)) \le \mathcal{L}(\theta_{m+1}; \theta_m) \le \mathcal{L}(\theta_m; \theta_m) = F_\rho(\theta_m).$$

### 4.2 步骤二：从四条公理唯一导出内层散度 $B(p, t) = -4\log\sum_v \sqrt{p_v t_v}$

我们要求单位置散度 $D(p, t)$ 同时满足四条第一性原理条件：

1. **对齐点单位 Fisher 曲率与对称性**：$\nabla_z^2 D(p, t)\big|_{p=t} = S(t)$ 且 $D(p, t) = D(t, p)$，确保锚点与教师在同一局部几何标尺下对抗，既不出现 RKL 的单边寻模偏置，也不出现 FKL 的单边覆模偏置。
2. **严格漏模正质量与支撑不相交有限性**：当 $a_i = 0$ 而 $q_i > 0$ 时，单位置近端最优解 $p_i^+ > 0$；当 $\operatorname{supp}(a) \cap \operatorname{supp}(q) = \emptyset$ 时目标有限。这条直接排除 RKL（几何目标乘死漏模、不相交时 $+\infty$）。
3. **面向普通 AdamW 的低重叠非坍缩有界 logit 梯度**：$\|\nabla_z D(p, t)\|_1 \le M < \infty$ 处处成立（排除 RKL 无界错尾对数比梯度），同时不存在全局前置重叠因子 $C$ 导致的欧氏梯度坍缩（排除平方 Hellinger 与精确 Fisher–Rao）。
4. **词表基数不变性与 $O(1)$ 词表工作区显存两遍流式可算性**：对增补零概率词元与公共比例词元细分严格不变（排除 logit 空间 $L_2$ 的 $O(|B|/|A|)$ 死词淹没），且无需先归一化再求混合对数（排除在融合分块核下需三遍遍历的 JS 与混合型 Skew-KL）。

**导出过程**：满足词表不变性且仅凭未归一化对数和指数（LSE）即可两遍流式计算的规范统计亲和度是幂次重叠泛函 $Z_\alpha(p, t) = \sum_v p_v^\alpha t_v^{1-\alpha}$（$\alpha \in (0,1)$）。记 $C(z) = \operatorname{LSE}(z)$、$T_t(z) = \operatorname{LSE}(\alpha z + (1-\alpha)\log t)$，则 $\log Z_\alpha = T_t(z) - \alpha C(z)$。为消去梯度中的前置重叠因子 $Z_\alpha$，必须作用对数函数 $-\kappa \log Z_\alpha$；由

$$\nabla_z (-\kappa \log Z_\alpha) = \kappa\alpha (p - m_t), \qquad \nabla_z^2 (-\kappa \log Z_\alpha)\big|_{p=t} = \kappa\alpha(1-\alpha) S(t),$$

由条件 1（单位 Fisher 曲率）唯一解出 $\kappa = \frac{1}{\alpha(1-\alpha)}$，即得到单位 Fisher 归一化的 Alpha–Rényi 散度族：

$$B_\alpha(p, t) = -\frac{1}{\alpha(1-\alpha)} \log \sum_{v=1}^{V} p_v^\alpha t_v^{1-\alpha}.$$

再施加条件 1 的对称性 $B_\alpha(p, t) = B_\alpha(t, p)$，唯一确定 $\alpha = 1/2$，即规范对称 Bhattacharyya 散度：

$$B(p, t) = -4 \log \sum_{v=1}^{V} \sqrt{p_v t_v}.$$

### 4.3 步骤三：从跨位置共享参数聚合导出外层联合平方根 $\sqrt{2h_s + \varepsilon^2} - \varepsilon$

记单位置近端能量 $h_s(p) = B(p, q_s) + \lambda B(p, a_{m,s})$。若直接做线性均值 $\frac{1}{N}\sum_s h_s$，会产生两重失衡：第一，重尾高分歧位置与正常位置按同权重累加；第二，在外层起点 $p_s = a_{m,s}$ 处，无论该位置是否已经对齐，其锚点二阶曲率恒为常数 $\lambda S(a_{m,s})$，无法“锁死已对齐、松绑错位处”。

为在不破坏单位置最优目标、不破坏标量可积性（区别于 detached 裁剪）的前提下解决这两重失衡，施加外层标量势能 $\rho(h_s)$ 须满足三条公理：

1. **单位置近端目标严格不变**：$\rho'(h) > 0$（严格递增），确保每个位置的最优分布 $p_s^*$ 与线性 $h_s$ 完全一致；
2. **对齐选择性锚点刚度与重尾再降序压制**：$\rho''(h) < 0$（严格凹），从而在外层起点处锚点拉回曲率 $\lambda \rho'(B(a_s, q_s)) S(a_s)$ 随教师分歧 $B(a_s, q_s)$ 增大而单调递减，同时极端离群位置梯度被 $\rho'(h_s) \downarrow 0$ 压扁；
3. **Fisher–Rao 一阶长度齐次性与原点光滑化**：由于 $2h_s = d_{\mathrm{FR}}(p_s, q_s)^2 + \lambda d_{\mathrm{FR}}(p_s, a_s)^2 + O(d_{\mathrm{FR}}^4)$ 具有距离平方量纲，将其拉回与 Fisher–Rao 测地距离同量纲的一次齐次势能（Charbonnier / Pseudo-Huber，即 Weiszfeld IRLS 的变分表示），唯一得到：

$$\rho_\varepsilon(h) = \sqrt{2h + \varepsilon^2} - \varepsilon = \frac{2h}{\sqrt{2h + \varepsilon^2} + \varepsilon}.$$

其 logit 梯度简洁为一行：

$$\nabla_{z_s}\mathcal{L} = \frac{2 w_s(\theta)}{N}\Big((1+\lambda)p_s - m_{q,s} - \lambda m_{a,s}\Big), \qquad w_s(\theta) = \frac{1}{\sqrt{2h_s(\theta) + \varepsilon^2}}.$$

### 4.4 精确单位置球面闭式解与“中位数”命名的严谨边界

在概率单纯形 $\Delta_V$ 上极小化 $h(p) = B(p,q) + \lambda B(p,a)$ 等价于在单位球面正卦限（$x = \sqrt{p}, u = \sqrt{q}, v = \sqrt{a}, c = u^\top v$）最大化 $\log(u^\top x) + \lambda \log(v^\top x)$。拉格朗日驻点条件为：

$$\frac{u}{u^\top x} + \lambda \frac{v}{v^\top x} = \mu x.$$

两边与 $x$ 作内积得 $\mu = 1 + \lambda$，故 $x \propto v + k u$，代入 $k = \frac{v^\top x}{\lambda u^\top x} > 0$ 得二次方程 $k^2 + c(1-\tau)k - \tau = 0$（$\tau = \lambda^{-1}$），其唯一正根给出精确闭式解：

$$p_i^* = \frac{(\sqrt{a_i} + k\sqrt{q_i})^2}{1 + k^2 + 2kc}, \qquad k = \frac{c(\tau-1) + \sqrt{c^2(\tau-1)^2 + 4\tau}}{2}.$$

在 FP64 数值检验（303 组含重合、极端与不相交支撑样本）下，该闭式解与独立数值求解最大误差为 $3.4 \times 10^{-16}$。

**必须明晰的几何边界**：

- 当 $\lambda = 1$ 时，$k = 1$，$p^*$ 是精确的 Fisher–Rao 球面测地线中点；当 $\lambda \neq 1$ 时，$p^*$ 仍位于最短测地弧上，但满足 $\tan\phi = \lambda \tan(\Theta - \phi)$，与平方 Fisher–Rao 质心（$\phi = \frac{\lambda}{1+\lambda}\Theta$）有细微区别。
- 严格的黎曼几何中位数（Fletcher et al., 2009[^fletcher09]）极小化两点距离和 $d_{\mathrm{FR}}(p,q) + \lambda d_{\mathrm{FR}}(p,a)$，对两点会退化到端点或整条测地弧。因此，`RProx-Bhatt` 在**单位置内部**求解的是**加权 Bhattacharyya 质心**，而在**跨位置共享参数 $\theta$ 聚合**层面执行的是 **median-like（$\ell_{2,1}$ / Charbonnier–Weiszfeld）稳健聚合**。

---

## 5. 外层平方根的深度剖析：增益与必须正视的两个副作用

### 5.1 副作用一：默认 $\varepsilon = 0.1$ 带来最高 10 倍的小残差梯度放大

相对线性基线 $h_s = B_q + \lambda B_a$，外层平方根乘上的行权重精确为 $w(h) = (2h + \varepsilon^2)^{-1/2}$：

| 联合散度 $h = B_q + \lambda B_a$ | $w$（$\varepsilon=0.1$） | $w$（$\varepsilon=1.0$） | 校准 Pseudo-Huber $\delta w$（$\delta=0.1$） | 线性基线 |
| -------------------------------: | -----------------------: | -----------------------: | -------------------------------------------: | -------: |
|                              $0$ |             **`10.000`** |                  `1.000` |                                      `1.000` |  `1.000` |
|                        $10^{-4}$ |              **`9.901`** |                  `1.000` |                                      `0.990` |  `1.000` |
|                        $10^{-2}$ |              **`5.774`** |                  `0.990` |                                      `0.577` |  `1.000` |
|                            $0.1$ |              **`2.182`** |                  `0.913` |                                      `0.218` |  `1.000` |
|                          $0.495$ |                  `1.000` |                  `0.709` |                                      `0.100` |  `1.000` |
|                            $1.0$ |                  `0.705` |                  `0.577` |                                      `0.071` |  `1.000` |
|                           $10.0$ |                  `0.224` |                  `0.218` |                                      `0.022` |  `1.000` |

两点直接推论：

1. 校准版 Pseudo-Huber $\delta^2(\sqrt{1 + 2h/\delta^2} - 1) = \delta(\sqrt{2h + \delta^2} - \delta)$ 与 $\rho_\varepsilon(h)$ 只差全局常数倍 $\delta$。在固定学习率（`LR=1e-6`）下比较 `rprox-bhatt`（$\varepsilon=0.1$）与 `prox-bhatt`（线性）时，所有 $h < 0.495$ 的位置在 `rprox-bhatt` 中额外获得了 $1\times \sim 10\times$ 的梯度幅值；严格学术消融必须同时控制学习率或采用原点斜率为 $1$ 的校准对照。
2. 当残差很小但非零（例如模型容量误差或跨位置干扰引入的小噪声）时，$\varepsilon=0.1$ 会同步放大有益的锚点恢复曲率与小残差噪声。

### 5.2 副作用二：大漂移时，耦合平方根把锚点拉力也一起压小

观察四个典型工况下各变体的精确梯度范数（$\lambda=1, \varepsilon=0.1$，每格为 $(\ell_1, \ell_2, \text{Fisher})$，FP64 验算）：

| 工况与分布 $(p_1, q_1, a_1)$             |     $(B_q, B_a)$ | Linear ($b+\lambda d$)  | Coupled (`rprox-bhatt`)   | Two Roots ($\rho(b)+\lambda\rho(d)$) | Hybrid ($\rho(b)+\lambda d$) |
| ---------------------------------------- | ---------------: | ----------------------- | ------------------------- | ------------------------------------ | ---------------------------- |
| 已对齐 $(.5, .51, .5)$                   |     $(.0002, 0)$ | $(.020, .014, .020)$    | $(.196, .139, .196)$      | 同 Coupled                           | 同 Coupled                   |
| 中等偏差 $(.5, .8, .5)$                  |      $(.211, 0)$ | $(.667, .471, .667)$    | $(1.015, .718, 1.015)$    | 同 Coupled                           | 同 Coupled                   |
| 漏模（二类）$(10^{-4}, .8, 10^{-4})$     |     $(3.140, 0)$ | $(.078, .055, 3.902)$   | $(.031, .022, 1.556)$     | 同 Coupled                           | 同 Coupled                   |
| 漏模（三类不相交）                       |    $(18.803, 0)$ | $(3.956, 2.790, 220.0)$ | $(.645, .455, 35.88)$     | 同 Coupled                           | 同 Coupled                   |
| **后期大漂移，近教师** $(.99, .98, .01)$ | $(.0035, 6.458)$ | $(1.977, 1.398, 9.933)$ | **`(.550, .389, 2.762)`** | $(.673, .476, 3.381)$                | **`(2.088, 1.476, 10.49)`**  |
| **后期大漂移，远教师** $(.99, .02, .01)$ | $(5.713, 6.458)$ | $(3.572, 2.526, 17.95)$ | **`(.724, .512, 3.637)`** | $(1.022, .723, 5.135)$               | **`(2.437, 1.723, 12.25)`**  |
| 对立拉扯中点 $(.5, .99, .01)$            | $(1.023, 1.023)$ | $(0, 0, 0)$             | $(0, 0, 0)$               | $(0, 0, 0)$                          | $(.495, .350, .495)$         |

关键发现：

- **外层第一步（$p=a$）梯度完全重合**：Coupled、Two Roots、Hybrid 在内层第 1 步具有完全相同的梯度，三者的差异只在第 2 至第 $K$ 步内层复用中通过二阶曲率与漂移累积显现。
- **后期大漂移的机制分叉**：Coupled 将“锚点大漂移”视为该行不可靠的证据，把整行权重压至 $0.389$；Hybrid（代码实现 `rprox_decoupled=True`，即 $\sqrt{2B_q+\varepsilon^2} + \lambda B_a$）则保持锚点线性系数不变，拉回力高达 $1.476$（近 $3.8\times$），但牺牲了单行精确 Bhattacharyya 质心（在对立中点处梯度不为零）。哪一种在真实高复用 LLM 训练中更好，必须由 $K=16$ 多步训练实测仲裁。

---

## 6. 候选替代方案全景评估与两遍流式可行性

在高复用全词表 OPD 中，除当前 `RProx-Bhatt` 外，共有四个最具理论竞争力且**全部可在两遍词表流式（$O(1)$ 词表工作区显存）内精确实现**的挑战者：

| 优先级 | 候选方案                                     | 核心公式                                                | 解决的潜在弱点                                                                                                    | 代价与风险                                   | 两遍流式可行性                                                            |
| -----: | -------------------------------------------- | ------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | -------------------------------------------- | ------------------------------------------------------------------------- |
|  **1** | **Hybrid（稳健教师 + 线性锚点）**            | $\sqrt{2B(p,q)+\varepsilon^2} + \lambda B(p,a)$         | 防止后期大漂移削弱锚点拉力                                                                                        | 改变单位置最优解，失去外层起点选择性锚点刚度 | **可行**（现代码 `rprox_decoupled=True` 已实现）                          |
|  **2** | **精确单目标 Bhattacharyya 中点蒸馏**        | $\rho_\varepsilon\big(B(p, p_s^*)\big)$                 | 保持与 Coupled 完全相同的单行目标 $p_s^*$，但消除 $p=p_s^*$ 处的不可归零分歧底噪 $h(p_s^*)=-4\log\frac{1+c}{2}$   | 不再对师生—锚点持续分歧的行自动降权          | **可行**（加 1 个 $(q,a)$ 标量 LSE，共 6 标量归约，FP64 误差 $10^{-15}$） |
|  **3** | **Rényi $\alpha=0.25$ 替代 $\alpha=0.5$**    | $\rho_\varepsilon(B_{0.25}(p,q)+\lambda B_{0.25}(p,a))$ | 在漏模 $(p_1=10^{-4}, q_1=0.8)$ 上拉回梯度为 `-0.294`，比 $\alpha=0.5$（`-0.039`）强 **7.5×**（RKL 仅 `-0.0011`） | 失去严格对称性与球面闭式解，尾词覆模风险略升 | **可行**（现代码同核直接切换 `renyi_alpha=0.25`）                         |
|  **4** | **真实 Huber / Log-Cauchy 外层**             | 真实 Huber；或 $\frac{\tau}{2}\log(1 + 2h/\tau)$        | 真实 Huber 在阈值以下斜率严格为 $1$（消除 10× 放大）；Log-Cauchy 权重按 $O(h^{-1})$ 衰减，抑噪更强                | Log-Cauchy 对大漂移和真漏模的压制可能过猛    | **可行**（仅改标量权重 $w_s$，流式主干不变）                              |
|   对照 | **JS / $\sqrt{\mathrm{JS}}$ / 混合 Skew-KL** | 依赖 $\log\frac{p+q}{2}$                                | 有界散度对照                                                                                                      | 漏模拉回极弱（`-0.00044` / `-0.00034`）      | **通常需三遍词表扫描**（混合对数需先求全局归一化子）                      |

### 6.2 采样 Token（Sampled-Token）与 Top-$K$ 截断词表推广推导

在实际部署中，并非总能访问全词表教师 logits（例如闭源黑盒 API 教师仅返回采样 token 对数概率 $\log q(y_s)$ 或 top-$K$ logprobs，或超大 MoE 教师全词表通信受限）。下面从第一性原理推导 `RProx-Bhatt` 在 **1-sample** 与 **Top-$K$** 设定下的对应形式，并精确界定其与全词表版本的数学差距。

#### 1. 为何单采样 token 无法直接无偏估计 $B(p, t) = -4\log Z_{1/2}$

Bhattacharyya 散度的精确梯度写作得分函数期望形式为：

$$\nabla_z B(p, t) = -4\,\frac{\nabla_z Z_{1/2}(p, t)}{Z_{1/2}(p, t)} = -2\,\mathbb{E}_{v \sim p}\!\left[\frac{\sqrt{t_v / p_v}}{Z_{1/2}(p, t)}\,\nabla_z \log p_v\right] = -2\,\mathbb{E}_{y \sim a}\!\left[\frac{\sqrt{p_y t_y} / a_y}{Z_{1/2}(p, t)}\,\nabla_z \log p_y\right].$$

由于分母 $Z_{1/2}(p, t) = \sum_v \sqrt{p_v t_v}$ 是全词表非线性归一化常数，单样本（$n=1$）无法构造其无偏估计量；若强行丢掉分母 $Z_{1/2}$，梯度就精确退化为**单位 Fisher 标定平方 Hellinger 散度** $2 H^2(p, t) = 4(1 - Z_{1/2}(p, t))$ 的梯度。

#### 2. 逐点非负且普通 `backward()` 严格无偏的 1-Sample 近端 Hellinger 估计量（`Sampled RProx-H²`）

设当前仅从外层锚点策略采样得到单个 token $y \sim a$（已知标量 $p_y, q_y, a_y$）。构造如下两项**逐 token 严格非负**的估计量：

$$\widehat{H}^2_q(y) = 2\,\frac{(\sqrt{p_y} - \sqrt{q_y})^2}{a_y} = 2\,\frac{p_y}{a_y}\!\left(\sqrt{\frac{q_y}{p_y}} - 1\right)^2 \ge 0, \qquad \widehat{H}^2_a(y) = 2\left(\sqrt{\frac{p_y}{a_y}} - 1\right)^2 \ge 0.$$

直接求关于 $y \sim a$ 的期望，二者严格无偏还原平方 Hellinger：

$$\mathbb{E}_{y \sim a}\!\left[\widehat{H}^2_q(y)\right] = 2\sum_{v=1}^{V} (\sqrt{p_v} - \sqrt{q_v})^2 = 4\big(1 - Z_{1/2}(p, q)\big), \qquad \mathbb{E}_{y \sim a}\!\left[\widehat{H}^2_a(y)\right] = 4\big(1 - Z_{1/2}(p, a)\big).$$

更为关键的是，对 $\widehat{H}^2_q(y)$ 与 $\widehat{H}^2_a(y)$ 直接执行标准自动微分（无需任何 stop-grad 或额外基线校正），其梯度同样严格无偏：

$$\nabla_\theta \widehat{H}^2_q(y) = 2\,\frac{p_y - \sqrt{p_y q_y}}{a_y}\,\nabla_\theta \log p_y \implies \mathbb{E}_{y \sim a}\!\left[\nabla_\theta \widehat{H}^2_q(y)\right] = 2\underbrace{\sum_{v=1}^{V} p_v \nabla_\theta \log p_v}_{=\,0} - 2\sum_{v=1}^{V}\sqrt{p_v q_v}\,\nabla_\theta \log p_v = \nabla_\theta\big[4(1 - Z_{1/2}(p, q))\big],$$

$$\nabla_\theta \widehat{H}^2_a(y) = 2\left(\frac{p_y}{a_y} - \sqrt{\frac{p_y}{a_y}}\right)\nabla_\theta \log p_y \implies \mathbb{E}_{y \sim a}\!\left[\nabla_\theta \widehat{H}^2_a(y)\right] = \nabla_\theta\big[4(1 - Z_{1/2}(p, a))\big].$$

在外层起点 $p = a$ 处，梯度下降方向对应单 token 优势函数 $A_{\mathrm{Hellinger}}(y) = 2\big(\sqrt{q_y / p_y} - 1\big)$：当 $q_y \ll p_y$（错尾词）时优势严格下界为 $-2$（消除 RKL 的 $-\infty$ 错尾爆炸）；当 $q_y \gg p_y$ 时为温和的 $\sqrt{q_y / p_y}$（方差显著低于 FKL 的 $q_y / p_y$）。

在此基础上，外层平方根有三种落地形态：

1. **Token 级采样版（`Sampled-Tok RProx-H²`）**：
   $$\mathcal{L}_{\mathrm{sampled\text{-}tok}}(\theta; \theta_m) = \frac{1}{N}\sum_{s=1}^{N}\left(\sqrt{\,2\widehat{H}^2_q(y_s) + 2\lambda \widehat{H}^2_a(y_s) + \varepsilon^2\,} - \varepsilon\right).$$
   受 Jensen 不等式影响，单 token 开根号相对全词表 $\sqrt{2H^2+\cdots}$ 存在向下偏差，但在 $p=a$ 处直观等价于把绝对优势 $2|\sqrt{q_y/p_y}-1|$ 做平滑 Charbonnier 封顶。
2. **窗口 / 序列级采样版（`Sampled-Seg RProx-H²`）**：
   $$\mathcal{L}_{\mathrm{sampled\text{-}seg}}(\theta; \theta_m) = \frac{1}{M_{\mathrm{seg}}}\sum_{g=1}^{M_{\mathrm{seg}}}\left(\sqrt{\,\frac{2}{|g|}\sum_{s \in g}\big(\widehat{H}^2_q(y_s) + \lambda\widehat{H}^2_a(y_s)\big) + \varepsilon^2\,} - \varepsilon\right).$$
   先在长度 $|g|$ 的片段或整条轨迹上平均以压低采样方差，再执行平方根重加权，减少单 token 偶发采样导致的权重误判，代价是失去逐 token 的对齐选择性锚点刚度。
3. **Top-$K$ 截断词表版（`Top-K RProx-Bhatt`，适用于返回 top-20 / top-64 logprobs 的 API 教师）**：
   记支持集 $S_s = \mathrm{TopK}(q_s) \cup \mathrm{TopK}(a_{m,s})$，将外部剩余概率质量合并为一个超类：
   $$\widehat{Z}_{1/2}^{(K)}(p, t) = \sum_{v \in S_s}\sqrt{p_v t_v} + \sqrt{\Big(1 - \sum_{v \in S_s} p_v\Big)\Big(1 - \sum_{v \in S_s} t_v\Big)} \ge Z_{1/2}(p, t),$$
   由 Cauchy–Schwarz 不等式，该合并给出 $Z_{1/2}$ 的严格上界（即 $B = -4\log \widehat{Z}_{1/2}^{(K)}$ 的紧致下界），保留了完整的 $-\log Z_{1/2}$ 归一化与逐位置耦合平方根机制。

#### 3. Full-Vocab vs. Sampled-Token vs. Top-$K$ 精确对照

| 对比维度                      | Full-Vocab `RProx-Bhatt`                              | 1-Sample `RProx-H²`（Token / 窗口级）                                                           | Top-$K$ `RProx-Bhatt`（如 $K=64$）     |
| ----------------------------- | ----------------------------------------------------- | ----------------------------------------------------------------------------------------------- | -------------------------------------- |
| **漏模可见性**                | 解析枚举全部 $V$ 词，**零采样盲区**                   | 若 $a(v^*)=10^{-4}$，$99.99\%$ 采不到 $v^*$，漏模修复受限于极低采样率                           | 只要 $v^*$ 落入教师 top-$K$ 即完全可见 |
| **低重叠欧氏梯度**            | $-\log Z_{1/2}$ 解析消去 $C$，普通 AdamW 保持 $O(1)$  | 失去分母 $Z_{1/2}$，退化为 Hellinger，极低重叠下欧氏梯度按 $O(C)$ 衰减                          | 保留 $-\log Z_{1/2}$，近似全词表       |
| **外层平方根权重 $w_s$ 精度** | 精确反映该位置真实分歧 $h_s$，精准保护 61% 已对齐位置 | Token 级存在 Jensen 偏差与采样噪声（已对齐位置偶发采到尾词会被误降权）；窗口级丢失逐 token 刚度 | 随 $K$ 增大快速逼近精确值              |
| **工程适用场景**              | 开源白盒教师（主战场，两遍流式单卡仅 `214.6 ms`）     | 纯黑盒单 logprob 教师 / 通信极度受限场景                                                        | 返回 top-$K$ logprobs 的闭源 API 教师  |

### 6.3 核心机理可视化图（图 1）

配套三联精确解析机理对比图已通过 `figure-viz` 渲染并通过零报错零警告审计：

- 渲染脚本：[plot_fig1_mechanism.py](figures/plot_fig1_mechanism.py)
- 预览与矢量产物：[fig1-mechanism-comparison.png](../../figures/fig1-mechanism-comparison.png)、fig1-mechanism-comparison.pdf（本地文件 `figures/fig1-mechanism-comparison.pdf`）、fig1-mechanism-comparison.svg（本地文件 `figures/fig1-mechanism-comparison.svg`）

---

## 7. 跨领域替代方案深度评估、三轴设计空间与参数瘦身审计

跳出 OPD 自身脉络，把本课题放入凸优化、变分推断、鲁棒统计、最优传输与多任务学习框架下对抗审视，可以把所有高复用蒸馏目标拆解为**三条正交轴**：**轴 1（单位置理想终点 $p_s^\star$）**、**轴 2（词表内拟合几何）**与**轴 3（跨位置聚合势函数 $\rho$）**。

### 7.1 一般 $\lambda > 0$ 的球面解析中点与精确分解恒等式

记 $u=\sqrt{a}$、$v=\sqrt{q}$、$x=\sqrt{p}$、$c=u^\top v$、$U=x^\top u$、$Q=x^\top v$。对任意 $\lambda > 0$，在正单位球面上最大化 $(x^\top v)(x^\top u)^\lambda$ 的一阶驻点条件给出精确单位置最优分布 $M = p^\star$：

$$\sqrt{p^\star} = \frac{u + k v}{\|u + k v\|_2}, \qquad \lambda k^2 + (\lambda - 1) c k - 1 = 0,\quad k > 0.$$

它严格属于幂均值教师家族 $M_{1/2, \eta_s}$（$\eta_s = k/(1+k)$），其中一般 $\lambda \ne 1$ 时份额 $\eta_s$ 随该行重叠度 $c_s$ 自适应变化；仅当 $\lambda = 1$ 时对所有行恒有 $k=1, \eta_s=1/2$（精确重合于 `E56` 的平方根均值教师）。

在等权 $\lambda = 1$ 下，双目标近端和满足如下精确分解恒等式（已在 CPU FP64、$V \in \{7, 151936\}$ 及 $\lambda \in \{0.1, 1, 9\}$ 驻点上核验，最大恒等式残差 $2.4\times 10^{-15}$，驻点 logit 梯度最大 $L_1$ 范数 $9.9\times 10^{-15}$）：

$$B(p, q) + B(p, a) \;=\; \underbrace{-4\log\frac{1+c}{2}}_{\displaystyle h^\star} \;+\; 2 B(p, M) \;+\; \underbrace{\left(-4\log\frac{4 U Q}{(U + Q)^2}\right)}_{\displaystyle \ge 0}.$$

其中 $h^\star$ 是不可消除的师锚分歧底值，末项在 $U=Q$ 时消失、度量学生对教师与锚点两侧重叠的失衡度。在线性均值下 $h^\star$ 为常数、求导消失；一旦套入非线性外层 $\rho$，$h^\star$ 留在分母中并主动压低师锚高分歧行的整体权重。由此自然给出三条高度可辨识的消融路径：$\rho(h)$（现方案）、$\rho(h - h^\star)$（仅去掉师锚分歧底值降权）以及 $\rho(2B(p, M))$（同时去掉底值与两侧失衡惩罚的单目标鲁棒拟合）。

### 7.2 六类跨领域强对手的严格公式、流式代价与适用边界

1. **精确单目标 Bhatt 拟合（线性 vs. 鲁棒）**：
    - 目标：线性版 $L_{\mathrm{fit}} = N^{-1}\sum_s B(p_{\theta,s}, p_s^\star)$（单参数 $\lambda$），或鲁棒版 $L_{\mathrm{rfit}} = N^{-1}\sum_s \rho_\delta(2B(p_{\theta,s}, p_s^\star))$。
    - **流式代价**：仍仅需**两遍词表扫描**。第一遍累加 $p, a, q$ 的归一化量及 $U, Q, c$，由线性关系 $C(p, M) = (U + kQ)/\sqrt{1 + k^2 + 2kc}$ 精确还原 $B(p, M)$；第二遍直接构造梯度 $2(p - m_{pM})$，无需持久化整行 $M$。
    - **实证判据**：线性版放弃了跨位置抗离群能力——第 8.2 节刚刚跑出的线性 `prox-bhatt`（`u16` 教师 RKL 暴涨 `+0.0472`、`u32` 暴涨 `+0.0663`，320 条留出轨迹受损率 `32.8%`）说明在 `K=16` 共享参数训练下，去掉外层 $\rho$ 极易被前 5% 极端行劫持；而**鲁棒单目标版 $\rho_\delta(2B(p, M))$** 保留外层降权且消除 $h^\star$ 耦合，是后续最值得补充验证的强对手。
2. **算术混合教师 + 前向 KL（最强极简外部对手）**：
    - 目标：取算术均值 $M = (1-\eta)a + \eta q$（$\eta=(1+\lambda)^{-1}$），最小化 $\mathrm{KL}(M \Vert p)$，其 logit 梯度为最简洁的 $\nabla_z = p - M$。由 Bregman 质心恒等式[^banerjee05b]，在线性均值下它与 $\mathrm{KL}(q\Vert p)+\lambda\mathrm{KL}(a\Vert p)$ 仅差行常数 $c_A(a,q)$。
    - **优势与风险**：冷启动漏模词（$a_v=0, q_v>0$）上直接保留 $\eta q_v$ 质量，漏模恢复力最强；但拟合几何仍是 FKL，容易在高复用下摊平集中分布导致 RKL 上涨。**工程陷阱**：若在线性均值下只需交叉熵两遍可算；一旦套入非线性外层 $\rho$ 或 TERM，必须减去冻结目标熵 $H(M_s)$（可按行预计算缓存）还原真实 $\mathrm{KL}(M_s \Vert p_s)$，否则高熵前缀会被系统性误降权。
3. **真 Huber 与校准 Pseudo-Huber（更干净的 $L_1$-型外层势函数）**：
    - 令 $d = \sqrt{2h}$，严格区分行权重 $w(h) = \partial\rho/\partial h$、残差得分 $\psi(d) = \partial\rho/\partial d = d\cdot w(h)$ 与参数梯度 $w J^\top \nabla_z h$：
        - **校准 Pseudo-Huber**：$\rho_\delta^{\mathrm{PH}}(h) = \delta(\sqrt{2h+\delta^2}-\delta)$，满足 $w(0)=1$、$\psi(d)\to\delta$，与当前公式任意两行权重比完全相同，消除了未校准口径混杂；
        - **真 Huber**[^huber64]：对 $d$ 在 $\delta$ 处截断，$w(h) = \min(1, \delta/d)$，在 $d \le \delta$ 区间保持精确线性二次碗形、零畸变，仅在超过阈值 $\delta$ 后按 $\delta/d$ 封顶。真实 960 行 Qwen 梯度预算实测（第 8.2 节）表明真 Huber（$\delta=0.1$）给出了与 `rprox-bhatt` 几乎一致的健康梯度分配（中等区 `51.15%`、前 5% 劫持 `23.90%`、$N_{\mathrm{eff}}/N = 0.314$）。
4. **Log-Cauchy / Student-$t$（真 Redescending 势函数）**：
    - 公式：$\rho_\tau^{\mathrm{C}}(h) = \frac{\tau}{2}\log(1 + 2h/\tau)$[^barron19][^hampel74]，行权重 $w(h) = (1+2h/\tau)^{-1}$ 按 $h^{-1}$ 衰减，残差得分 $\psi(d) = d/(1+d^2/\tau) \approx \tau/d \to 0$ 在大误差处真正归零且具负曲率。
    - 适用边界：适合可辨识的脏教师/污染前缀场景；在强外部推理教师下，真实 Qwen 960 行中极低重叠子集（`C < 0.5`）包含关键解题停步分叉（`<|im_end|>` vs `But`），Log-Cauchy（$\tau=0.05$）把该子集梯度份额压至仅 `5.52%`，存在过早放弃高难推理分叉的风险。
5. **负倾斜 TERM（Tilted Empirical Risk Minimization, Li et al., ICLR 2021）[^li21term]**：
    - 公式（取 $t = -b, b > 0$）：
      $$L_{-b} = -\frac{1}{b}\log\left(\frac{1}{N}\sum_{s=1}^{N} e^{-b h_s}\right) = \min_{\pi \in \Delta_N}\left\{\sum_{s=1}^{N}\pi_s h_s + \frac{1}{b}\mathrm{KL}(\pi \Vert u)\right\}, \qquad \nabla L_{-b} = \sum_{s=1}^{N}\frac{e^{-b h_s}}{\sum_j e^{-b h_j}}\nabla h_s.$$
    - 理论联系：在固定全集上，令逐点有界损失 $R_b = N^{-1}\sum_s (1 - e^{-b h_s})/b$，则 $L_{-b} = -\log(1 - b R_b)/b$，二者在每一点共享精确梯度方向，仅差依赖当前数据的全局标量。
    - **分布式陷阱与实测局限**：逐 microbatch 各自做 softmax 再梯度累积会严重畸变方向——在 $h=(0,1,3,8), t=-1$ 上，全局精确权重为 `(0.7052, 0.2594, 0.0351, 0.00024)`，切为两个等大 microbatch 后第三行权重从 `3.5%` 畸变为 `49.7%`。正确实现需在同一参数 $\theta$ 下分别累加分子 $\sum e^{-b h_s}\nabla h_s$ 与分母 $\sum e^{-b h_s}$，跨 DDP rank 同步后再在裁剪与 AdamW 前统一相除。此外，真实 Qwen 960 行实测显示，$t=-1.0$ 虽把 `C<0.5` 压到 `1.96%`，但指数权重在中等偏低误差处形成新尖峰，使前 5% 劫持份额仍达 `34.04%`、$N_{\mathrm{eff}}/N$ 仅 `0.223`，且易被长回答中大量低误差格式 token 吸走总质量。
6. **外置锚点 Hybrid 与显式约束信赖域（Dual-$\lambda$）**：
    - **Hybrid**（$\overline{\rho(B_q)} + \lambda \overline{B_a}$）：外层第 1 步（$p=a$）与 Coupled 一阶梯度完全相同，差异从第 $2\text{–}16$ 步复用展开；大漂移时锚点不被 $\rho'$ 衰减，语义更直白（已在 `HQ Job 179` Task 5 实测验证）。
    - **显式约束信赖域**[^schulman15][^achiam17]：$\min_\theta \overline{\rho(B_q)}$ s.t. $\overline{B_a} \le \Delta$，通过投影对偶更新 $\lambda \leftarrow [\lambda + \eta_d(\overline{B_a}-\Delta)]_+$ 将静态超参 $\lambda$ 替换为具有物理量纲的平均漂移预算 $\Delta$。

### 7.3 经评估不适合当前 151,936 词表 OPD 主线的三类方法

1. **密度幂散度 DPD[^basu98] 与 $\gamma$-divergence[^fujisawa08]**：形式如 $D_\beta(q, p) = \frac{1}{\beta(1+\beta)}\sum q^{1+\beta} - \frac{1}{\beta}\sum q p^\beta + \frac{1}{1+\beta}\sum p^{1+\beta}$，作用在词表内部并给交叉项乘上学生密度正幂 $p_v^\beta$。它无法区分“教师标错”与“学生漏模”，会压制学生当前概率极低的正确教师词，且破坏词表细分不变性。
2. **最优传输（Optimal Transport / Sinkhorn）[^cuturi13]**：在 $V=151{,}936$ 词表上，每行稠密代价矩阵约 $2.31\times 10^{10}$ 项（FP32 约 `92 GB`），Sinkhorn 迭代核乘远超两遍流式合同，且语言推理下一步正确性高度依赖上下文，静态词嵌入距离难以充当合理 ground cost。
3. **多任务梯度手术（MGDA[^sener18] / PCGrad[^yu20pcgrad] / CAGrad[^liu21cagrad] / Nash-MTL[^navon22nash]）**：针对参数空间方向冲突，需先定义稳定分组并多次独立反传构造参数梯度 Gram 矩阵。在未实测证实经 AdamW 预条件后的跨步持续反向冲突（$g_A^\top P_{\mathrm{Adam}} g_M < 0$）前，额外反传与通信成本缺乏依据。

### 7.4 四参数审计与主方法精简结论

对当前广义代码接口中的四个旋钮 $(\alpha, \lambda, r, \varepsilon)$ 逐一审计：

- **$\alpha$（固定 `0.5`，移出超参）**：由对称性、解析质心与可解释梯度唯一固定；
- **$r$（删除连续调参，固定 `1.0`）**：线性（$r=2$）与鲁棒（$r=1$）为两种离散模型假设；
- **$\lambda$（保留唯一核心超参，默认 `1.0`）**：控制单位置信任域步幅；若希望调节 $\lambda$ 时不连带移动鲁棒拐点，可将内层能量归一化为加权平均 $(B_q + \lambda B_a)/(1+\lambda)$；
- **$\varepsilon$（改写为带单位校准鲁棒尺度 $\delta$，默认 `0.1`）**：采用单位原点斜率校准版 $\delta(\sqrt{2h+\delta^2}-\delta)$ 或真 Huber，使数值舍入保护（`1e-8`）与鲁棒拐点尺度（$\delta$）彻底解耦。

---

## 8. 已核验实验证据与当前队列索引

### 8.1 已完成的 8×H800 长程诊断证据（`Qwen3-1.7B ← Qwen3-4B-Instruct-2507`，`K=16`, `batch=256`, `u960`）

1. **算力结构**：纯在线（`K=1`）中 rollout 占 **89.25%**（62.62 s / 70.16 s）；`K=8` 相对 `K=1` 提速 **4.00×**；即使在 `K=16` 下 rollout 仍占 **39.2%–44.4%**。
2. **RKL 平台与漏模残留**：`u480 → u960` 数学三库宏平均仅 `+0.04 pp`（`64.55% → 64.59%`）；在 76,554 个初始漏模位置队列（$p_0(v^*)<0.01, q(v^*)>0.3$）中，`u960` 仍有 **48.57%** 低于 `0.01`（FKL 仅 `15.85%`）。
3. **FKL 已对齐位置退化**：在占 60.94% 质量的初始已对齐位置（`TV < 0.01`）上，FKL 条件均值 RKL 在 `u32` 暴涨 **44×**（`0.00226 → 0.09922`），到 `u960` 仍高 **22×**（`0.05104`，对比 RKL `0.00467`），贡献终态双 KL 恶化质量的 **58.82%**，且数学宏平均从 `u480` 的 `65.36%` 回落至 `u960` 的 `64.13%`（`-1.23 pp`）。
4. **单卡流式内核实测（H800, `N=4096, D=2048, V=151936, BF16`）**：`rprox_renyi` `214.6 ms`（`3.87 GB`）、`rprox_fkl` `190.1 ms`（`4.15 GB`）、`full_tv` `151.5 ms`（`4.15 GB`），`p==a` 精确相等边界 9/9 通过。

### 8.2 151,936 词表 FP64 微观探针与 `5-Outer` 队列实测（`HQ Job 179` + `HQ Job 180`）

1. **真实 960 位置 FP64 微观探针（`initial / teacher / rkl-u016 / fkl-u016` 各 30 轨迹 × 8 位置）**：
    - **为何选 `B`（词表内微观响应）**：在 `n=85` 真实漏模位置（$q_{\text{top1}}>0.3, p(v^*)<0.05$）上，教师主词拉力 `Bhatt = 0.6285`（`RKL` 的 `9.0×`、`Hellinger` 的 `5.5×`），一步原始步（$\eta=0.2$）实现 `dRKL = -0.0596`（近 `FKL` `-0.0332` 的 `2×`）、`dFKL = -0.2522`（`RKL` 的 `8.7×`）、`dP(v*) = +0.00349`（高于 `FKL` `+0.00292`）；在 `n=346` 中等推理区，`B` 的单步 RKL 反升率为 `0.0%`（原始步）/ `0.9%`（等步长），而 `FKL` 为 `2.9% / 4.0%`。
    - **为何加平方根（跨位置梯度预算）**：线性 `Bhatt` 让 17.0% 高分歧行劫持 `76.69%` 总梯度、前 5% 离群行劫持 `44.87%`、有效样本占比塌缩到 `N_eff/N = 0.170`（`P95/P50 = 28.97×`）；套上平方根（`rprox-bhatt`）后，中等推理区梯度份额翻倍（`23.08% → 50.72%`），前 5% 劫持砍半至 `24.28%`，`N_eff/N` 提升至 `0.308`（`P95/P50` 降至 `4.99×`）。真 Huber（$\delta=0.1$）呈现几乎一致的预算分布（`51.15% / 23.90% / 0.314`）；负倾斜 TERM（$t=-1.0$）虽压低 `C<0.5` 至 `1.96%`，但前 5% 劫持仍达 `34.04%`（`N_eff/N = 0.223`）。
2. **8×H800 同配置 `5-Outer` 9 臂全量实测（已完成 `u80` 并核验 SwanLab 在线上传）**：全部 9 条新臂（`rprox-bhatt / decoupled-rprox-bhatt / top-d / eopd / prox-eopd / full-tv / prox-rkl / prox-bhatt / rprox-fkl`）与 2 条历史基线的完整 `u80` 双 KL、320 轨迹/Best-25% 受损率、SwanLab 链接及 5 域下游正确率统一维护在唯一事实源[实验总表与消融路线图 §3](2026-12-07-实验总表与消融路线图.md#3-第一阶段-8h800-5-outer-全量账本唯一事实源)，此处只保留理论判别所需的三个核心结果：
    - **`2×2` 必要条件成立**：拆掉外层平方根（`prox-bhatt`）或拆掉内层 `B`（`rprox-fkl`）都会导致 `u80` 教师库 RKL 恶化反超 `u0`，Best-25% 受损率升至 `42.2%–45.3%`；仅当三要素同时在场（`rprox-bhatt` / `decoupled-rprox-bhatt`）时，四项双 KL 均衡下降且 Best-25% 受损率压至 `12.5%–15.6%`。
    - **外部强基线分化**：`rprox-bhatt` 在全部指标上严格支配 `full-tv`；`eopd` 与 `prox-eopd` 虽降 FKL，但均因高熵区线性 FKL 错尾泄漏导致终态 `rkl_t` 劣于未训练 `u0`；仅 `top-d` 与 `rprox-bhatt / decoupled-rprox-bhatt` 共同构成安全 Pareto 前沿（`top-d` FKL 更低、`rprox` 系列 RKL 更优）。
    - **Coupled vs. Decoupled 实测差异**：`decoupled-rprox-bhatt` 的 `u80` RKL（`0.2951 / 0.3634`）与 Best-25% 受损率（`12.5%`）略优于 `rprox-bhatt`（`0.2979 / 0.3673`、`15.6%`），而 `rprox-bhatt` 是唯一在全部 5 个 outer 上四项指标均单调下降且 FKL 略优的方案；最终胜负以 5 域下游 `Avg@k / Pass@k` 与 `20-outer` 续训为准。

### 8.3 待由实测数据回答的核心开放问题

1. **Coupled vs. Hybrid**：在真实 $K=16$ 多步复用中，大漂移时衰减锚点（Coupled）与保持线性锚点（Hybrid）谁在 7 领域 `Avg@k / Pass@k` 与双 KL 上更强？
2. **师锚分歧底值 $h^\star$ 降权的净效应**：在同一鲁棒外层 $\rho_\delta$ 下，比较 $\rho_\delta(h)$、$\rho_\delta(h - h^\star)$ 与单目标 $\rho_\delta(2B(p, M))$，精确量化“按师锚分歧降权”对下游推理准确率的净贡献。
3. **最强外部对手正面单挑**：在 7 领域下游准确率上，对比 `rprox-bhatt`、`top-d`（算术教师 + RKL）与算术教师 + FKL（线性及 Huber 鲁棒版）。

---

### 参考文献

[^bhattacharyya43]: Bhattacharyya, A. On a measure of divergence between two statistical populations defined by their probability distributions. Bulletin of the Calcutta Mathematical Society, 1943.

[^rao45]: Rao, C. R. Information and the accuracy attainable in the estimation of statistical parameters. Bulletin of the Calcutta Mathematical Society, 1945.

[^cichocki10]: Cichocki, A., & Amari, S. Families of Alpha- Beta- and Gamma-Divergences: Flexible and Robust Measures of Similarities. Entropy, 2010. [DOI](https://doi.org/10.3390/e12061532)

[^nielsen10]: Nielsen, F., & Boltz, S. The Burbea-Rao and Bhattacharyya Centroids. IEEE Transactions on Information Theory, 2011. [arXiv:1004.5049](https://arxiv.org/abs/1004.5049)

[^huber64]: Huber, P. J. Robust Estimation of a Location Parameter. Annals of Mathematical Statistics, 1964. [DOI](https://doi.org/10.1214/aoms/1177703732)

[^charbonnier94]: Charbonnier, P., Blanc-Féraud, L., Aubert, G., & Barlaud, M. Two deterministic half-quadratic regularization algorithms for computed imaging. ICIP, 1994.

[^weiszfeld37]: Weiszfeld, E. Sur le point pour lequel la somme des distances de n points donnés est minimum. Tohoku Mathematical Journal, 1937.

[^fletcher09]: Fletcher, P. T., Venkatasubramanian, S., & Joshi, S. The geometric median on Riemannian manifolds with application to robust atlas estimation. NeuroImage, 2009. [PubMed](https://pubmed.ncbi.nlm.nih.gov/19056498/)

[^song24]: Song, Y., & Dhariwal, P. Improved Techniques for Training Consistency Models. ICLR, 2024. [arXiv:2310.14189](https://arxiv.org/abs/2310.14189)

[^rockafellar76]: Rockafellar, R. T. Monotone Operators and the Proximal Point Algorithm. SIAM Journal on Control and Optimization, 1976. [DOI](https://doi.org/10.1137/0314056)

[^teboulle92]: Teboulle, M. Entropic Proximal Mappings with Applications to Nonlinear Programming. Mathematics of Operations Research, 1992. [DOI](https://doi.org/10.1287/moor.17.3.670)

[^schulman15]: Schulman, J., Levine, S., Abbeel, P., Jordan, M., & Moritz, P. Trust Region Policy Optimization. ICML, 2015. [arXiv:1502.05477](https://arxiv.org/abs/1502.05477)

[^schulman17]: Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. Proximal Policy Optimization Algorithms. 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)

[^tomar20]: Tomar, M., Shani, L., Efroni, Y., & Ghavamzadeh, M. Mirror Descent Policy Optimization. ICLR, 2022. [arXiv:2005.09814](https://arxiv.org/abs/2005.09814)

[^lascu25]: Lascu, R.-A., Šiška, D., & Szpruch, Ł. PPO in the Fisher-Rao Geometry. 2025. [arXiv:2506.03757](https://arxiv.org/abs/2506.03757)

[^xu26]: Xu, et al. Policy Mirror Descent with Mean-Reward Log-Partition Approximation (PMD-mean). 2026. [arXiv:2602.05933](https://arxiv.org/abs/2602.05933)

[^gu24]: Gu, Y., Dong, L., Wei, F., & Huang, M. MiniLLM: Knowledge Distillation of Large Language Models. ICLR, 2024. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)

[^agarwal24]: Agarwal, R., Vieillard, N., Zhou, Y., Stanczyk, P., Garea, S. R., Geist, M., & Bachem, O. On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. ICLR, 2024. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)

[^wen23]: Wen, Y., Li, Z., Du, W., & Mou, L. f-Divergence Minimization for Sequence-Level Knowledge Distillation. ACL, 2023. [arXiv:2307.15190](https://arxiv.org/abs/2307.15190)

[^ko24]: Ko, J., Kim, S., Chen, T., & Yun, S.-Y. DistiLLM: Towards Streamlined Distillation for Large Language Models. ICML, 2024. [arXiv:2402.03898](https://arxiv.org/abs/2402.03898)

[^wang25]: Wang, G., Yang, Z., Wang, Z., Wang, S., Xu, Q., & Huang, Q. ABKD: Pursuing a Proper Allocation of the Probability Mass in Knowledge Distillation via alpha-beta-Divergence. ICML (Oral), 2025. [arXiv:2505.04560](https://arxiv.org/abs/2505.04560)

[^jukic26]: Jukić, J., & Titov, I. Geometric Self-Distillation for Reasoning Generalization (GeoSD). 2026. [arXiv:2607.06855](https://arxiv.org/abs/2607.06855)

[^sun26]: Sun, et al. SR-OPSD: Self-Referenced On-Policy Self-Distillation. 2026. [arXiv:2608.09745](https://arxiv.org/abs/2608.09745)

[^lin26]: Lin, et al. BinaryOPD: Directional Rewards for On-Policy Distillation. 2026. [arXiv:2609.33791](https://arxiv.org/abs/2609.33791)

[^xie26]: Xie, et al. TOP-D: Proximal Arithmetic Target On-Policy Distillation. 2026.

[^banerjee05b]: Banerjee, A., Merugu, S., Dhillon, I. S., & Ghosh, J. Clustering with Bregman Divergences. JMLR, 2005. [JMLR](https://www.jmlr.org/papers/v6/banerjee05b.html)

[^hampel74]: Hampel, F. R. The Influence Curve and its Role in Robust Estimation. Journal of the American Statistical Association, 1974. [DOI](https://doi.org/10.1080/01621459.1974.10482962)

[^barron19]: Barron, J. T. A General and Adaptive Robust Loss Function. CVPR, 2019. [CVF](https://openaccess.thecvf.com/content_CVPR_2019/html/Barron_A_General_and_Adaptive_Robust_Loss_Function_CVPR_2019_paper.html)

[^li21term]: Li, T., Beirami, A., Sanjabi, M., & Smith, V. Tilted Empirical Risk Minimization (TERM). ICLR, 2021. [arXiv:2007.01162](https://arxiv.org/abs/2007.01162)

[^achiam17]: Achiam, J., Held, D., Tamar, A., & Abbeel, P. Constrained Policy Optimization. ICML, 2017. [PMLR](https://proceedings.mlr.press/v70/achiam17a.html)

[^basu98]: Basu, A., Harris, I. R., Hjort, N. L., & Jones, M. C. Robust and efficient estimation by minimising a density power divergence. Biometrika, 1998. [DOI](https://doi.org/10.1093/biomet/85.3.549)

[^fujisawa08]: Fujisawa, H., & Eguchi, S. Robust parameter estimation with a small bias against heavy contamination. Journal of Multivariate Analysis, 2008. [Crossref](https://search.crossref.org/?q=Robust%20parameter%20estimation%20with%20a%20small%20bias%20against%20heavy%20contamination)

[^cuturi13]: Cuturi, M. Sinkhorn Distances: Lightspeed Computation of Optimal Transport. NeurIPS, 2013. [NeurIPS](https://papers.nips.cc/paper/4927-sinkhorn-distances-lightspeed-computation-of-optimal-transport)

[^sener18]: Sener, O., & Koltun, V. Multi-Task Learning as Multi-Objective Optimization (MGDA). NeurIPS, 2018. [arXiv:1810.04650](https://arxiv.org/abs/1810.04650)

[^yu20pcgrad]: Yu, T., Kumar, S., Gupta, A., Levine, S., Hausman, K., & Finn, C. Gradient Surgery for Multi-Task Learning (PCGrad). NeurIPS, 2020. [arXiv:2001.06782](https://arxiv.org/abs/2001.06782)

[^liu21cagrad]: Liu, B., Liu, X., Jin, X., Stone, P., & Liu, Q. Conflict-Averse Gradient Descent for Multi-Task Learning (CAGrad). NeurIPS, 2021. [arXiv:2110.14048](https://arxiv.org/abs/2110.14048)

[^navon22nash]: Navon, A., Shamsian, A., Achituve, I., Maron, H., Kawaguchi, K., Chechik, G., & Fetaya, E. Multi-Task Learning as a Bargaining Game (Nash-MTL). ICML, 2022. [PMLR](https://proceedings.mlr.press/v162/navon22a.html)
