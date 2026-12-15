# 局部几何与共享参数干涉：单位置可修为何放到共享参数里会打架

[总览](README.md) · [宏观动态](training.md) · [微观构成](token-composition.md) · [平台本质](plateau-essence.md) · [文献综合](token-selection-and-horizons.md) · [干预验证](controls.md) · [学习率与破局](lr-and-solutions.md)

**核心结论**：把“为什么没学到零”拆成自由概率空间、单位置局部方向、共享参数空间三个层级后，平台与冲突的根源清晰分离。第一，单位置完全不存在数学 floor（H1/H2：自由概率线性插值严格单调归零，哪怕在 `u960` 终点，单位置精确局部方向一步仍能削减 **24%–50%** 误差）。第二，把单位置修正投回共享参数后立即爆发激烈干涉（H3/H4：`FKL u960` 6 段经验基的留出题解释率仅剩 **`5.85%`**；真实 LM Head 平均梯度一阶伤害 **`28%–43%`** 位置，两大主残差组间呈直接负余弦）。第三，前后段（`<1k` vs `>=1k`）在输出头空间同时存在批内强相消与去离群后的共享主方向——近同源 JustRL 初始前后段余弦达 Qwen 的 2–3 倍，而在 Qwen 上剥离少数离群幅值后，`u960` 的负余弦反而翻正。第四，在零混杂受控共享头实验（`P3c`）中，只有当模型进入低维受限流形（$D=24$）时，不同 loss 的平衡点分离才会涌现。

![熵双向分叉、JustRL 与 Qwen 前后段 LM Head 余弦对照及 P3c 固定访问分布下的损失分离](figures/v2/fig4_loss_equilibrium_and_head_gram.png)

---

## 1. 五类局部蒸馏信号的几何特征

令固定前缀上 student 分布为 $p=\operatorname{softmax}(z)$、冻结 teacher 为 $q$、滚动锚点为 $p_{\rm old}$、对数概率比 $r_v=\log(q_v/p_v)$（正值表示 teacher 更偏好，负值表示 student 高估）。下表在同一坐标系内对照六类典型局部信号（完整推导见[蒸馏几何理论](../../../theory/distillation-geometry.md)与[镜像下降理论](../../../theory/mirror-descent/objectives.md)）：

信号响应曲线对比：RKL / TOP-D / BinaryOPD(TV) / FKL / 死区平滑符号（本地文件 `figures/rq-mechanisms/signal-shaping-comparison.svg`）

| 目标 / 方法                             | 精确 logit 梯度或信号形式                                                                       | 对偶幅值 $A(r)$ 特性                                                            | 几何优势与核心盲区                                                                                                    |
| :-------------------------------------- | :---------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------- |
| **Full RKL**                            | $g^R_v = p_v(-r_v - R)$                                                                         | 双边无界（$r\in(-\infty,+\infty)$）                                             | 强压错尾（I-projection，熵低于教师）；低 $p$ 处饱和（极自信错误梯度趋 0），极端负 $r$ 离群值方差大                    |
| **Full FKL**                            | $g^F_v = p_v - q_v = -(p_v+q_v)\tanh(\frac{r_v}{2})$                                            | 天然双边平滑有界（$\tanh(r/2)\in(-1,1)$），按 $p+q$ 加权                        | 漏模不饱和（M-projection，熵高于教师）；但对 $q\approx 0$ 错尾惩罚弱，无锚点时易震松已对齐位置                        |
| **TV（BinaryOPD 期望）**[^binaryopd26]  | $g^{\rm TV}_v = \frac{1}{2}p_v(\operatorname{sign}(p_v-q_v)-\mathbb{E}_p[\operatorname{sign}])$ | 双边硬截断（$\operatorname{sign}(r)\in\{-1,+1\}$），变分 TV 最优对偶 $T^*$      | 压制离群幅值；但仍乘 $p_v$ 导致低 $p$ 饱和，且 0 点不连续令 $p\approx q$ 处抖动                                       |
| **TOP-D（$\kappa=1,\eta<1$）**[^topd26] | $m=(1-\eta)p_{\rm old}+\eta q$；$A=\frac{1}{\eta}\log(1-\eta+\eta e^r)$                         | 单边软截断 RKL：负端有界 $\frac{\log(1-\eta)}{\eta}$，正端放大 $\frac{1}{\eta}$ | 负端抗离群且自带锚点信赖域；内层仍为 RKL，极低 $p$（如冷启动 EOS）梯度仍按 $p\log(1/p)$ 衰减                          |
| **Bhattacharyya（$B=-4\log C$）**       | $C=\sum_v\sqrt{p_v q_v}$，$m_v=\frac{\sqrt{p_v q_v}}{C}$；$g^B_v=2(p_v-m_v)$                    | 对称几何中点拉引，梯度 L1 严格有界（$\le 4$）                                   | 消除 Hellinger 全局重叠因子 $C$，漏模梯度比 RKL 强一个量级以上；单个词若 $p_v\to 0$ 且其余处 $C$ 不小，其梯度仍会衰减 |
| **LogRatio / CenteredMSE**              | $g_v \propto \operatorname{center}(z - b)_v$                                                    | 绕过 softmax，对全词表等权                                                      | 99.99% 梯度预算被 15 万个 $q<10^{-4}$ 死尾词吞噬，主质量几乎不动                                                      |

---

## 2. H1 与 H2：自由概率空间无 Floor，终点局部方向仍有效

<a id="h1自由概率空间无数学-floor"></a>

### 2.1 H1：自由概率空间不存在不可消除的数学底噪

固定全支持 teacher，沿自由概率线性插值 $p_\alpha=(1-\alpha)p+\alpha q$，对任意 $\alpha\in[0,1]$ 恒有：

$$
\mathrm{TV}(p_\alpha,q)=(1-\alpha)\mathrm{TV}(p,q),\qquad
\mathrm{KL}(p_\alpha\Vert q)\le(1-\alpha)\mathrm{KL}(p\Vert q),\qquad
\mathrm{KL}(q\Vert p_\alpha)\le(1-\alpha)\mathrm{KL}(q\Vert p).
$$

在 **Qwen RQ4 960 位置（完整 151,936 词表，CPU FP64）**上，无论从 `initial`、`RKL u960` 还是 `FKL u960` 出发，三项指标均随 $\alpha$ 严格单调归零（数据见 [intervention-summary.csv](data/rq-mechanisms/intervention-summary.csv)）。直接 Full RKL/FKL/TV 与 Bhattacharyya 均不存在必然为正的自由分布底噪；单轮冻结中间目标 $m$ 的 MDPO 才会在单 outer 内产生目标偏差底，需靠 outer 刷新锚点消除。

<a id="loss-direction-variational"></a>

### 2.2 H2：即使在 `u960` 终点，单位置局部方向一步仍削减 24%–50% 误差

从 `RKL u960` 与 `FKL u960` 两个真实终点出发，对 960 个位置的完整词表 logits 分别沿精确 RKL、FKL、TV、LogRatio 方向走**相同全词表 L2=1 步长**（各位置独立更新，不含共享参数）：

| 起点         | 等幅方向（L2=1） |    TV 降低    |   RKL 降低    |   FKL 降低    |
| :----------- | :--------------- | :-----------: | :-----------: | :-----------: |
| **RKL u960** | RKL              |   `+27.46%`   | **`+32.46%`** |   `+23.72%`   |
|              | FKL              | **`+29.41%`** |   `+30.88%`   | **`+29.52%`** |
|              | TV               |   `+27.58%`   |   `+29.60%`   |   `+26.53%`   |
|              | LogRatio         |   `+0.07%`    |   `+0.13%`    |   `+0.14%`    |
| **FKL u960** | RKL              |   `+37.55%`   | **`+49.85%`** |   `+36.23%`   |
|              | FKL              | **`+40.16%`** |   `+45.75%`   | **`+45.89%`** |
|              | TV               |   `+36.78%`   |   `+44.01%`   |   `+40.47%`   |
|              | LogRatio         |   `+0.17%`    |   `+0.40%`    |   `+0.25%`    |

平台显然不是因为局部方向失效；但两类局部几何病灶在极端位置上仍真实存在：

1. **错误确信边界的饱和分层**：固定二分类 teacher `(.001, .999)`，随 student 错词 margin 增至 40，RKL、TV、JS、ProbMSE 均指数衰减；Hellinger（$\alpha=0.5$）衰减较慢但仍受 $C$ 因子压制；只有 FKL（及含 FKL 项的 SymKL）保持不衰减。
2. **同一前缀、自由 logits 上即可发生 RKL/FKL 互相损伤**：在三候选反例 $p=(0.0556, 0.9418, 0.0026)$、$q=(0.000124, 0.011529, 0.988347)$ 上，RKL 与 FKL 梯度夹角 cosine 为 **−0.1783**——沿 FKL 负梯度会让已高估的第 1 词概率继续上升（`+0.0457`），沿 RKL 负梯度会让 teacher 偏好的第 3 词概率继续下降（`−0.000073`）。求解变分二次规划 $\max_{\|d\|_2\le 1}\min_{j\in\{\rm RKL,FKL,TV\}}(-a_j^\top d)$（$a_j=g_j/\|g_j\|_2$）可得兼顾三者的共同下降方向（标准化下降均为 `+0.64`，步长 0.1 实测三项同降）。

![各目标的错误确信饱和](figures/rq-mechanisms/direction-saturation.png)

---

## 3. H3 与 H4：共享参数空间的陡崖与真实 LM Head 冲突

### 3.1 H3：从独立拟合到共享系数的断崖落差

把两臂训练走过的 6 段真实 checkpoint 差分（`initial→u128→u400→u960`）作为经验方向基 $B_k(h,v)$，在混合权重 $m=(p+q)/2$ 下拟合 centered log-ratio 目标 $y=\operatorname{center}_m(\log q-\log p)$，对比逐位置独立系数与全位置共享系数（含按题 3 折留出）：

| 真实起点     | 逐位置独立系数 $R^2$ | 共享系数（全题） | 共享系数（留出题） | 共享修正实测（RMS=0.1 → RMS=1）                                               |
| :----------- | :------------------: | :--------------: | :----------------: | :---------------------------------------------------------------------------- |
| **initial**  |       `99.24%`       |     `75.54%`     |      `70.27%`      | RMS=1：TV `+16.7%` / RKL `+36.9%` / FKL `+56.2%`                              |
| **RKL u960** |       `98.97%`       |     `68.92%`     |      `64.88%`      | RMS=0.1 全小幅改善（FKL `+8.4%`）；**RMS=1 时 TV `−102%` / RKL `−413%` 爆炸** |
| **FKL u960** |       `95.43%`       |   **`15.54%`**   |    **`5.85%`**     | RMS=0.1 全小幅改善（`+2.6%–6.8%`）；**RMS=1 三项齐崩（`−28%` 至 `−67%`）**    |

从单位置独立拟合到共享更新出现陡崖：`FKL u960` 在 6 段经验方向基张成的子空间内，共用系数的留出解释率仅剩 **`5.85%`**；`RKL u960` 一旦把步幅放宽至 RMS=1，有限步 softmax 曲率与尾部离群值就会引爆过冲（该测量刻画的是这 6 段经验基的限制，不等同于证明全部参数空间无可行方向）。

### 3.2 H4：真实 LM Head 组间负余弦与大面积一阶损伤

对单位置输出投影层梯度 $G_i = g_i h_i^\top$，位置间 Frobenius 内积精确为 $K_{ij}=\langle g_i, g_j\rangle\langle h_i, h_j\rangle$。沿平均下降方向 $-G/\|G\|_F$ 走无穷小一步时，单位置一阶变化为 $-(Kw)_i/\|G\|_F$（正值即一阶受损）。在 Qwen 800 个真实位置（`initial / teacher` 各 400）上：

- **大面积一阶损伤**：在 `u960`，平均 head 下降方向一阶伤害 **`34.26% / 43.24%`**（RKL，initial/teacher bank）和 **`27.99% / 41.74%`**（FKL）的位置；
- **两大主残差组间直接负余弦**：终态两大主残差组 `same_top1` 与 `ordinary_disagreement` 的输出梯度 cosine 在四组条件中全部为负（RKL: **`−0.1672 / −0.0784`**；FKL: **`−0.0992 / −0.0444`**）；
- **单推难组的伴随代价**：把全部 head 预算集中到初始 RKL 最高的 20% 难组时，难组收益升至 `1.40`（均值方向为 `1.12`），其余 80% 位置的净收益则从 `+0.50` 翻负至 **`−0.09`**。

---

## 4. 前 1k vs 后段：用精确 LM Head Gram 检验冲突与同质化

针对“保留前 1k 性能不太掉，到底是因为后段互相冲突还是前后段梯度同质化”，我们在 **Qwen（400 位置/库，FP32）**与 **JustRL（384 位置汇总，BF16 backbone）**的精确 LM Head Gram 矩阵上，把位置拆为前段 $E$（`pos < 1024`）与后段 $L$（`pos >= 1024`），并排比较原始、去离群单位化与平方根外层加权三种聚合（见顶部 Fig 4 Panel B）：

| 配对 / 状态 / 来源                    |     原始 `cos(E, L)`      | 去离群 `unit_cos(E, L)` | 平方根加权 `rprox√_cos(E, L)` | 批内相干度 $\|\sum G\|/\sum\|G\|$ | `harm(all \| all)` | `harm(L \| E)`  |
| :------------------------------------ | :-----------------------: | :---------------------: | :---------------------------: | :-------------------------------: | :----------------: | :-------------: |
| **JustRL `u0` pooled**                |       **`+0.1881`**       |        `+0.1680`        |         **`+0.2025`**         |             `0.1238`              |      `30.2%`       |     `41.8%`     |
| **JustRL `u0` initial / teacher**     |    `+0.1010 / +0.1247`    |   `+0.1474 / +0.0745`   |      `+0.0718 / +0.1018`      |          `0.158 / 0.161`          |  `24.5% / 31.8%`   | `48.1% / 41.2%` |
| **JustRL `Full u160` pooled**         |         `−0.0249`         |        `+0.1245`        |           `−0.0305`           |             `0.1128`              |      `33.6%`       |     `48.4%`     |
| **JustRL `R128 u160` pooled**         |         `−0.0286`         |        `+0.0089`        |           `−0.0535`           |             `0.1082`              |      `35.7%`       |     `59.0%`     |
| **Qwen `u0` initial / teacher**       |    `+0.0903 / +0.1220`    |   `+0.1226 / +0.2048`   |   **`+0.1659`** / `+0.1056`   |          `0.119 / 0.124`          |  `37.0% / 36.3%`   | `45.1% / 50.3%` |
| **Qwen `RKL u160` initial / teacher** | **`−0.0474`** / `+0.0469` |   `+0.0821 / +0.0518`   |      `−0.0048 / +0.0774`      |          `0.125 / 0.162`          |  `30.3% / 41.0%`   | `40.8% / 50.9%` |
| **Qwen `RKL u960` initial / teacher** | **`−0.0318`** / `−0.0004` |   `+0.0775 / +0.0322`   |    **`+0.0330 / +0.0328`**    |          `0.103 / 0.142`          |  `34.5% / 43.8%`   | `39.4% / 56.6%` |

四点机制判断清楚落地：

1. **批内高度抵消是普遍底色**：无论 JustRL 还是 Qwen、前段还是后段，梯度相干度仅约 `0.10–0.26`，80%–90% 的单位置梯度幅值在求和时互相正交或相消。
2. **近同源 JustRL 的初始同向性远高于 Qwen**：JustRL `u0` 的原始前后段余弦达 **`+0.188`**（FKL 梯度下达 `+0.297`，剔除对角项的渐近矩外推为 `+0.802 / +0.917`），训练 160 步完成 92% 吸收后残余梯度才回落近零；Qwen 在 `u160` 尚余 70% 残差时，原始 `cos(E, L)` 便已转负（`−0.047`）。
3. **去离群幅值后，共享方向重新浮现**：套用逐位置单位归一化或 `RProx` 平方根外层 $w_i=1/\sqrt{2h_i+\varepsilon^2}$ 后，Qwen `u0` 的 `cos(E, L)` 由 `+0.090` 升至 **`+0.166`**、`harm(L|E)` 从 `45.1%` 降至 **`35.2%`**，`u960` 也从 `−0.032` 翻正至 **`+0.033`**。原始负余弦在很大程度上源于少数巨幅离群位置垄断了聚合方向。
4. **方法学边界**：LM Head Gram 固定了最后一层隐状态，未计入 backbone 共享层、tied embedding 输入路径与 AdamW 二阶矩预条件，不能将单层 head 近似等同于完整全参梯度。

---

## 5. 定点全参拟合与 `P3c` 零混杂受控共享头收敛

两项互补的受控实验把“模型容量”与“共享表示约束”彻底剥离：

### 5.1 定点全参拟合：坏位置单独可修到 `0.0089`，瓶颈在迁移与连带损伤

从 `R512 u160` 出发，专挑前 30 token 内的 8 个顽固坏位置（含 4 个高 KL 弱梯度饱和位置）直接全参微调 32 步，同时监控 8 个未参与训练的对照位置：

| 位置组                 | 初始平均 RKL |  RKL（lr `1e-6`）   |    RKL（lr `1e-5`）    |     FKL（lr `1e-6`）     |
| :--------------------- | :----------: | :-----------------: | :--------------------: | :----------------------: |
| **4 个饱和位置**       |   `15.20`    | `11.41`（仅修 1/4） |         `2.40`         | **`0.0089`**（全修 4/4） |
| **2 个退步有梯度位置** |   `20.63`    |       `<1e-8`       |        `<1e-8`         |        `0.000008`        |
| **8 个未拟合对照位置** |    `2.16`    |       `2.22`        | **`4.18`（损伤翻倍）** |     `2.15`（零迁移）     |

### 5.2 `P3c` 受控收敛：一旦引入共享头约束，同分布换 Loss 立刻分叉

在真实 Qwen 320 状态（exact top-63 + 精确尾桶）上，比较**可实现自由 logit** 与**受限共享头（$D=24$）**在完全固定均匀 $\mu$ 下 5 种 loss 的 300 步 Adam 收敛终点（顶部 Fig 4 Panel C，完整数值见 [p3c_controlled_equilibrium.csv](data/plateau-essence/p3c_controlled_equilibrium.csv)）：

- **可实现设定（$q \in \mathcal{M}_\Theta$）**：`RKL / FKL / TV / Bhatt / RProx-Bhatt` 全部收敛至 `RKL / FKL ≈ 0.0000`、`aligned_harm = 0.00%`，不存在任何平台分叉；
- **受限共享头设定（$q \notin \mathcal{M}_\Theta, D=24$）**：同批状态、同学习率、无 rollout 漂移下，五种 loss 各自落到自己的专属平衡点——`RKL` 拿最低 RKL（`0.0217`）、`FKL` 拿最低 FKL（`0.0278`）、`TV` 拿最低 TV（`0.0309`）却把 FKL 推高至 `0.0424`、线性 `Bhatt` 触发最高已对齐损伤（`2.76%`），而 **`RProx-Bhatt` 是唯一把已对齐损伤压至 `0.00%` 的目标**。

这与[后期平台的本质](plateau-essence.md)中的宏观轨迹构成闭环：局部几何差异不会在可实现世界造成平台，但一旦进入真实共享参数的受限流形，它就直接决定了模型最终停靠在哪个平衡点、以多大的熵形态、伤害多少已经对齐的位置。

---

## 数据与产物索引

- H1–H3 局部与共享方向数据：[intervention-summary.csv](data/rq-mechanisms/intervention-summary.csv) · [shared-span-fit.csv](data/rq-mechanisms/shared-span-fit.csv) · [direction-counterexample.csv](data/rq-mechanisms/direction-counterexample.csv) · [direction-saturation.csv](data/rq-mechanisms/direction-saturation.csv)
- H4 真实 Head 冲突与 JustRL/Qwen 前后段 Gram：[head-first-order.csv](data/rq-mechanisms/head-first-order.csv) · [head-group-cosines.csv](../../reuse-budget/prefix-budget/data/prefix-alignment/longrun-plateau/head-group-cosines.csv) · [C_gram_comparison.csv](data/justrl-qwen-validation/C_gram_comparison.csv)
- 定点拟合、18 目标扫描与 P3c 受控收敛：[qwen-token-target-fit.csv](../../reuse-budget/prefix-budget/data/prefix-alignment/qwen-token-target-fit.csv) · [real-summary.csv](../data/loss-dynamics/real-summary.csv) · [p3c_controlled_equilibrium.csv](data/plateau-essence/p3c_controlled_equilibrium.csv)

### 参考文献

[^binaryopd26]: BinaryOPD: Direction Matters More Than Magnitude in On-Policy Distillation. arXiv 2026. [arXiv:2609.33791](https://arxiv.org/abs/2609.33791)

[^topd26]: Trust Region Policy Distillation (TOP-D). arXiv 2026. [arXiv:2607.04751](https://arxiv.org/abs/2607.04751)
