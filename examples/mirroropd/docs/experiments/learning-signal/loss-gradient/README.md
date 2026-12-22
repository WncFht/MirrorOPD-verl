# Loss 与梯度学习动态专题

本专题系统回答全词表 On-Policy Distillation（OPD）长程训练与高复用（`reuse=16`）中的五个核心问题：**训练到底在学哪些 token、后期平台由何而来（为何大装小与同尺寸同样卡平台，为何换 rollout policy 或换 loss 会收敛到不同平台）、近同源与跨模式师生对为何呈现量级分化、提高学习率对异源纯 RKL/FKL 有何作用，以及怎样把机制诊断收束成可验证的训练干预。**

## 一句话总纲

本仓 42 组师生权重对的实证已经证伪“平台只因学生太小、装不下教师（$q \notin \mathcal{M}_\Theta$）”的全局容量假说：更大容量学生学更小教师（`7B ← 1.5B`、`1.7B ← 0.6B`、`3B ← 1B`）以及同架构同尺寸配对（$\theta_T \in \Theta$ 严格成立）同样会在有限预算下停滞在高残差区。后期平台的真正机制是**小步幅有限预算下的局部可达性与跨状态传播瓶颈**——在当前参数邻域内，剩余教师修正落在响应算子 $\mathcal{K}_{\mu\mu}=J_\mu J_\mu^\top$ 的慢速且碎片化特征方向上，批内拟合难以传播到未见状态（弱吸收配对 `训练−留出` 落差达 `+41.24pp`），末阶段约 **44%–49%** 的改善 token 立刻反转、TV 变动 **94.7%–96.4%** 互相抵消。将任意复合损失 $\mathcal{L}_{\mu,\ell}(\theta)=\mathbb{E}_{h\sim\mu}[\phi(\ell_h)]$ 写为统一有效状态测度方程：

$$
\nabla_\theta \mathcal{L}_{\mu,\ell}(\theta)
= Z_{\mu,\ell}(\theta)\;\mathbb{E}_{h\sim\widetilde{\mu}_\ell}\!\Big[\,J_h(\theta)^\top \hat{g}_{\ell,h}(\theta)\,\Big],
\qquad
\widetilde{\mu}_\ell(dh) \propto \phi'(\ell_h)\,\Vert g_{\ell,h}(\theta)\Vert_2\,\mu(dh).
$$

只要仍处于慢速准均衡邻域，改变**访问分布 $\mu$（rollout policy）**或改变**损失函数 $(\phi,\ell)$** 都会重塑有效状态权重 $\widetilde{\mu}_\ell$（同时 $\hat{g}_{\ell,h}$ 改变状态内投影方向），即使在严格全局可实现网络中，也会产生可逆的策略跷跷板与损失平台分叉。

## 八篇专题阅读路线

按“宏观现象 → 微观学习构成 → 平台本质 → 局部与共享几何 → Token 筛选文献 → 干预验证 → 学习率与破局”七步展开，每篇承担唯一主问题：

| 顺序 | 文档                                                        | 唯一核心问题                                                                                                                   | 核心图件与数据入口                                                                                                                                                                                                                                                                                                                                                                                               |
| :--: | :---------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|  0   | 本页                                                        | 整体理论主线、实验总体与证据边界是什么？                                                                                       | 四层更新链条与全总体登记表                                                                                                                                                                                                                                                                                                                                                                                       |
|  1   | [宏观动态与跨配对鸿沟](training.md)                         | RKL/FKL 全程学到了多少、代价是什么？近同源 JustRL 与跨模式 Qwen 差在哪里？                                                     | [Fig 1](figures/v2/fig1_justrl_vs_qwen_dynamics.png)（JustRL vs Qwen 十分位吸收、误伤与 24k 触顶率）                                                                                                                                                                                                                                                                                                             |
|  2   | [微观学习信号构成](token-composition.md)                    | OPD 真正在学哪批 token？数量、词性、位置分布与 TIP 双轴实测如何？                                                              | [Fig 2](figures/v2/fig2_token_learning_anatomy.png)（TIP 四象限、绝对位置曲线、u960 胜负互斥群体）                                                                                                                                                                                                                                                                                                               |
|  3   | [后期平台的本质](plateau-essence.md)                        | 为什么不是全局容量不足？局部可达性、跨状态算子与有效状态测度如何统一解释策略与损失平台？                                       | [Fig 3](figures/v2/fig3_plateau_oscillation_and_policies.png) + [42 配对/81 臂/960 位置量化](data/rootcause-and-solutions/)                                                                                                                                                                                                                                                                                      |
|  4   | [局部几何与共享参数干涉](geometry.md)                       | 单位置可修且后段可学，为何放到共享参数里会打架？前后段梯度是否同质化？                                                         | [Fig 4](figures/v2/fig4_loss_equilibrium_and_head_gram.png)（熵双向分叉、LM Head 前后段余弦、P3c 受控收敛）                                                                                                                                                                                                                                                                                                      |
|  5   | [Token 筛选与截断文献综合](token-selection-and-horizons.md) | Semi-OPD、Rethinking OPD、TIP、Prune/Flash-OPD、ADWIN、STOPD/SH-OPD 的共同本质是什么？                                         | [Fig 5](figures/v2/fig5_prefix_transfer_and_dispersion.png)（JustRL R128 后段迁移与跨策略平台离散度）                                                                                                                                                                                                                                                                                                            |
|  6   | [干预验证与 `RProx-Bhatt` 实测](controls.md)                | 每种病灶对应什么干预？CPU 基准与 8×H800 `v4` 6 臂实测验证了什么？                                                              | [Fig 6](figures/v2/fig6_intervention_rprox_closure.png)（Head 护栏、6 臂 u80 双 KL 前沿与 Best-25% 保护）                                                                                                                                                                                                                                                                                                        |
|  7   | [学习率动力学、文献谱系与破局路线](lr-and-solutions.md)     | OPD 文献在哪些师生对上测了 LR、结论是什么？异源纯 RKL/FKL 提 LR 会发生什么？准确率、权重几何与成功标签可读出性是否支持破平台？ | [准确率图](figures/lr-u160-accuracy-20261215.png) · [权重与激活图](data/lr-accuracy-2026-12-14/geometry-u160/lr-u160-accuracy-geometry.png) · [feature geometry 图](figures/lr-u160-feature-geometry-20261215.png) · [线性读出图](figures/lr-u160-linear-readout-auc-20261215.png) · [面板敏感性图](figures/lr-u160-readout-panel-sensitivity-20261215.png) · [AUC 汇总](data/lr-readout-2026-12-15/summary.csv) |

下游数学准确率维护在[任务评测专题](../../reuse-budget/checkpoint-accuracy/README.md)；前缀硬/软预算完整长跑见[前缀预算专题](../../reuse-budget/prefix-budget/README.md)；完整数学推导见[平台根因与统一算子推导](data/rootcause-and-solutions/theory_derivation.md)、[固定前缀理论](../../../theory/fixed-prefix.md)、[镜像下降理论](../../../theory/mirror-descent/objectives.md)与[蒸馏几何理论](../../../theory/distillation-geometry.md)。

## 一次 OPD 更新的四层链条

```mermaid
flowchart LR
    X["题目与生成策略"] --> H["1. 访问分布 μ(h) 与完成状态"]
    H --> G["2. 局部几何: 误差与 logit 梯度 g_h"]
    G --> J["3. 有效测度与共享参数映射: sum w_h J_h^T g_h"]
    J --> U["4. 裁剪、AdamW、LR 步幅与参数位移 Δθ"]
    U --> N["新策略 p_θ 与新访问分布"]
    N --> H
```

这条链条区分了五组常被混淆的现象：高 loss 不等于强输出梯度（RKL 饱和）；强输出梯度 $g_h$ 不等于有利参数投影 $J_h^\top g_h$（共享参数冲突）；全局存在解（$\theta_T \in \Theta$）不等于有限步局部可达与跨状态可传播；批内拟合下降不等于未见前缀迁移；条件分布均值改善不等于答案完成后的自然停止（EOS 覆盖缺口）。

## 实验总体与测量口径（集中登记）

全专题所有数字均来自以下 9 类可复算总体，后文直接引用总体简称：

| 总体简称                                        | 模型对与训练配置                                                                                                                                            | 规模与精度                                                                             | 核心用途                                                                                              |
| :---------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------- |
| **Qwen 348.6 万固定池**                         | `Qwen3-1.7B ← Qwen3-4B-Instruct-2507`；Full RKL（`mirror/mdpo, kappa=0, eta=1`，锚点系数 `0`）vs Full FKL；batch 256、reuse 16、960u、lr `1e-6`、token-mean | 训练集外 30 题 × 22 来源 = 660 条回答、**3,486,193 位置** × 21 状态；全 FP32           | 冻结输入追踪 TV/RKL/FKL、TIP 象限、跨阶段符号翻转、u960 胜负群体与熵分叉                              |
| **Qwen RQ4 / Head Gram / 隐式测度**             | 同上主长跑的 `initial / RKL-u160,u960 / FKL-u160,u960`                                                                                                      | 960 完整 `151,936` 词表位置（CPU FP64）+ 800 位置精确 LM Head Gram                     | H1–H4 机制隔离、6 损失 `ESS/N` 与 Top-1%/Aligned-50% 隐式测度量化、Head 护栏与 `P3c`                  |
| **42 组师生权重对 + 18 组来源矩阵**             | 全仓 42 组师生配对（50 输入条件，47 清洗对照）+ JustRL / Polaris / Qwen 各 6 来源（`S0/S/TM/PM/LM/T`）640u                                                  | 1,000 个固定留出指标复算（误差 `6.66e-16`）+ 完整梯度 Gram 谱重算                      | 证伪全局容量假说，量化 `训练−留出` 落差、Jacobian 可达度 $A$ 与 6 来源跷跷板                          |
| **Qwen u480 策略分叉与单批复用**                | `runs/reuse-compare-20261124/`：同模型对、Full RKL、batch 64、从共同 `u480` 续训至 `u640` 及单批 `long0/160/480`                                            | 固定 `initial256 + teacher64` 逐 update 读出 + `cap1024 vs cap7168` 480u 对照          | 剥离 `1.8%–2.3%` 浅层 reuse 抬升，直接证明 `u480→u560→u640` 可逆策略跷跷板                            |
| **JustRL vs Qwen 前缀预算 & CPU 探针**          | JustRL（`R1-1.5B ← JustRL-1.5B`）vs Qwen（`1.7B ← 4B-Instruct`）；batch 64、reuse 16、160u/480u + 8 条长度分层 CPU 探针（`13,178` 位置）                    | 固定双库分 decile/窗口统计 + MATH500/AMC23/AIME24 评测（24k cap）+ 384 位置 Head Gram  | 跨配对吸收效率、前缀迁移、策略离散度与 24k 触顶率对照                                                 |
| **全局可实现 81 臂 & 82 臂受控基准**            | 双层非线性网络（零填充严格验证 $\max \vert \text{logit err}\vert=0$），覆盖近同源、旋转同尺寸与小 `2.5×–2.6×` 教师；3 种子 81 臂 + 2 种子 82 臂             | SwanLab 在线记录（`9so84fmc` / `bxff0a55`），FP32 精确 KL / CKA / 权重位移 / `ESS/N`   | 零混杂验证全局可实现条件下的有限预算平台、主动跷跷板与五类破局杠杆排名                                |
| **Qwen 5-outer `v4` 干预 pilot**                | `runs/rprox-5outer-pilot-20261206-v4/`：batch 256、reuse 16、5 outer（80u），6 臂配对（含后续 `top-d / eopd / prox-eopd`）                                  | 固定 `initial256 + teacher64` 逐 outer 双 KL + 320 轨迹 Best-25% 损伤审计              | 在真实 8×H800 训练中验证几何、平方根外层与滚动锚点 `2×2` 消融                                         |
| **历史异源 LR 五组对照**                        | `Qwen FKL 3e-7 vs 1e-6`、`Qwen E124–E129 Muon/SGD`、`Polaris 冷/暖 1e-6 vs 3e-6`、`Polaris B2`、`Qwen 定点 1e-6 vs 1e-5`                                    | 固定双库 RKL/FKL、196 矩阵 FP64 SVD 与 `fresh J`                                       | 锁定异源配对下调低/调高 LR 的时间轴缩放、BF16 舍入与 `teacher-bank` 恶化边界                          |
| **Qwen 异源纯 RKL/FKL 提 LR 探针（`Job 187`）** | `runs/qwen-lr-probe-20261207/`：`Qwen3-1.7B ← Qwen3-4B-Instruct-2507`，batch 256、`reuse=16`、`3 outer (u48)`，纯 Full-RKL / Full-FKL × `{3e-6, 1e-5}`      | 固定 `initial256 + teacher64` 逐 outer 双 KL + 过滤前 rollout token 归档；SwanLab 在线 | 对标已有 `lr=1e-6` 的同更新（`u48`）与同 LR-时间（`u144 / u480`）基线。Job 183 是未进入训练的初次提交 |

> **统一证据边界**：固定池的 95% bootstrap 区间反映有限题目抽样不确定性，而非多训练 seed 区间；JustRL CPU 探针采用 BF16 backbone 与长度分层小面板，不作与 Qwen 全池的严格同总体推断；LM Head Gram 与 960 位置隐式测度仅衡量输出层一阶几何，不包含 backbone 参数与 AdamW 二阶预条件；81/82 臂受控网络用于隔离因果机制，不能直接将解锁步幅比例外推至真实 LLM 的语言先验保护边界。

## 数据与重绘入口

- 全套新图与重绘脚本（已通过 `fv.audit` 零问题校验）：[figures/v2/build_figures.py](figures/v2/build_figures.py)
- 平台根因理论、42 配对审计、960 位置量化与 81/82 臂受控产物：[data/rootcause-and-solutions/](data/rootcause-and-solutions/theory_derivation.md)
- 整理后的研究与实验驱动脚本：`examples/mirroropd/research/studies/coherence_plateau/plateau_rootcause/` (`ff7b2ecd0:examples/mirroropd/research/studies/coherence_plateau/plateau_rootcause/`)
- 历史平台本质与策略/损失分叉数据：[data/plateau-essence/summary.json](data/plateau-essence/summary.json) · [data/justrl-qwen-validation/REPORT.md](data/justrl-qwen-validation/REPORT.md)
