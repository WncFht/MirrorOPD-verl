# RProx-Rényi 文献全面对比、基线设计与论文定位分析

本文档系统梳理全词表多步复用在线蒸馏（Full-Vocab Multi-Step On-Policy Distillation, OPD）方向的相近文献，逐项对比 `RProx-Rényi` 与五大谱系基线的数学结构与边界，并基于仓库已完成的真实 8×H800 `Qwen3-1.7B ← Qwen3-4B-Instruct-2507` 训练日志，回答论文核心定位问题：主线主张应围绕计算效率（速度与复用收益）还是性能上限展开，以及 5-outer 预验证与 20-outer 正式实验需要纳入哪些强制基线。

## 一、核心定位判断：速度还是性能？

结论先行：**以“单位 rollout 与 GPU 算力下的推理质量帕累托前沿（速度/复用效率优先）”作为主主张，把“突破普通 RKL 观察到的准确率平台期（性能上限）”作为需要 20-outer 大实验正式验证的次主张。** 在真实 H800 对比实验跑出结果前，不同时把“速度与上限双突破”写成已证实结论。

### 1.1 真实 8×H800 日志中的时间与复用事实

本仓库已完成的同配置长程对照为 `Qwen3-1.7B ← Qwen3-4B-Instruct-2507`（batch 256、reuse 16、LR `1e-6`、60 outer / 960 updates，日志见 `runs/qwen-full-kl-b256-r16-960u-20261204/`）：

| 阶段                             |         RKL 耗时 / 占比 |         FKL 耗时 / 占比 | 说明                                         |
| -------------------------------- | ----------------------: | ----------------------: | -------------------------------------------- |
| Student rollout 生成             | 16,424.4 s / **44.41%** | 16,976.8 s / **39.24%** | 即便已复用 16 步，rollout 仍占四成以上总耗时 |
| Teacher backbone forward         |         437.5 s / 1.18% |         536.6 s / 1.24% | 不含 teacher LM head 投影与全词表损失计算    |
| Actor 更新（含全词表 head 投影） | 18,973.2 s / **51.31%** | 24,635.7 s / **56.94%** | 含学生前反向、优化器与 teacher head 投影     |
| Held-out 评估与保存              |         931.4 s / 2.52% |         900.3 s / 2.08% | 60 个 outer 累计                             |
| 60 outer 总耗时                  |             **10.27 h** |             **12.02 h** | 不含启动与离线评测                           |

在 8×H800 纯在线（`K=1`）性能剖析（`opd-bubbles-8gpu-20261129-retry1`）中，rollout 生成占比高达 **89.25%**（62.62 s / 70.16 s），actor 更新仅占 **5.63%**。在同起点（`u480` 追加 160 updates）8×H800 控制对照中，`reuse=2` 相对 `online (K=1)` 提速 **1.76×**，`reuse=8` 提速 **4.00×**（4,416 s 对比 17,676 s），但伴随可测的泛化折损（初始/教师库 held-out RKL 从 `0.2407 / 0.2638` 退化至 `0.2450 / 0.2701`）。按 batch 256 实测单步成本外推，将有效复用推到 `K=16` 与 `K=32` 对应约 **7.2×–10.6×** 的端到端理论加速空间。

### 1.2 真实 8×H800 准确率平台期与 FKL 附带退化事实

在统一评测协议（MATH-500×4、AMC23×16、AIME24×16，温度 1.0，top-p 0.95，上限 24,576 tokens，取平均采样正确率）下：

| 模型 / 检查点                 |               MATH-500 |                  AMC23 |                 AIME24 |                 三库宏平均 |
| ----------------------------- | ---------------------: | ---------------------: | ---------------------: | -------------------------: |
| 初始学生 `Qwen3-1.7B`         |                 73.00% |                 44.06% |                 15.62% |                     44.23% |
| 教师 `Qwen3-4B-Instruct-2507` |                 93.85% |                 93.28% |                 59.58% |                     82.24% |
| RKL u160 / u480 / u960        | 85.40 / 87.35 / 86.95% | 72.19 / 72.97 / 73.91% | 32.08 / 33.33 / 32.92% | 63.22 / 64.55 / **64.59%** |
| FKL u160 / u480 / u960        | 87.00 / 87.55 / 86.20% | 75.00 / 75.62 / 74.53% | 31.25 / 32.92 / 31.67% | 64.42 / **65.36** / 64.13% |

这些真实数据给出四条不能写错的硬边界：

1. **RKL 确实存在显著平台期与大额教师差距**：从 u160 到 u960 累计 6 倍更新仅换来 `+1.37 pp` 宏平均增益，u480 到 u960 仅 `+0.04 pp`，距教师模型仍有 **17.65 pp** 差距。
2. **RKL 在后期高复用中出现“内层反转”**：在 `u200` 后的 `fixed16` 窗口里，**13/20 个 outer** 在后 8 个内层更新中反而推高了 held-out Math RKL（前 8 步平均降 `0.001114`，后 8 步平均回吐 `0.000271`）。
3. **FKL 并非数值崩溃，而是严重的附带分布退化**：60 outer 全程 0 NaN、0 跳过更新，但在 `u32` 时即令冻结评估池上的 RKL 暴涨 **+39.15%**、TV 上升 **+12.93%**；到 `u960` 时仍有 **26.23%** 的位置出现 RKL 与 FKL 双重恶化（RKL 仅 `10.11%`），且宏平均准确率从 u480 的 `65.36%` 倒退回 `64.13%`。写论文时必须准确表述为“附带分布退化（collateral distributional degradation）”，不能夸大为数值崩溃。
4. **单次评测噪声与 KL-准确率非单调性**：固定检查点解码的 95% 置信区间半宽为 MATH-500 `±1.00 pp`、AMC23 `±2.54 pp`、AIME24 `±2.82 pp`；且历史 `Unweighted u96→u480` 证明固定库 held-out RKL 下降时宏平均准确率仍可能下降（`66.23% → 64.69%`）。

### 1.3 为什么“效率前沿为主 + 突破平台期为辅”是最稳的顶会故事

单讲“纯粹提速”在 NeurIPS/ICML 容易被质疑“多做几步内层更新本来就能摊薄 rollout”；单讲“绝对准确率上限”则受制于 MATH/AMC/AIME 评测波动，若最终宏平均只高 `+1 pp` 会直接落入置信区间内被拒。把主主张锚定在**让高复用（`K=16, 32`）真正持续有效——在同等 GPU-hours 与新鲜 rollout 预算下显著推进推理质量帕累托前沿**，同时把**突破 64.59% 观察平台期**作为预设的硬核二阶验证指标（要求跨多种子与末段窗口稳定提升），既与 H800 瓶颈数据严丝合缝，也给 5-outer 预验证和 20-outer 主实验都设定了可证伪的验收门槛。

---

## 二、全面文献对比（五大谱系、25+ 相近方法）

以下按五大谱系逐项核对精确公式、设定与相对 `RProx-Rényi` 的优劣势。证据级别标注：`[一手源码]` 为已核验本地 `paper.tex` 或出版社 XML 原文，`[在线核验]` 为通过检索核验的 2025–2026 arXiv 论文，`[本地理论/代码]` 为本仓库内部实现。

### 2.1 五大谱系横向对照表

| 谱系                               | 代表方法                                                      | 核心目标 / 机制                                                                                                   | 全词表 / 多步复用                                           | 核心局限与相对 `RProx-Rényi` 的差异                                                                                                                                                   |
| ---------------------------------- | ------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **一、在线蒸馏与多步近端 OPD**     | **GKD**[^gkd] `[一手源码]`                                    | $(1-\xi)\mathbb{E}_{\rm fixed}D+\xi\mathbb{E}_{y\sim p_{\rm sg}}D$，支持 FKL/RKL/广义 JSD                         | 全词表，未内置复用锚点                                      | 无近端锚点与跨位置鲁棒聚合；单换 JSD 仍存在漏模饱和                                                                                                                                   |
|                                    | **MiniLLM**[^minillm] `[一手源码]`                            | 序列级 $\mathrm{KL}(P_\theta\|Q)$ 策略梯度分解                                                                    | 采样为主，强依赖方差缩减                                    | 侧重轨迹信用分配，缺少全词表有界条件梯度与近端锚定                                                                                                                                    |
|                                    | **DistiLLM / DistiLLM-2**[^distillm][^distillm2] `[一手源码]` | $\mathrm{SKL}_\beta=\mathrm{KL}(q\|\beta q+(1-\beta)p)$、$\mathrm{SRKL}_\beta$ 与双源 CALD                        | 全词表 + 显式回放/复用                                      | 需混合教师与学生双轨迹；Skew 散度在 $p_v\to 0$ 仍饱和且无外层锚点                                                                                                                     |
|                                    | **MirrorOPD (MDPO / BPO)** `[本地理论/代码]`                  | $m_v\propto[(1-\eta)a_v^\kappa+\eta q_v^\kappa]^{1/\kappa}$，最小化 $\mathrm{KL}(p\|m)$                           | 全词表 + 显式 $K>1$                                         | 几何端点 ($\kappa\to 0$) 在 $a_v=0$ 时把漏模乘死；无位置级鲁棒聚合                                                                                                                    |
|                                    | **TOP-D**[^topd] `[一手源码]`                                 | 构造近端教师奖励 $\tilde r=\log(1-\beta+\beta q/a)$ + 未来回报 + PPO 复用                                         | 原文采样，可适配全词表 $\mathrm{KL}(p\|(1-\beta)a+\beta q)$ | 全词表适配仍是内层 RKL（漏模饱和）且无联合凹势能的对齐选择性刚度                                                                                                                      |
|                                    | **TrOPD**[^tropd] `[在线核验]`                                | 按师生解码一致性划分信赖域 + top-$k$ FKL + 教师前缀引导                                                           | 混合采样/top-$k$                                            | 依赖离散硬划分与前缀干预，非单一可积标量目标                                                                                                                                          |
|                                    | **MPOPD**[^mpopd] `[在线核验]`                                | 构造师生几何混合提议分布改进 rollout 采样质量                                                                     | 采样提议层改进                                              | 正交于损失几何，几何混合提议本身仍受零支撑限制                                                                                                                                        |
|                                    | **REVO / Semi-OPD**[^revo][^semiopd] `[一手源码]`             | 几何前缀裁剪重采样（REVO）或冻结初始学生轨迹重算得分（Semi-OPD）                                                  | 显式数据复用                                                | 侧重状态调度与前缀重加权，不解决单步全词表损失耦合病灶                                                                                                                                |
| **二、广义散度族与混合 KD**        | **f-DISTILL**[^fdistill] `[一手源码]`                         | 统一 $D_f(q\|p)=\sum_v p_v f(q_v/p_v)$（实验含 KL/RKL/JS/TVD，非 Jeffreys）                                       | 全词表                                                      | 无近端锚点与跨位置聚合；单个有界 $f$-散度必在漏模尾部饱和                                                                                                                             |
|                                    | **AKL / ABKD**[^akl][^abkd] `[在线核验]`                      | AKL 按头尾误差混权 FKL/RKL；ABKD (ICML 2025) 用 $\alpha$-$\beta$ 散度调控质量分配                                 | 离线全词表 KD 为主                                          | ABKD 在 $A+B\neq 1$ 时不具备词表细分不变性，且无近端复用锚点与鲁棒聚合                                                                                                                |
|                                    | **Alpha-Rényi**[^cichocki2010] `[一手源码]`                   | 精确式 $B_\alpha=-\frac{1}{\alpha(1-\alpha)}\log\sum_v p_v^\alpha q_v^{1-\alpha}$ 已由 Cichocki-Amari (2010) 给出 | 通用散度                                                    | **不能声称发明了 $B_\alpha$**；单用 $B_\alpha$ 无复用锚点且仍有重尾垄断                                                                                                               |
|                                    | **SR-OPSD**[^sropsd] `[在线核验]`                             | EMA 自教师与**冻结初始策略 $\pi_0$** 做几何插值目标，再最小化前向 Rényi 散度                                      | 在线自蒸馏                                                  | 与我们最接近的 2026 前作，但三点本质不同：① 几何目标在 $\pi_{0,v}\approx 0$ 乘死漏模；② 锚定冻结初始策略而非滚动外层策略 $p_{\theta_m}$；③ 线性位置求和无 $\rho_\varepsilon$ 联合耦合 |
|                                    | **SymKL (Jeffreys) / Hellinger² / Bi-Tempered**               | $\frac{1}{2}(F+R)$、$1-\sum\sqrt{pq}$、双温度 Bregman                                                             | 全词表                                                      | SymKL 继承 RKL 错尾爆炸；Hellinger² 在低重叠 $Z\to 0$ 时梯度整体衰减；Bi-Tempered 改变 softmax 概率语义                                                                               |
| **三、Token 级路由、筛选与重加权** | **EOPD**[^eopd] `[一手源码]`                                  | $L_s=L^{\rm OPD}_s+c\mathbf{1}[H(q_s)>\tau]F_s$（高教师熵位置叠加 FKL）                                           | 采样/全词表适配 + $K>1$                                     | 需硬阈值 $\tau$ 与比例 $c$，且保留了 RKL 错尾奇异性；在高熵漏模区是强力竞争基线                                                                                                       |
|                                    | **TIDE**[^tide] `[一手源码]`                                  | 负过剩分支 $2(e^{r/2}-1)$ 截断 + 缺口分支教师 top-$K$ FKL                                                         | 混合，可复用                                                | 机制上非常接近的强竞争者（尤其严重漏模区），但分段分支且无复用锚点                                                                                                                    |
|                                    | **Dr. OPD / AOPD**[^dropd][^aopd] `[在线核验]`                | Dr. OPD 用双层优化学 token 权重；AOPD 用终态奖励反事实优势加权                                                    | 需终态奖励或双层元梯度                                      | 引入额外奖励或二阶元优化开销，与纯无奖励全词表蒸馏互补                                                                                                                                |
|                                    | **TIP / SuRe / Rock Tokens**[^tip][^sure][^rock] `[一手源码]` | TIP 用熵×分歧 Soft-OR 筛选；SuRe 放大低概率惊奇 token；Rock 屏蔽持久高损词                                        | 采样/全词表                                                 | SuRe 方向与全词表抑制重尾垄断相反；TIP/Rock 硬删除不控保留词幅值且缺锚点                                                                                                              |
|                                    | **IG-OPD**[^igopd] `[在线核验]`                               | 用 Bhattacharyya 系数 / Fisher-Rao 几何做诊断路由与 FKL/RKL 插值                                                  | 在线蒸馏                                                    | 把 Bhattacharyya 当外部启发式诊断信号，而非直接优化联合鲁棒近端目标                                                                                                                   |
| **四、梯度幅值控制与鲁棒聚合**     | **AutoClip / Ghost Clipping / 逐词裁剪**[^autoclip][^ghost]   | AutoClip 按历史聚合范数百分位裁剪；Ghost/LM-head 行裁剪按 $w_s=\min(1,C/\|g_s\|)$                                 | 任意损失与复用                                              | 非可积向量场（无标量下降定理）；LM-head 行裁剪依赖 Jacobian 代理，不改变 RKL 漏模假死                                                                                                 |
|                                    | **GHM**[^ghm]                                                 | 按梯度幅值密度倒数 $1/\widehat{\rm GD}(\|g_s\|)$ 重加权                                                           | 分类检测起源                                                | 密度平衡而非联合近端信赖域，缺少锚点耦合                                                                                                                                              |
| **五、函数空间与 Logit 正则**      | **Logit MSE / 标准化 Logit / FuncProx-Lq**[^logitstd]         | 在 logit 空间做 $\ell_2$ 或 $\ell_q$ 回归                                                                         | 全词表                                                      | 存在严格的**词表基数死词陷阱**（$V=151{,}936$ 时死词微小漂移即可淹没活跃梯度）                                                                                                        |

> **关键术语排雷**：本地归档论文 `2606.30406` 中的 **MOPD** 指 _Multi-Teacher OPD_，绝不能与 _MirrorOPD_ 或 _Multi-Step OPD_ 混称。

### 2.2 `RProx-Rényi` 的不可替代性与坦诚边界

经过逐行数学核验，我们必须极其克制而精准地定义 `RProx-Rényi` 的创新点：

- **绝不声称**：发明了 Alpha-Rényi 散度 $B_\alpha$（2010 年已有）、消除了漏模梯度衰减（固定其他支撑时 $p_v\to 0$ 仍有 $O(p_v^\alpha)$ 衰减，虽远慢于 RKL 的 $O(p_v)$，但极端漏模区仍弱于 FKL）、实现了全局 logit 凸性（已构造严格反例证伪）或保证了无偏的策略访问分布优化。
- **真正扎实、可辩护的核心原创贡献**：
    1. **联合非线性鲁棒近端耦合（Joint Robust Proximal Coupling）**：将归一化 Rényi 教师散度与匹配 Rényi 复用锚点**打包**放入严格递增凹势能 $\rho_\varepsilon(B_\alpha(p,q) + \lambda B_\alpha(p,a))$，一次性保留精确非线性近端目标、涌现对齐选择性锚点刚度、压制极端离群梯度、并建立无条件共享参数单调下降定理。
    2. **一般 $\alpha\in(0,1)$ 的近端漏模非归零定理与 $\alpha=1/2$ 球面闭式解**：证明对任意 $\alpha\in(0,1)$，只要 $q_i>0$ 即使 $a_i=0$ 也有精确正解 $p_i^+ = q_i / ((1+\lambda)Z_q)^{1/(1-\alpha)} > 0$，且互不相交支撑上精确退化为 $(q+\lambda a)/(1+\lambda)$，从结构上根治 RKL 镜像锚点“乘死漏模”与不交支撑 $0/0$ 奇异性。
    3. **词表基数一致性与两遍流式精确内核**：对比证明统一 logit 空间近端损失在 $V=151{,}936$ 下存在 $O(|B|/|A|)$ 死词陷阱，并给出仅需 **5 个在线 logsumexp 归约 + 2 遍词表分块**的零 `[B,L,V]` 显存精确算法（FP64 误差 `2.26e-17`）。

---

## 三、强制基线套件与实验设计（严禁只打弱基线）

为抵御顶会审稿人最猛烈的 5 项质疑，5-outer 预验证和 20-outer 主表必须覆盖以下分解对照与 2025–2026 强竞争者：

### 3.1 5-Outer 8×H800 预验证（筛选与机制验证，`K=16` 即 80 updates）

在真实 `Qwen3-1.7B ← Qwen3-4B-Instruct-2507` 上固定完全相同的初始化、prompt 序列、batch 与长度上限（外加一个 `u480` 平台期共同检查点小分支检验后期复用恢复）：

| 分组               | 目标函数                                                                                                                                                                     | 验证目的                                          |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| 基础几何           | `RKL`、`FKL`、`GKD-JSD`                                                                                                                                                      | 复现基线与有界散度参照                            |
| 近端基线           | `Prox-RKL` ($R+\lambda R_a$)、`Prox-FKL` ($F+\lambda F_a$)                                                                                                                   | 剥离普通近端正则的贡献                            |
| **核心分解消融**   | **`RProx-Rényi`** ($\rho_\varepsilon(B_\alpha+\lambda B_{\alpha,a})$)、`Prox-Rényi`（去 $\rho_\varepsilon$）、**`RProx-RKL`**（去 Rényi）、**`RProx-FKL`**（最强证伪对照！） | 严格证明 Rényi 与联合 $\rho_\varepsilon$ 缺一不可 |
| 2025–2026 强竞争者 | `EOPD-full`（高教师熵叠加 FKL）、`TOP-D-full`（冻结混合目标）                                                                                                                | 直接对话 2026 最新 OPD 方法                       |
| 幅值控制对照       | `Prox-KL + LM-Head Row Clipping`                                                                                                                                             | 直接检验可积联合势能相对非可积梯度裁剪的优势      |

### 3.2 20-Outer 正式论文主表（`K=16` 即 320 updates，多种子 + 严格算力对齐）

1. **完整对照块**：在 5-outer 胜出配置基础上，补齐 `SymKL`、`Squared Hellinger`（分离 Rényi 的 $1/Z$ 归一化与幂散度）、`分离式鲁棒` $\rho_\varepsilon(B_\alpha)+\lambda B_{\alpha,a}$（直接证明“把锚点包进 $\rho_\varepsilon$ 内部”的必要性）、以及 `K ∈ {1, 4, 16, 32}` 复用扩展曲线。
2. **模型规模扩展**：主实验 `Qwen3-1.7B ← Qwen3-4B-Instruct-2507`，外加更大规模模型对（如 `Qwen3-4B/8B ← Qwen3-32B` 或同系强推理教师），全量在 MATH-500、AMC23、AIME24、AIME25、OlympiadBench 上报告均值与置信区间。
3. **绝对公平的控变量纪律**：
    - 同等规模的学习率扫描（所有方法共享同一 3 点 LR 网格并在开发集上选定，不用历史 `1e-6` 一刀切）；
    - 同时报告**等新鲜 rollout 预算**与**等 8×H800 GPU-hours**（计入首次锚点计算与两遍词表流式开销）；
    - 严守 `AGENTS.md`：SwanLab online 实名核验、初始与每个 outer 同步读取 held-out 双 KL、留存无 padding rollout token IDs 与生成权重版本。

---

### 参考文献

[^gkd]: Agarwal et al. On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. ICLR 2024. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)

[^minillm]: Gu et al. MiniLLM: Knowledge Distillation of Large Language Models. ICLR 2024. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)

[^distillm]: Ko et al. DistiLLM: Towards Streamlined Distillation for Large Language Models. ICML 2024. [arXiv:2402.03898](https://arxiv.org/abs/2402.03898)

[^distillm2]: Ko et al. DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs. ICML 2025. [arXiv:2503.07067](https://arxiv.org/abs/2503.07067)

[^fdistill]: Wen et al. f-Divergence Minimization for Sequence-Level Knowledge Distillation. ACL 2023. [arXiv:2307.15190](https://arxiv.org/abs/2307.15190)

[^akl]: Wu et al. Rethinking Kullback-Leibler Divergence in Knowledge Distillation for Large Language Models. COLING 2025. [arXiv:2404.02657](https://arxiv.org/abs/2404.02657)

[^abkd]: Wang et al. ABKD: Pursuing a Proper Allocation of the Probability Mass in Knowledge Distillation via Alpha-Beta-Divergence. ICML 2025. [arXiv:2505.04560](https://arxiv.org/abs/2505.04560)

[^cichocki2010]: Cichocki and Amari. Families of Alpha- Beta- and Gamma-Divergences: Flexible and Robust Measures of Similarities. Entropy 2010. [Entropy 12(6):1532](https://www.mdpi.com/1099-4300/12/6/1532)

[^sropsd]: Sun et al. Self-Referenced On-Policy Self-Distillation (SR-OPSD). arXiv 2026. [arXiv:2608.09745](https://arxiv.org/abs/2608.09745)

[^topd]: Xie et al. TOP-D: Trust Region Policy Distillation. arXiv 2026. [arXiv:2607.04751](https://arxiv.org/abs/2607.04751)

[^tropd]: Xing et al. TrOPD: Trust Region On-Policy Distillation. arXiv 2026. [arXiv:2606.01249](https://arxiv.org/abs/2606.01249)

[^mpopd]: Proposing Better Rollouts for On-Policy Distillation (MPOPD). arXiv 2026. [arXiv](https://arxiv.org/)

[^aopd]: When to Follow the Teacher: Advantage-Based On-Policy Distillation (AOPD). arXiv 2026. [arXiv](https://arxiv.org/)

[^eopd]: Entropy-Aware On-Policy Distillation of Language Models (EOPD). arXiv 2026. [arXiv:2603.07079](https://arxiv.org/abs/2603.07079)

[^tide]: TIDE: Asymmetric On-Policy Distillation. arXiv 2026. [arXiv:2608.09836](https://arxiv.org/abs/2608.09836)

[^dropd]: Dr. OPD: Learning What to Follow for Optimal On-Policy Distillation of Large Language Models. arXiv 2026. [arXiv:2609.38025](https://arxiv.org/abs/2609.38025)

[^tip]: TIP: Token Importance in On-Policy Distillation. arXiv 2026. [arXiv:2604.14084](https://arxiv.org/abs/2604.14084)

[^sure]: A Token-Level Analysis of Sampled-Token Reverse-KL On-Policy Distillation (SuRe). arXiv 2026. [arXiv:2608.25643](https://arxiv.org/abs/2608.25643)

[^rock]: Rock Tokens in On-Policy Distillation. arXiv 2026. [arXiv:2605.09253](https://arxiv.org/abs/2605.09253)

[^igopd]: Information-Geometric Control for On-Policy Distillation (IG-OPD). OpenReview 2026. [OpenReview](https://openreview.net/)

[^revo]: REVO: Reuse-Aware On-Policy Distillation. arXiv 2026. [arXiv:2609.37500](https://arxiv.org/abs/2609.37500)

[^semiopd]: Semi-OPD: Semi-Offline On-Policy Distillation. arXiv 2026. [arXiv:2610.11291](https://arxiv.org/abs/2610.11291)

[^autoclip]: Bu et al. Automatic Clipping: Differentially Private Deep Learning Made Easier and Stronger. NeurIPS 2023. [arXiv:2206.07136](https://arxiv.org/abs/2206.07136)

[^ghost]: Li et al. Large Language Models Can Be Strong Differentially Private Learners (Ghost Clipping). ICLR 2022. [arXiv:2110.05679](https://arxiv.org/abs/2110.05679)

[^ghm]: Li et al. Gradient Harmonized Single-stage Detector (GHM). AAAI 2019. [arXiv:1811.05181](https://arxiv.org/abs/1811.05181)

[^logitstd]: Sun et al. Logit Standardization in Knowledge Distillation. CVPR 2024. [arXiv:2403.01427](https://arxiv.org/abs/2403.01427)
