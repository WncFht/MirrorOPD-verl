# 鲁棒近端 Bhattacharyya 蒸馏：面向高复用在线蒸馏的无自然梯度第一性原理 Fisher–Rao 几何（`RProx-Bhatt`）

> **文稿格式与双语同步（ICML 规范）**：本文为 ICML 规范英文投稿主稿 [2026-12-06-rprox-renyi-paper-draft.md](2026-12-06-rprox-renyi-paper-draft.md) 的一比一逐节对应中文版本，配套独立维护的完整推导与文献综述手册见 [2026-12-07-RProx-Bhatt 理论推导与文献脉络综述.md](2026-12-07-RProx-Bhatt理论推导与文献脉络综述.md)。第 3 节的 8×H800 长程实测数据与附录 B 的 FP64 定理/内核核验均来自已完成运行与精确数值校验；第 6 节全部多模型对全规模训练表格明确标注 `[待 8×H800 实跑]`，不编造任何数值。

---

## 摘要

全词表在线蒸馏（Full-Vocabulary On-Policy Distillation, OPD）同时消除了离线监督微调的暴露偏差与采样 token 策略梯度的单步动作方差，但在长思维链与代码生成任务上，其墙钟耗时主要由自回归 rollout 生成主导。将每批 rollout 复用于多步内层梯度更新（$K \gg 1$）可直接摊薄采样成本，然而标准近端蒸馏目标在高复用下面临尖锐权衡：反向 KL（RKL）锚点压抑漏掉的教师模式并过早陷入平台期，前向 KL（FKL）更新则在已对齐位置上引发显著的附带分布退化。我们从第一性原理指出，这一壁垒源于在共享神经网络参数上将非对称单位置散度与线性 batch 均值、均匀锚点刚度绑定在一起。我们不引入在大模型规模下代价高昂的参数空间自然梯度（NGD / K-FAC），而是直接由输出概率单纯形 $\Delta_V$ 上的四条公理推导出**鲁棒近端 Bhattacharyya 蒸馏（`RProx-Bhatt`）**：

$$\mathcal{L}_{\mathrm{RProx\text{-}Bhatt}}(\theta;\theta_m)=\frac{1}{N}\sum_{s=1}^{N}\left(\sqrt{\,2B(p_{\theta,s},q_s)+2\lambda B(p_{\theta,s},p_{\theta_m,s})+\varepsilon^2\,}-\varepsilon\right),\qquad B(p,t)=-4\log\sum_{v=1}^{V}\sqrt{p_v t_v}.$$

我们证明了 $B=-4\log C$ 中的对数对普通一阶优化器（AdamW）不可或缺：平方 Hellinger 与精确 Fisher–Rao 距离在低重叠区的欧氏 logit 梯度按 $O(C)$ 坍缩（除非配自然梯度预条件），而 $B$ 直接在标量损失内部解析消去前置因子 $C$，并通过普通反向传播自动将输出 Fisher 矩阵拉回为精确的参数空间信赖域 $\lambda w_s J_s^\top S(a_{m,s}) J_s$。将匹配近端和整体嵌入 Charbonnier / Pseudo-Huber 平方根后，每个位置唯一的内点球面 Bhattacharyya 质心（$\lambda=1$ 时即精确 Fisher–Rao 测地线中点）保持不变，同时跨位置聚合封顶重尾离群梯度，并在已对齐位置自动放大锚点恢复曲率。我们建立了唯一性、低重叠双度量几何、涌现对齐选择性锚点刚度、无条件固定状态外层下降与词表基数一致性等定理，配套两遍五归约词表流式精确内核，并设计了跨三架构族、四任务领域的全规模 8×H800 实验与正交因果消融体系。

---

## 1. 引言

在线蒸馏（On-Policy Distillation, OPD）广泛用于紧凑型推理与代码大语言模型的后训练，将知识蒸馏的密集 token 级监督与强化学习无暴露偏差的轨迹探索结合在一起。在本文研究的全词表多步复用设定下，OPD 建模为关于共享神经网络参数 $\theta$ 的外—内双层非线性近端点优化问题：

$$\theta_{m+1} \approx \arg\min_{\theta} \; \frac{1}{N} \sum_{s \in \mathcal{S}_m} \Phi\big(p_{\theta,s}, q_s, p_{\theta_m, s}\big), \qquad \mathcal{S}_m \sim \pi_{\theta_m}, \tag{1}$$

其中每批刷新得到的 rollout 状态集 $\mathcal{S}_m$ 会被复用于 $K \ge 1$ 步内层梯度更新。在模型（1）中，$p_{\theta,s} = \operatorname{softmax}(z_s(\theta)) \in \Delta_V$ 表示词表规模 $V$ 上的学生下一 token 分布，$q_s \in \Delta_V$ 为冻结的全词表教师分布，$a_{m,s} = p_{\theta_m, s}$ 为冻结的外层起点锚点分布，$\Phi$ 将师生分布差异与约束 $K$ 步复用离策略漂移的近端锚点惩罚耦合在一起。求解（1）的通用框架采用双时间尺度的近端策略迭代范式：外层第 $m$ 轮执行自回归 rollout 采样与教师打分，内层围绕冻结外层代理目标连续执行 $K$ 步重算 $p_{\theta^{(k)}, s}$ 的小批量随机梯度更新。

围绕（1）的求解与改进已经演化出四条代表性研究脉络。第一条脉络着眼于单位置散度几何，通过替换逐状态差异 $D$——从寻模的反向 KL（RKL）、覆模的前向 KL（FKL），到有界 Jensen–Shannon 散度、偏斜 KL 与 $\alpha$-$\beta$ 散度——在单点精度与模式覆盖之间寻求折中。第二条脉络借鉴离策略强化学习与信息几何信赖域思想，通过引入显式 KL 锚点、冻结混合教师、采样配分函数近似，或配套自然梯度预条件的 Hellinger / Fisher–Rao 自蒸馏惩罚来稳定多步复用更新。第三条脉络面向 batch 内跨位置聚合，利用熵/分歧路由、选择性 token 掩码、纯符号方向奖励或逐样本梯度裁剪抑制极端残差对共享权重的冲击。第四条脉络则直接作用于采样与状态访问层，通过混合提议 rollout、轨迹回放调度或前缀重要性采样校正来缓解离策略状态偏移。

尽管机制各异，现有全词表近端 OPD 目标函数在结构上具有一个共同模式——将*单位置近端几何*与*跨位置共享参数聚合*割裂处理，采用非对称 KL 散度的线性均值与位置无关锚点系数 $\lambda$——然而一旦为了摊薄 OPD 主导性的自回归生成开销而引入高复用倍率（$K \gg 1$），这种结构割裂便暴露出尖锐矛盾。具体而言，标准 RKL 近端锚点导出几何平均目标 $p_v^+ \propto a_v^{\lambda/(1+\lambda)} q_v^{1/(1+\lambda)}$，在学生漏掉的教师模式（$a_v \approx 0$）上显著压抑恢复，同时保留无界错尾对数比梯度，导致漏模恢复不彻底与后期收益平台化。反过来，FKL 近端锚点导出算术平均目标，在大词表支撑外尾词上线性铺散概率质量，引发显著的反向 KL 抬升与已对齐位置上的附带分布退化。在跨位置聚合上，线性平均使极少数极端分歧位置（包含大量排版与分词边界离群值）在进入优化器预条件前主导聚合梯度。与此同时，均匀锚点 $\lambda$ 既不足以保护已对齐位置（其退化源于二阶 Fisher 漂移而非一阶误差），又过度束缚错位困难位置的修正，而 detached 梯度裁剪、硬掩码或零幅值符号奖励则分别牺牲了标量可积性或开环自适应信赖域所需的分歧尺度信息。

本文的核心洞察在于：**将匹配的对数重叠 Bhattacharyya 近端和直接放入 Charbonnier 平方根内部——$\sqrt{2B(p_s, q_s) + 2\lambda B(p_s, a_{m,s}) + \varepsilon^2}$——能够在零参数空间自然梯度开销下，于单一可微标量目标内同时统一输出单纯形 Fisher–Rao 几何、非坍缩一阶漏模梯度与跨位置共享参数信赖域**。具体而言，我们从第一性原理推导出**鲁棒近端 Bhattacharyya 蒸馏（`RProx-Bhatt`）**：（1）在输出单纯形 $\Delta_V$ 上，$B(p,t) = -4\log\sum_v\sqrt{p_v t_v}$ 精确匹配局部 Fisher–Rao 度量，同时解析消除了导致平方 Hellinger 与精确 Fisher–Rao 在普通 AdamW 下欧氏梯度坍缩的低重叠因子 $C = \sum_v\sqrt{p_v t_v}$；（2）将 $h_s = B(p_s,q_s) + \lambda B(p_s,a_{m,s})$ 整体嵌入严格递增凹平方根中，在单位置内部无偏保留唯一的球面测地 Bhattacharyya 质心（$\lambda=1$ 时为精确 Fisher–Rao 测地线中点），在跨位置共享参数 $\theta$ 聚合上实现类几何中位数（$\ell_{2,1}$ / Weiszfeld）稳健加权；（3）普通一阶反向传播无需构造或求逆参数空间 Fisher 矩阵，即自动把输出 Fisher 矩阵拉回为 $\lambda w_s(d_s) J_s^\top S(a_{m,s}) J_s$，在已对齐位置自然放大锚点恢复曲率。我们为 `RProx-Bhatt`（及其一般 $(\alpha, r)$ Alpha–Rényi 族）设计了两遍五归约词表流式精确内核以消除 $V \ge 150\text{k}$ 下的 `[B, L, V]` 显存物化，给出带明确边界条件的理论保证，并构建跨三架构族、四任务领域的全规模 8×H800 正交消融实验体系。

本文的主要贡献有三条：

1. **第一性原理推导（`RProx-Bhatt`）与无 NGD 的 Fisher–Rao 机制**：面向普通一阶优化器（AdamW）公理化导出 `RProx-Bhatt`，证明 $-\log C$ 为何消除了 Hellinger / 精确 Fisher–Rao 在低重叠区的欧氏梯度坍缩（无需 K-FAC / NGD），同时借由普通反向传播涌现精确的、按分歧自适应的输出 Fisher 拉回信赖域。
2. **带明确适用边界的系统理论分析**：在显式内点与固定状态假设下，证明概率空间近端唯一性、严格漏模正质量与 $\alpha=1/2$ 球面测地线闭式解（$\lambda=1$ 时即精确 Fisher–Rao 中点）；建立低重叠欧氏与 Fisher 双度量二分定理、对齐选择性锚点拉回曲率与全局自界 logit 梯度界（$\varepsilon \to 0$ 仍 $\le \sqrt{1+\lambda}$）；证明任意非线性网络上的固定状态外层单调下降定理与词表基数一致性。
3. **两遍词表流式精确内核与全规模验证体系**：给出 $O(KC)$ 峰值显存的两遍五归约精确流式算法（单卡 H800、$V=151{,}936$ 耗时 `214.6 ms`、峰值显存 `3.87 GB`、FP64 误差 `< 3.2×10⁻¹⁷`），并设计隔离内层几何、校准尺度与耦合/分离锚点结构的全规模 `2×3` 正交因果实验方案。

---

## 2. 相关工作

本节按支配高复用全词表 OPD 的三条结构主线梳理相关文献。

### 2.1 在线蒸馏与镜像下降 / 近端信赖域

兼顾**在线探索**（消除暴露偏差）与**离策略复用**（摊薄 rollout 耗时）是大模型蒸馏的核心张力。GKD（Agarwal et al., 2024）与 MiniLLM（Gu et al., 2024）确立了学生轨迹上的条件散度与策略梯度蒸馏，DistiLLM（Ko et al., 2024）与 DistiLLM-2（Ko et al., 2025）引入偏斜 KL 与离策略回放缓冲。为稳定固定 rollout 上的多步更新，策略镜像下降（PMD）与近端信赖域脉络沿 Rockafellar（1976）、Teboulle（1992）、TRPO（Schulman et al., 2015）、PPO（Schulman et al., 2017）与 MDPO（Tomar et al., 2020）延伸至 Fisher–Rao PPO（FR-PPO; Lascu et al., 2025）与序列级配分近似 PMD-mean（Xu et al., 2026）。结果奖励 MDPO 需对冻结优势向量执行动作级重要性采样，PMD-mean 用平均奖励近似不可计算的序列级 $\log Z$（诱导隐式 KL–$\chi^2$ 正则）；与之不同，token 级全词表 OPD 解析枚举全部 $V$ 个动作并在两遍流式遍历内精确算出条件 $\log Z_\alpha$。在 OPD 内部，TOP-D（Xie et al., 2026）构造冻结算术混合教师，TrOPD（Xing et al., 2026）划分解码一致信赖域，REVO / AsyncOPD / Semi-OPD（2026）则从采样层管理轨迹陈旧性。

### 2.2 信息几何散度与近年几何化在线蒸馏

第二条主线将单位置差异 $D(p,q)$ 拓展至非对称 KL 之外：f-DISTILL（Wen et al., 2023）比较了 $f$-散度族（KL、RKL、JS、TVD）；AKL（Wu et al., 2025）按头尾概率质量自适应混合 FKL 与 RKL；ABKD（Wang et al., 2025）在离线全词表 KD 中引入双参数 $\alpha$-$\beta$ 散度（$\alpha=\beta=0.5$ 即平方 Hellinger）。在信息几何中，单位 Fisher 归一化的 Alpha–Rényi 族 $B_\alpha$ 由 Cichocki & Amari（2010）建立，承袭自 Bhattacharyya（1943）、Rao（1945）与 Bhattacharyya 质心优化（Nielsen & Boltz, 2011）。

两篇 2026 年同期工作在几何语言上与本文高度接近，必须明确区分：

- **GeoSD（Jukić & Titov, 2026, arXiv:2607.06855）**面向特权上下文*在线自蒸馏*中的预测漂移问题，组合了**平方 Hellinger 教师损失**、相对周期刷新检查点的 **Fisher–Rao 近端惩罚**与 **K-FAC 自然梯度预条件**。本文与 GeoSD 存在三项本质差异：（1）GeoSD 的平方 Hellinger 在低重叠区具有 $O(C)$ 欧氏 logit 梯度衰减（用于抑制不可靠自教师）并依赖 K-FAC 维持良态更新，而强外部教师 OPD 在普通 AdamW 下必须通过 $-\log C$ 保住 $O(1)$ 漏模 logit 梯度且无需 NGD；（2）GeoSD 将教师项与锚点项线性相加，`RProx-Bhatt` 则将两项耦合进同一平方根以调控跨位置权重；（3）本文给出零二阶优化器开销的两遍词表流式精确算法。
- **SR-OPSD（Sun et al., 2026, arXiv:2608.09745）**将 EMA 自教师与**冻结初始策略 $\pi_0$** 做几何插值构造单目标分布，再最小化前向 Rényi 散度 $D_\rho$。与之不同，我们锚定**滚动外层策略 $p_{\theta_m}$** 并采用对称 Bhattacharyya 近端和（支撑不相交时仍有限，区别于几何 RKL 混合），且在跨位置权重 $w_s$ 中保留师生—锚点联合分歧度信号。

### 2.3 稳健 M-估计、跨位置重加权与符号控制

稳健 M-估计（Huber, 1964）、Charbonnier / Pseudo-Huber 惩罚（Charbonnier et al., 1994）、Weiszfeld 迭代重加权（Weiszfeld, 1937）与黎曼几何中位数（Fletcher et al., 2009）以 $L_1$ 类稳健聚合替代二次 $L_2$ 均值；在生成模型蒸馏中，Song & Dhariwal（2024）展示了 Pseudo-Huber 损失对一致性蒸馏高方差离群值的稳定作用。在 LLM OPD 内部，熵/分歧门控方法（EOPD、TIDE、TIP, 2026）启发式筛选或重加权困难 token；**BinaryOPD（Lin et al., 2026, arXiv:2609.33791）**彻底舍弃散度幅值，只保留二值方向奖励 $\operatorname{sign}(\log(q/p)) \in \{-1,+1\}$（其 detached 分类得分梯度在无平局处对应变分全变差 TV 的下降方向）。从设计谱系看，`RProx-Bhatt` 处于线性散度均值与零幅值符号奖励之间：既通过 $O(h^{-1/2})$ 导数压扁极端离群幅值，又在零点附近保留平滑分歧尺度，使开环多步复用（$K \gg 1$）无需离散门控或非可积行裁剪即可区分已对齐与错位位置。

---

## 3. 预备知识与经审计的实证剖析

### 3.1 形式化设定与线性化镜像下降 vs. 非线性近端点法

在第 $m \in \{0, \dots, M-1\}$ 个外层迭代中，冻结 $\theta_m$ 并从 $\pi_{\theta_m}$ 采样轨迹 $\mathcal{D}_m = \{(x,y)\}$，收集状态集 $\mathcal{S}_m$（$|\mathcal{S}_m|=N$）及其冻结教师分布 $q_s \in \Delta_V$ 与冻结外层起点锚点 $a_{m,s} = p_{\theta_m, s} \in \Delta_V$。内层围绕冻结外层代理目标（1）连续执行 $K \ge 1$ 步重算 $p_{\theta^{(k)}, s}$ 的小批量 AdamW 更新。全文记 $S(u) = \operatorname{diag}(u) - uu^\top$ 为 logit 坐标下的分类 Fisher 信息矩阵，以 $r \in [1, 2]$ 表示外层鲁棒指数。

**与线性化 MDPO 的精确关系。** 对任意可微 Bregman 生成函数 $F$ 及其散度 $D_F(p,t) = F(p) - F(t) - \langle \nabla F(t), p - t\rangle$，非线性近端和精确恒等于冻结线性奖励 $\nabla F(q) - \nabla F(a_m)$ 的线性化镜像下降子问题：

$$D_F(p,q) + \lambda D_F(p, a_m) \;=\; (1+\lambda) D_F(p, a_m) - \big\langle p,\, \nabla F(q) - \nabla F(a_m) \big\rangle + \mathrm{const}(q, a_m).$$

取负熵 $F(p) = \sum_v p_v\log p_v$ 即得分类反向 KL 恒等式 $\mathrm{KL}(p\|q) + \lambda\mathrm{KL}(p\|a_m) \equiv -\langle p, \log q - \log a_m\rangle + (1+\lambda)\mathrm{KL}(p\|a_m)$，此时 MDPO（Tomar et al., 2020）与非线性近端点法重合。一旦离开 Bregman 散度（如改用对称 Bhattacharyya 散度 $B$）或施加非线性外层复合 $\rho_\varepsilon$，内层每步重算 $p_{\theta^{(k)}, s}$ 严格属于**广义非线性近端点法（PPM）**（Rockafellar, 1976; Teboulle, 1992），不依赖相对光滑步长限制（$\eta \le 1/L$），且对任意 $\lambda > 0$ 满足固定状态优控下降（定理 3）。

### 3.2 启发式长程实证：耗时、平台期与附带退化

表 1 汇总了代表性推理模型对 `Qwen3-1.7B ← Qwen3-4B-Instruct-2507` 上同配置 8×H800 长程训练的核验数据（batch 256、`K=16`、LR `1e-6`、60 outer / 960 updates、$V=151{,}936$；评测：MATH-500×4、AMC23×16、AIME24×16，温度 `1.0`，top-p `0.95`，回复上限 `24,576`）。

**表 1：真实 8×H800 `Qwen3-1.7B ← Qwen3-4B-Instruct-2507` 长程实验诊断数据（已核验）。**

| 检查点 / 配置                 | MATH-500 |  AMC23 | AIME24 |     宏平均 | 留出集 RKL（初始 / 教师） | 留出集 FKL（初始 / 教师） | 实测核心现象                                                    |
| ----------------------------- | -------: | -----: | -----: | ---------: | ------------------------: | ------------------------: | --------------------------------------------------------------- |
| 初始学生 `Qwen3-1.7B`（`u0`） |   73.00% | 44.06% | 15.62% |     44.23% |           0.3880 / 0.4053 |           0.3832 / 0.2644 | 起始基线                                                        |
| 教师 `Qwen3-4B-Inst-2507`     |   93.85% | 93.28% | 59.58% |     82.24% |                     0 / 0 |                     0 / 0 | 仍有 +38.01 pp 提升空间                                         |
| Full-RKL `K=16`（`u160`）     |   85.40% | 72.19% | 32.08% |     63.22% |           0.2679 / 0.3097 |           0.3047 / 0.2550 | 早期快速抬升                                                    |
| Full-RKL `K=16`（`u480`）     |   87.35% | 72.97% | 33.33% |     64.55% |           0.2435 / 0.2687 |           0.2870 / 0.2398 | 收益明显放缓                                                    |
| Full-RKL `K=16`（`u960`）     |   86.95% | 73.91% | 32.92% | **64.59%** |           0.2287 / 0.2500 |           0.2754 / 0.2273 | **`u480` 后仅 +0.04 pp；48.57% 初始漏模仍 `<0.01`**             |
| Full-FKL `K=16`（`u160`）     |   87.00% | 75.00% | 31.25% |     64.42% |           0.4350 / 0.5830 |           0.1900 / 0.1991 | **`u32` 留出 RKL 飙升至 0.519 / 0.697（冻结池 +39.15%）**       |
| Full-FKL `K=16`（`u480`）     |   87.55% | 75.62% | 32.92% |     65.36% |           0.3611 / 0.4783 |           0.1673 / 0.1709 | `u80–u480` 宏平均领先 RKL，但 RKL 持续高企                      |
| Full-FKL `K=16`（`u960`）     |   86.20% | 74.53% | 31.67% | **64.13%** |           0.3284 / 0.4197 |           0.1567 / 0.1553 | **26.23% 位置双 KL 恶化（RKL 仅 10.11%）；宏平均回落 −1.23 pp** |

同期 8×H800 耗时统计量化了高复用的系统压力：

- 纯在线（`K=1`）中，rollout 生成占单轮总耗时 **89.25%**（62.62 s / 70.16 s），actor 更新仅占 **5.63%**。
- 共同检查点 `u480` 追加 160 updates 的 8×H800 对照中，`K=2` 提速 **1.76×**，`K=8` 提速 **4.00×**（4,416 s 对比 17,676 s），但期末留出 RKL 略差（`0.2450 / 0.2701` 对比 `0.2407 / 0.2638`）；另在历史 `batch=64 / 4卡` 内层留出集探针中，后期 `13/20` 个 outer 出现内层 `8→16` 反转。
- 即便在 `K=16`（batch 256）下，rollout 仍消耗 10.27–12.02 小时总训练时间的 **44.41%**（RKL）与 **39.24%**（FKL）。

### 3.3 经审计的位置级机理剖析：三项耦合现象

对表 1 对应的 348.6 万位置固定前缀主池，结合 FP64 全词表与 LM-head Gram 诊断，分离出三项实证事实（明确标注 AdamW 边界）：

1. **RKL 漏模恢复偏慢 vs. FKL 对已对齐位置的剧烈附带退化。** 在 76,554 个初始漏模位置队列（$p_0(v^*) < 0.01, q(v^*) > 0.3$）上，RKL 到 `u960` 虽修复过半（均值 `0.0026 → 0.1428`），但仍有 **48.57%** 低于 `0.01`，是 FKL 存活率（`15.85%`，均值 `0.1600`）的 **3 倍以上**。反过来，尽管 FKL 的 logit 梯度 $p-q$ 有界且中段宏平均领先，其算术尾部拉力令占 **60.94%** 的初始已对齐位置（`初始 TV < 0.01`）条件均值 RKL 在 `u32` 暴涨 **44 倍**（`0.00226 → 0.09922`），到 `u960` 仍高 **22 倍**（`0.05104`，对比 RKL 仅 `0.00467`），贡献 `u32` 净 RKL 增幅的 `35.28%` 与终态双 KL 恶化质量的 `58.82%`（在真实 AdamW 与 `clip_grad=1.0` 下依然发生，裁剪仅触发 `<5.5%` 且 `u160` 后 `0` 触发）。
2. **聚合前的跨位置梯度集中。** 在 348.6 万位置池中，**14.09%** 的初始高分歧位置（`TV ≥ 0.4`）承载了 **74.01%** 的终态 RKL——混合了多候选推理分叉（$q_{\max}<0.9$ 占 22.27%）与排版/分词边界制造的 10–20 nats 离群尖峰，且 `95.7%–95.9%` 的终态 RKL 仍具强局部梯度。进入 AdamW 前，前 10% 位置占据 **72.3%–74.9%** 的头梯度范数（隐状态范数 `CV = 12.7%–17.6%`，集中度源于 $(p_s, q_s)$）。由于 AdamW 会跨步逐坐标重塑更新方向，单步头梯度 SGD 损伤率（`28%–43%`）不等同于全网 AdamW 损伤率，第 6 节在真实 AdamW 训练中直接检验因果效应。
3. **均匀锚点刚度错配。** 已对齐位置一阶梯度 $g_j \approx 0$，其退化源自错位位置经共享权重造成的**二阶 Fisher 漂移** $\frac{1}{2}\Delta z_j^\top S(a_j)\Delta z_j$。在 $K \gg 1$ 复用下，既保护已对齐位置又不锁死推理分叉，需要 $a_{m,j} \approx q_j$ 处高刚度、$a_{m,i}$ 远离 $q_i$ 处低刚度。

---

## 4. 第一性原理推导与方法设计（`RProx-Bhatt`）

本节面向大词表（$V \ge 150\text{k}$）与标准一阶优化器（AdamW），从第一性原理逐步导出目标函数。

### 4.1 步骤一：无自然梯度（NGD）的输出单纯形 Fisher–Rao 几何

在大模型规模下，直接维护或求逆参数空间 Fisher 矩阵（$\Delta\theta = -\eta F(\theta)^{-1} g$）或 K-FAC 预条件器代价极高且数值脆弱。但每个 token 的**输出概率单纯形** $\Delta_V^\circ$ 本身自带无需矩阵求逆的规范黎曼度量——**Fisher–Rao 度量** $g_p^{\mathrm{FR}}(\delta p, \delta p) = \sum_{v=1}^V (\delta p_v)^2 / p_v$。在平方根映射 $x = 2\sqrt{p}$（落在半径为 $2$ 的球面正卦限，$\|x\|_2 = 2$）下：

$$\|dx\|_2^2 = \sum_{v=1}^{V} \frac{(dp_v)^2}{p_v} = g_p^{\mathrm{FR}}(dp, dp), \tag{2}$$

故 $p \mapsto 2\sqrt{p}$ 是全局精确等距映射，精确测地距离为 $d_{\mathrm{FR}}(p, t) = 2\arccos C(p, t)$，其中 $C(p,t) = \sum_{v=1}^V \sqrt{p_v t_v}$ 为 Bhattacharyya 系数（Bhattacharyya, 1943; Rao, 1945）。

在 logit 坐标 $z \in \mathbb{R}^V$ 下，softmax 的 Jacobian 恰为精确分类 Fisher 矩阵 $S(p) = \operatorname{diag}(p) - pp^\top = \partial p / \partial z$。因此，只要将满足 $\nabla_z^2 D|_{p=a} = S(a)$ 的锚点散度直接写入**标量近端损失**，普通一阶反向传播便会自动完成 Fisher 曲率向参数空间的拉回：在 $\theta = \theta_m$ 处，$\nabla_z D(p, a_m)|_{p=a_m} = 0$ 精确消去网络二阶导项 $\nabla_\theta^2 z_s$，使参数空间 Hessian 自动增加 $\frac{1}{N}\sum_s \lambda w_s J_s^\top S(a_{m,s}) J_s$，全程零参数空间 Fisher 矩阵构造或求逆。

### 4.2 步骤二：从四条公理唯一导出内层散度 $B(p,t) = -4\log C$

从非线性近端模板 $\mathcal{L}(\theta;\theta_m) = \frac{1}{N}\sum_s \rho\big(D(p_{\theta,s}, q_s) + \lambda D(p_{\theta,s}, a_{m,s})\big)$ 出发，要求单状态散度 $D(p,t)$ 满足四条第一性原理公理：

1. **公理 A1（单位 Fisher 曲率与对称性）**：$\nabla_z^2 D(p,t)|_{p=t} = S(t)$ 且 $D(p,t) = D(t,p)$，令教师项与锚点项处于相同内蕴 Fisher 标尺且无单边方向偏置。
2. **公理 A2（漏模严格正质量与不相交支撑有限性）**：单位置近端最优解 $p^+ = \arg\min_{p\in\Delta_V}[D(p,q)+\lambda D(p,a)]$ 严格保持漏模正质量（$a_i=0<q_i \Rightarrow p_i^+ > 0$），且 $\operatorname{supp}(a)\cap\operatorname{supp}(q)=\emptyset$ 时目标有限。_（排除 RKL。）_
3. **公理 A3（面向普通 AdamW 的非坍缩一致有界欧氏 logit 梯度）**：$\|\nabla_z D(p,t)\|_1 \le M < \infty$ 处处成立*（排除 RKL 无界错尾梯度）*，且低重叠 $C \downarrow 0$ 时不出现全局 $O(C)$ 欧氏梯度坍缩。
4. **公理 A4（词表基数不变性与精确两遍 $O(1)$ 词表显存流式可算）**：对零概率扩充与公共比例细分严格不变*（排除 logit 空间欧氏惩罚）_，且仅需未归一化在线对数和指数归约，无需第三遍归一化遍历_（排除融合两遍核下的 JS 与混合 Skew-KL）*。

**为何公理 A3 在普通 AdamW 下排除平方 Hellinger 与精确 Fisher–Rao。** 对任意可微重叠损失 $f(C)$（$C = \sum_v\sqrt{p_v t_v}$，护航分布 $m_v = \sqrt{p_v t_v}/C$），由链式法则（见命题 1）：

$$\nabla_z f(C) = \frac{1}{2} C f'(C)(m - p), \qquad \|\nabla_z f(C)\|_{F^+} = \frac{1}{2}|f'(C)|\sqrt{1 - C^2}, \tag{3}$$

其中 $\|g\|_{F^+} = \sqrt{g^\top S(p)^+ g}$ 为内蕴 Fisher 对偶范数。对平方 Hellinger $H^2 = 2(1-C)$ 与精确 Fisher–Rao $d_{\mathrm{FR}} = 2\arccos C$，其*内蕴 Fisher 范数*在 $C \downarrow 0$ 时恒为 $O(1)$——这正是配备 K-FAC 自然梯度的 GeoSD 仍能移动低重叠位置的原因——但直接喂给普通 AdamW 的**欧氏 logit 梯度**带有前置衰减因子 $C$，在 $C=10^{-6}$ 时坍缩至 $O(10^{-7})$。

为在标量损失内部解析消去因子 $C$，必须满足 $C f'(C) = -\kappa$，唯一解出 $f(C) = -\kappa\log C$（差一常数）。推广至任意满足公理 A4 的幂次亲和度 $Z_\alpha(p,t) = \sum_v p_v^\alpha t_v^{1-\alpha}$（$\alpha\in(0,1)$），按公理 A1 校准单位 Fisher 曲率唯一确定 $\kappa = \frac{1}{\alpha(1-\alpha)}$，导出单位 Fisher Alpha–Rényi 族 $B_\alpha(p,t) = -\frac{1}{\alpha(1-\alpha)}\log Z_\alpha(p,t)$（Cichocki & Amari, 2010）。再施加对称性唯一锁定 $\alpha=1/2$，即**规范对称 Bhattacharyya 散度**：

$$B(p, t) \;=\; -4 \log Z_{1/2}(p, t), \qquad Z_{1/2}(p, t) \;=\; \sum_{v=1}^{V} \sqrt{p_v t_v}, \tag{4}$$

满足 $B(p,t) = -4\log\cos(d_{\mathrm{FR}}/2) = \frac{1}{2}d_{\mathrm{FR}}(p,t)^2 + \frac{1}{48}d_{\mathrm{FR}}(p,t)^4 + O(d_{\mathrm{FR}}^6)$，欧氏 logit 梯度 $\nabla_z B(p,t) = 2(p - m_t)$ 全局有界（$\|\nabla_z B\|_1 \le 4$），且在无需 NGD 的前提下彻底消除 $C$ 因子衰减。

### 4.3 步骤三：从跨位置稳健聚合导出外层联合平方根

记单位置匹配近端能量 $h_s(\theta) = B(p_{\theta,s}, q_s) + \lambda B(p_{\theta,s}, a_{m,s})$。线性均值 $\frac{1}{N}\sum_s h_s$ 会令重尾离群位置主导共享参数梯度，且外层起点锚点刚度恒为常数 $\lambda S(a_{m,s})$。为在单一可积标量 $\frac{1}{N}\sum_s \rho(h_s)$ 内同时解决两项问题，要求 $\rho$ 满足：

1. **单位置近端目标不变**：$\rho'(h) > 0$ 严格递增，使每个位置的 $\arg\min_p \rho(h_s(p)) = \arg\min_p h_s(p)$ 无死区偏置；
2. **涌现对齐选择性刚度与离群压制**：$\rho''(h) < 0$ 严格凹，使外层起点锚点拉回曲率 $\lambda\rho'(B(a_s,q_s)) S(a_s)$ 在已对齐处自动放大，而在大残差处按 $\rho'(h_s) \downarrow 0$ 衰减；
3. **Fisher–Rao 一阶距离齐次性与原点光滑化**：因 $2h_s = d_{\mathrm{FR}}(p_s,q_s)^2 + \lambda d_{\mathrm{FR}}(p_s,a_{m,s})^2 + O(d_{\mathrm{FR}}^4)$ 为距离平方量纲，通过光滑 Charbonnier / Pseudo-Huber 势能（Charbonnier et al., 1994；Weiszfeld 变分恒等式 $\sqrt{2h+\varepsilon^2}=\min_{\eta>0}[\frac{2h+\varepsilon^2}{2\eta}+\frac{\eta}{2}]$）转回一阶距离量纲，唯一得到 **`RProx-Bhatt`**：

$$\mathcal{L}_{\mathrm{RProx\text{-}Bhatt}}(\theta;\theta_m) \;=\; \frac{1}{N}\sum_{s \in \mathcal{S}_m} \left(\sqrt{\,2B(p_{\theta,s}, q_s) + 2\lambda B(p_{\theta,s}, a_{m,s}) + \varepsilon^2\,} - \varepsilon\right), \qquad \lambda > 0, \tag{5}$$

实现中采用防抵消形式 $\frac{2h_s}{\sqrt{2h_s+\varepsilon^2}+\varepsilon}$（默认 $\lambda=1, \varepsilon=0.1$）。令 $m_{q,s,v} = \sqrt{p_{s,v} q_{s,v}}/Z_{1/2}(p_s, q_s)$、$m_{a,s,v} = \sqrt{p_{s,v} a_{m,s,v}}/Z_{1/2}(p_s, a_{m,s})$ 及 $w_s(\theta) = (2h_s(\theta)+\varepsilon^2)^{-1/2}$，其精确 logit 梯度为：

$$\nabla_{z_s} \mathcal{L}_{\mathrm{RProx\text{-}Bhatt}} \;=\; \frac{2 w_s(\theta)}{N}\Big((1+\lambda)p_s - m_{q,s} - \lambda m_{a,s}\Big). \tag{6}$$

**注记 1（几何精确性：单位置质心 vs. 跨位置类几何中位数聚合）。** _严格的两点黎曼几何中位数（Fletcher et al., 2009）极小化 $d_{\mathrm{FR}}(p,q)+\lambda d_{\mathrm{FR}}(p,a)$，会退化至端点 $q$（$\lambda<1$）、$a$（$\lambda>1$）或整条测地弧（$\lambda=1$）。与之不同，`RProx-Bhatt` 在单位置内部求解唯一的内点**加权 Bhattacharyya 质心**（$\lambda=1$ 时即精确 Fisher–Rao 中点），同时在**跨共享参数 $\theta$ 的不同位置之间**执行类几何中位数（$\ell_{2,1}$ / Weiszfeld）稳健聚合。_

**注记 2（$\varepsilon$ 的尺度校准角色与耦合 vs. Hybrid 锚点权衡）。** _两项结构特性需在第 6 节显式实证检验。首先，由于 $w(h)=(2h+\varepsilon^2)^{-1/2}$，原点斜率为 $1$ 的校准 Pseudo-Huber 目标 $\delta^2(\sqrt{1+2h/\delta^2}-1)=\delta(\sqrt{2h+\delta^2}-\delta)$ 与式（5）仅差全局常数 $\delta=\varepsilon$；在 $\varepsilon=0.1$ 下，所有 $h<0.495$ 的位置相对未缩放线性 $h$ 获得 $w>1$（原点处最高 $10\times$），故与线性 `Prox-Bhatt` 对比时须控制有效学习率或加入校准 Huber 对照。其次，在内层复用后期若锚点漂移 $B(p_s, a_{m,s})$ 很大，耦合 `RProx-Bhatt` 会通过 $w_s$ **同时衰减**教师与锚点拉力（将严重漂移的整行降权），而 **Hybrid（`Decoupled`）** 变体 $\sqrt{2B(p_s,q_s)+\varepsilon^2}+\lambda B(p_s,a_{m,s})$ 保持标量锚点系数 $\lambda$ 不变，代价是改变单行最优解并失去外层起点对齐选择性刚度。正交消融表 4 将直接仲裁这一权衡。_

### 4.4 统一 $(\alpha, r)$ 推广与两遍精确词表流式算法

式（4）–（5）自然嵌入双参数 Alpha–Rényi 鲁棒近端族（$\alpha \in (0,1), r \in [1,2]$）：

$$B_\alpha(p,t) = -\frac{1}{\alpha(1-\alpha)}\log\sum_{v=1}^{V} p_v^\alpha t_v^{1-\alpha}, \qquad \rho_{\varepsilon, r}(x) = \frac{(2x+\varepsilon^2)^{r/2}-\varepsilon^r}{r}, \qquad \mathcal{L}_{\alpha, r}(\theta;\theta_m) = \frac{1}{N}\sum_{s\in\mathcal{S}_m}\rho_{\varepsilon,r}\big(B_\alpha(p_{\theta,s},q_s)+\lambda B_\alpha(p_{\theta,s},a_{m,s})\big). \tag{7}$$

其中 $r=2$ 退化为线性近端均值（`Prox-Bhatt` / `Prox-Rényi`），$\alpha\to 1$ 与 $\alpha\to 0$ 分别退化为 RKL 与 FKL，而 $\alpha=0.25$ 构成强覆模挑战者（在 $p_1=10^{-4}, q_1=0.8$ 漏模上拉回梯度为 $\alpha=0.5$ 的 7.5 倍，且共用同一两遍核）。

在 $V=151{,}936$ 下显式物化学生、教师与锚点的 `[B, L, V]` 张量开销极高（`K=512` 的单份 FP32 词表张量即占 `296.75 MiB`）。通过对数域累积五个未归一化在线 LSE 标量，可在**两遍词表分块遍历**内以 $O(KC)$ 峰值工作区显存（$C=8192$ 时每份仅 `16 MiB`）完成精确前反向：

```text
算法 1：两遍精确词表流式 RProx-Bhatt / RProx-Rényi（每个大小为 K 的 token 分块）
输入：学生隐状态 H_p、冻结教师隐状态 H_q、冻结锚点隐状态 H_a；
     按词表维切分为大小 C 的线性头权重块 W_p, W_q, W_a；超参 (lambda, eps；默认 alpha=0.5, r=1)。
第一遍（FP32 分块 + FP64 一维在线 Log-Sum-Exp 五归约）：
  初始化 C_p, C_q, C_a, T_q, T_a = -inf（各自形状 [K]）
  对每个词表块 c = 1, ..., ceil(V / C)：
    z = H_p @ W_{p,c}^T;  t = H_q @ W_{q,c}^T;  b = H_a @ W_{a,c}^T      // [K, C], FP32
    C_p = logaddexp(C_p, lse(z));   C_q = logaddexp(C_q, lse(t));   C_a = logaddexp(C_a, lse(b))
    T_q = logaddexp(T_q, lse(alpha * z + (1 - alpha) * t))
    T_a = logaddexp(T_a, lse(alpha * z + (1 - alpha) * b))
  B_q = -(T_q - alpha * C_p - (1 - alpha) * C_q) / (alpha * (1 - alpha))
  B_a = -(T_a - alpha * C_p - (1 - alpha) * C_a) / (alpha * (1 - alpha))
  h   = clamp_tiny_roundoff(B_q) + lambda * clamp_tiny_roundoff(B_a)
  w   = (2 * h + eps^2)^(r / 2 - 1)                                      // [K], 精确 rho'_eps(h)
第二遍（融合分块梯度、零额外遍历 teacher_rkl 诊断与 BF16 TensorCore VJP）：
  初始化 dH_p = 0, dW_p = 0
  对每个词表块 c = 1, ..., ceil(V / C)：
    重算 z, t, b                                                         // [K, C]
    p_c   = exp(z - C_p)
    m_q,c = exp(alpha * z + (1 - alpha) * t - T_q)
    m_a,c = exp(alpha * z + (1 - alpha) * b - T_a)
    dZ_c  = (scale_s * w / (1 - alpha)) * ((1 + lambda) * p_c - m_q,c - lambda * m_a,c)
    dH_p += dZ_c @ W_{p,c};   dW_{p,c} += dZ_c^T @ H_p
输出：精确标量损失（防抵消 rho_eps(h)）、dH_p、dW_p。
```

在 $V=151{,}936$ 下与稠密 FP64 NumPy 参考比对，算法 1 最大绝对误差为 logit 梯度 `2.26 × 10⁻¹⁷`、LM-head 权重梯度 `3.12 × 10⁻¹⁷`；单张 H800（`N=4096, D=2048, V=151,936, BF16`）实测耗时 `214.6 ms`、峰值显存 `3.87 GB`。

---

## 5. 理论分析

以下先给出显式正则性假设，再陈述全部命题与定理；逐行证明见附录 A，均已在 FP64 下完成独立数值校验（误差 `< 10⁻¹⁴`，见附录 B）。

**假设 1（内点性与正重叠）。** _对有限 softmax logits $z_s \in \mathbb{R}^V$，有 $p_{\theta,s} = \operatorname{softmax}(z_s) \in \Delta_V^\circ$，从而对任意非空参考分布 $t \in \Delta_V$ 均有 $Z_\alpha(p_{\theta,s}, t) > 0$。_

**假设 2（固定外层状态库）。** _在第 $m$ 个外层迭代内部，状态库 $\mathcal{S}_m$、冻结教师 $\{q_s\}$ 与冻结锚点 $\{a_{m,s} = p_{\theta_m, s}\}$ 在 $K$ 步内层更新期间保持不变。_

**命题 1（精确 Logit 几何与低重叠双度量二分性）。** _在假设 1 下，对任意 $\alpha \in (0,1)$ 与 $t \in \Delta_V$，有 $\nabla_z B_\alpha(p,t) = \frac{1}{1-\alpha}(p - m_t)$ 与 $\nabla_z^2 B_\alpha(p,t) = \frac{1}{1-\alpha}(S(p) - \alpha S(m_t))$。从而：_

1. _紧致一致欧氏界：$\|\nabla_z B_\alpha\|_1 \le \frac{2}{1-\alpha}$ 且 $\|\nabla_z B_\alpha\|_2 \le \frac{\sqrt{2}}{1-\alpha}$ 处处成立。_
2. _对齐点精确单位 Fisher 曲率：$\nabla_z^2 B_\alpha(p,t)\big|_{p=t} = S(t)$，与 $\alpha$ 无关。_
3. _一致 Hessian 谱界：$-\frac{\alpha}{2(1-\alpha)} I \preceq \nabla_z^2 B_\alpha \preceq \frac{1}{2(1-\alpha)} I$。（$B_\alpha$ 在原始 logit $z$ 空间**非全局凸**；在 $\alpha=1/2, p=(0.99,0.01), t=(0.01,0.99)$ 处非零特征值为 $-0.4604$。）_
4. _重叠损失 $f(C)$（$C=Z_{1/2}(p,t)$）的双度量二分性：$\nabla_z f(C) = \frac{1}{2} C f'(C)(m_t - p)$ 且 $\|\nabla_z f(C)\|_{F^+} = \frac{1}{2}|f'(C)|\sqrt{1-C^2}$。由此，平方 Hellinger $2(1-C)$ 与精确 Fisher–Rao $2\arccos C$ 在 $C\downarrow 0$ 时保持单位内蕴 Fisher 范数，但其欧氏 logit 梯度一致按 $O(C)$ 坍缩；相反，$B=-4\log C$ 解析消去 $C$，在低重叠对立模式上保持 $\|\nabla_z B\|_2 = O(1)$，内蕴 Fisher 范数按 $2\sqrt{1-C^2}/C$ 增长。_

**定理 1（概率空间精确近端唯一性、漏模正质量与球面闭式解）。** _设 $\alpha \in (0,1)$、$\lambda > 0$，$U = \operatorname{supp}(q) \cup \operatorname{supp}(a)$。则 $h(p) = B_\alpha(p,q) + \lambda B_\alpha(p,a)$ 在 $\operatorname{relint}(\Delta_U)$ 上严格凸，$h(p)$ 与 $\rho_{\varepsilon, r}(h(p))$ 共享唯一全局极小值点 $p^+ \in \Delta_V$，支撑恰为 $U$ 且满足：_

$$(p_i^+)^{1-\alpha} \;=\; \frac{1}{1+\lambda}\left(\frac{q_i^{1-\alpha}}{Z_\alpha(p^+, q)} + \lambda \frac{a_i^{1-\alpha}}{Z_\alpha(p^+, a)}\right), \qquad i \in U. \tag{8}$$

_特别地：_

1. _**对全部 $\alpha\in(0,1)$ 的严格漏模正质量**：只要 $a_i = 0 < q_i$，必有 $p_i^+ = \frac{q_i}{((1+\lambda)Z_\alpha(p^+,q))^{1/(1-\alpha)}} > 0$（区别于 RKL 镜像目标恒为 $0$）；若 $\operatorname{supp}(a)\cap\operatorname{supp}(q)=\emptyset$，则对任意 $\alpha\in(0,1)$ 均有 $p^+ = \frac{q+\lambda a}{1+\lambda}$（RKL 处处 $+\infty$）。_
2. _**$\alpha=1/2$ 处的球面测地质心闭式解**：记 $c = \sum_v\sqrt{a_v q_v}$ 与 $\tau = \lambda^{-1}$，有_

$$p_i^+ \;=\; \frac{(\sqrt{a_i} + k\sqrt{q_i})^2}{1 + k^2 + 2kc}, \qquad k \;=\; \frac{c(\tau-1) + \sqrt{c^2(\tau-1)^2 + 4\tau}}{2}. \tag{9}$$

_在 $\lambda=1$（$k=1$）处，$p^+$ 对任意距离的两个分布均为**精确 Fisher–Rao 测地线中点**；在 $\lambda \neq 1$ 处，$p^+$ 位于最短球面弧上且夹角 $\phi$ 满足 $\tan\phi = \lambda\tan(\Theta-\phi)$（$\Theta=\arccos c$）。_

**定理 2（无 NGD 的涌现对齐选择性 Fisher 拉回曲率与再降序离群界）。** _在外层起点 $\theta = \theta_m$（$p_{\theta_m, s} = a_{m,s}$）处，记教师分歧 $d_s = B_\alpha(a_{m,s}, q_s)$：_

1. _**精确输出 Fisher 拉回 Hessian 增量**：加入 $\lambda B_\alpha(p,a)$ 带来的精确 logit Hessian 增量为 $\Delta H_{\mathrm{anchor}, s} = \lambda w(d_s) S(a_{m,s})$，参数空间 Hessian 增量为 $\Delta H_{\mathrm{anchor}}(\theta_m) = \frac{1}{N}\sum_s \lambda w(d_s) J_s^\top S(a_{m,s}) J_s$（网络二阶导项 $\nabla_\theta^2 z_s$ 精确为零），标量刚度 $\kappa(d) = \lambda(2d+\varepsilon^2)^{-(2-r)/2}$。对任意已对齐状态（$d_A \le \delta_0$）与困难状态（$d_H \ge M$）：_

$$\frac{\kappa(d_A)}{\kappa(d_H)} \;\ge\; \left(\frac{2M + \varepsilon^2}{2\delta_0 + \varepsilon^2}\right)^{(2-r)/2}. \tag{10}$$

2. _**全局再降序 logit 梯度界**：对任意状态 $s$ 与 $r \in [1, 2)$：_

$$\|\nabla_{z_s} \rho_{\varepsilon, r}(h_s)\|_1 \;\le\; \frac{2(1+\lambda)}{1-\alpha}(2 h_s + \varepsilon^2)^{-(2-r)/2}, \qquad \|\nabla_{z_s} \rho_{\varepsilon, r}(h_s)\|_2 \;\le\; \frac{\sqrt{2}(1+\lambda)}{1-\alpha}(2 h_s + \varepsilon^2)^{-(2-r)/2}. \tag{11}$$

_在 $r=1$ 处，logit 梯度随 $h_s \to \infty$ 以 $O(h_s^{-1/2})$ 衰减，且即使 $\varepsilon \to 0$ 亦全局自界（$\|\nabla_z\sqrt{2h}\|_2 \le \sqrt{\frac{1+\lambda}{2(1-\alpha)}}$）。适用边界：参数梯度幅值仍受 Jacobian $\|J_s^\top\|$ 调制；当其他词保持大概率时，漏模词内层梯度按 $O(p_v^\alpha)$ 衰减（慢于 RKL 的 $O(p_v)$，弱于 FKL 的 $O(1)$）。_

**定理 3（固定状态共享参数外层单调下降与优化地形）。** _在假设 1–2 下，定义固定状态鲁棒教师风险 $F_\rho(\theta) = \frac{1}{N}\sum_{s \in \mathcal{S}_m} \rho_{\varepsilon, r}(B_\alpha(p_{\theta,s}, q_s))$。对**任意**可微非线性共享参数网络 $\theta$：_

1. _**优控外层单调下降**：只要内层优化满足 $\mathcal{L}_{\alpha, r}(\theta_{m+1}; \theta_m) \le \mathcal{L}_{\alpha, r}(\theta_m; \theta_m)$，必有 $F_\rho(\theta_{m+1}) \le F_\rho(\theta_m)$，等号成立当且仅当所有 $s \in \mathcal{S}_m$ 上 $p_{\theta_{m+1},s} = p_{\theta_m,s}$。_
2. _**单纯形拟凸 vs. Logit 非拟凸**：每行目标 $\rho_{\varepsilon, r}(h(p))$ 在 $\Delta_V$ 上拟凸，独立优化的 logit 行不存在伪内点局部极小（但 $\rho_{\varepsilon, r}(h(p(z)))$ 在原始 logit $z$ 空间**非拟凸**，反例见附录 A.4）。_
3. _**刷新策略访问分布边界**：外层刷新 rollout 后满足 $\mathbb{E}_{d_{m+1}}[f_{m+1}] = \mathbb{E}_{d_m}[f_{m+1}] + \langle d_{m+1} - d_m, f_{m+1} \rangle$，有界情形下产生标准访问偏移余项 $\operatorname{span}(f_{m+1})\,\mathrm{TV}(d_{m+1}, d_m)$。_

**定理 4（词表基数一致性与均匀 Logit 空间近端失效）。** _`RProx-Bhatt` / `RProx-Rényi` 对零质量词表扩充 $(p,0), (q,0), (a,0)$ 与任意公共比例事件细分 $p'_{ij}=p_i r_{j|i}, q'_{ij}=q_i r_{j|i}, a'_{ij}=a_i r_{j|i}$ 严格不变。与之相对，对任意均匀中心化 logit 空间近端目标 $\frac{1}{r}(\|C(z - z_{\rm old}) + \eta\delta\|_2^2 + \varepsilon^2)^{r/2}$，将词表划分为活跃集 $A$ 与死词集 $B$，残差能量比精确满足 $E_B / E_A = \frac{|B|}{|A|} \frac{\sigma_B^2}{\rho_A^2}$：在 $|A|=36, |B|=151{,}900$ 下，死词 RMS 漂移仅需达到活跃残差的 $1.54\%$ 即可主导梯度。_

---

## 6. 大规模多模型对数值实验

> **实验标准**：本节全部主结果与因果消融均为 **8×H800 GPU 上的正式全规模端到端大模型训练**，围绕精简、无冗余的 **P0 → P1 → P2** 矩阵展开，每个基线对应一条独立的竞争假说。Token 级分布审计与具体题目案例剖析（第 6.5 节）直接在正式训练保存的检查点上执行，在单个 token 粒度上检验本文动机。

### 6.1 研究问题（Research Questions）

- **RQ1（主性能、模式覆盖与多模型对泛化）**：在覆盖数学主对（`1.7B ← 4B`）、跨领域代码对（`1.5B ← DeepCoder`）与跨规模放大（`4B ← 32B`）的三组干净配对上，`RProx-Bhatt` 是否在 `Avg@k` 与 `Pass@k` 上一致优于标准 KL、近端镜像下降（`Prox-RKL`）、纯方向蒸馏（`BinaryOPD / Full-TV`）与近端目标截断（`TOP-D` / 行裁剪）？
- **RQ2（Rollout 复用算力前沿）**：在 $K \in \{1, 4, 16\}$ 上按**等 8×H800 GPU-hours** 与**等新鲜 rollout 预算**控制预算，`RProx-Bhatt` 是否外扩质量—算力帕累托前沿？
- **RQ3（精准因果消融）**：在全规模 `K=16` 训练中，对称 Bhattacharyya 几何与**联合**平方根锚点是否二者缺一不可（对照 `RProx-Bhatt` vs. 线性 `Prox-Bhatt`、`Hybrid / Decoupled`、`RProx-FKL`）？
- **RQ4（域外迁移与能力保持）**：数学或代码蒸馏后，`RProx-Bhatt` 是否避免附带退化，更好保持或迁移 `GPQA-Diamond`、`LCBv5`、`IFEval` 与 `MATH-500` 能力？
- **RQ5（定量队列与具体题目 Token 级动机核验）**：在 `Full-RKL`、`Full-FKL`、`Prox-RKL`、`Full-TV (BinaryOPD)`、`TOP-D` 与 `RProx-Bhatt` 的正式检查点上，留出集分群指标与具体题目的逐 token 概率轨迹是否实证支持已对齐漂移、漏模滞留、BinaryOPD 震荡翻转与 TOP-D 尾部扩散？

### 6.2 多模型对组合与评测规范

| 编号   | 优先级 / 角色          | 学生 ← 教师                                     | 词表 / 架构族         | 训练语料（去污染）                                    | 主评测与域外评测基准                                                                           |
| ------ | ---------------------- | ----------------------------------------------- | --------------------- | ----------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| **P1** | 数学主对照与消融锚点   | `Qwen3-1.7B ← Qwen3-4B-Instruct-2507`           | 151,936 / Qwen3       | 清洗去重 DAPO-Math（`16,919` 唯一题，与测试集零重叠） | **数学**：`MATH-500`、`AMC23`、`AIME24`、`AIME25`；**域外**：`LCBv5`、`GPQA-Diamond`、`IFEval` |
| **P2** | 跨规模确认（32B 教师） | `Qwen3-4B ← Qwen3-32B`                          | 151,936 / Qwen3       | 同清洗 DAPO-Math（`16,919` 题）                       | 同数学与域外基准                                                                               |
| **P3** | 跨领域代码与 R1 谱系   | `R1-Distill-Qwen-1.5B ← DeepCoder-1.5B-Preview` | 152,064 / DeepSeek-R1 | 已备 DeepCoder 语料（`6,400` 题）                     | **代码**：`LCBv5`（279）；**保持**：`MATH-500`、`IFEval`                                       |

**评测与预算协议。** 数学基准同时报告 `Avg@k` 与 `Pass@k`（`MATH-500` 取 $k=4$；`AMC23`、`AIME24`、`AIME25` 取 $k=16$；温度 `1.0`、top-p `0.95`、回复上限 `24,576`）。`LCBv5`（279）、`GPQA-Diamond`（198）与 `IFEval`（541）使用固定验证器。全部方法共享相同 prompt 顺序、rollout 引擎、回复上限、AdamW 配置、全局 token 归一化、梯度裁剪、外层边界留出双 KL（`RKL` 与 `FKL`）及完整无填充 rollout 归档。执行分三阶段推进：**P0**（P1 上 5-outer `K=16` `u80` 七领域评测 + token 级动机审计）、**P1**（P1 上核心方法 20-outer `u320` 主表 + $K\in\{1,4,16\}$ 算力前沿）与 **P2**（P3 代码与 P2 32B 规模的 Top-4 泛化确认）。

### 6.3 核心基线与主实验对照（RQ1）

每个基线精确对应一条竞争假说，砍除冗余旧散度：

1. **`Full-RKL`** 与 **`Full-FKL`**：无锚点标准全词表 OPD 基线（寻模 vs. 覆模）。
2. **`MirrorOPD / Prox-RKL`**：标准线性近端镜像下降（$\mathrm{RKL}(p\|q) + \lambda\mathrm{RKL}(p\|a_m)$）。
3. **`Full-TV`（`BinaryOPD`）**：纯方向等权基线（检验是否丢弃幅值与锚点即可）。
4. **`TOP-D-full`** _（算术近端目标 $m=(1-\eta)a_m+\eta q$，辅以可选 `Prox-RKL + 行裁剪`）_：纯“削顶”截断对手（检验仅限制教师步幅/梯度上限是否已足够）。
5. **`RProx-FKL`**：最强证伪对照（将 FKL 放入同一耦合平方根，检验对称 Bhattacharyya 内层是否必需）。

**表 2：配对 P1 精简核心基线对照表（`Qwen3-1.7B ← Qwen3-4B-Instruct-2507`，8×H800，`K=16`；5-Outer 预验证 `u80` 与 20-Outer 主表 `u320`）。**

| 方法                       | 检验的竞争假说            | MATH-500（`Avg@4 / Pass@4`） | AMC23（`Avg@16`） | AIME24（`Avg@16`） | AIME25（`Avg@16`） | LCBv5 / GPQA / IFEval |         留出 RKL（初始/教师） |         留出 FKL（初始/教师） |
| -------------------------- | ------------------------- | ---------------------------: | ----------------: | -----------------: | -----------------: | --------------------: | ----------------------------: | ----------------------------: |
| 初始 `Qwen3-1.7B`（`u0`）  | 起始学生 _（已核验）_     |             73.00 / `[待测]` |             44.06 |              15.62 |           `[待测]` |              `[待测]` |               0.3880 / 0.4053 |               0.3832 / 0.2644 |
| 教师 `Qwen3-4B-Inst-2507`  | 教师上限 _（已核验）_     |             93.85 / `[待测]` |             93.28 |              59.58 |           `[待测]` |              `[待测]` |                         0 / 0 |                         0 / 0 |
| Full-RKL（`K=16`）         | 无锚点寻模                |           `[待 8×H800 实跑]` |          `[待跑]` |           `[待跑]` |           `[待跑]` |              `[待跑]` |                      `[待跑]` |                      `[待跑]` |
| Full-FKL（`K=16`）         | 无锚点覆模                |           `[待 8×H800 实跑]` |          `[待跑]` |           `[待跑]` |           `[待跑]` |              `[待跑]` |                      `[待跑]` |                      `[待跑]` |
| MirrorOPD / Prox-RKL       | 线性 KL 镜像下降          |           `[待 8×H800 实跑]` |          `[待跑]` |           `[待跑]` |           `[待跑]` |              `[待跑]` |                      `[待跑]` |                      `[待跑]` |
| Full-TV（`BinaryOPD`）     | 纯方向等权投票            |           `[待 8×H800 实跑]` |          `[待跑]` |           `[待跑]` |           `[待跑]` |              `[待跑]` |     0.3053 / 0.3693 _（u80）_ |     0.2849 / 0.2512 _（u80）_ |
| TOP-D-full（`κ=1, η=0.5`） | 算术目标削顶              |           `[待 8×H800 实跑]` |          `[待跑]` |           `[待跑]` |           `[待跑]` |              `[待跑]` |                      `[待跑]` |                      `[待跑]` |
| RProx-FKL                  | 去 Bhatt 耦合根号         |           `[待 8×H800 实跑]` |          `[待跑]` |           `[待跑]` |           `[待跑]` |              `[待跑]` |                      `[待跑]` |                      `[待跑]` |
| **`RProx-Bhatt`（本文）**  | **对称 Bhatt + 联合根号** |       **`[待 8×H800 实跑]`** |      **`[待跑]`** |       **`[待跑]`** |       **`[待跑]`** |          **`[待跑]`** | **0.2979 / 0.3673 _（u80）_** | **0.2500 / 0.2251 _（u80）_** |

**表 3：Top-4 跨领域与跨规模泛化确认（配对 P3 与 P2，8×H800，20 Outer，`K=16`）。**

| 方法（Top-4 核心集）                      | P3 代码：`R1-1.5B ← DeepCoder-1.5B`（`LCBv5` / `MATH-500` / `IFEval`） | P2 规模：`Qwen3-4B ← 32B`（数学宏平均 / `Pass@k` / 域外） |
| ----------------------------------------- | ---------------------------------------------------------------------: | --------------------------------------------------------: |
| 学生（`u0`） / 教师                       |                                                               `[待测]` |                                                  `[待测]` |
| Full-RKL（`K=16`）                        |                                                     `[待 8×H800 实跑]` |                                        `[待 8×H800 实跑]` |
| MirrorOPD / Prox-RKL                      |                                                     `[待 8×H800 实跑]` |                                        `[待 8×H800 实跑]` |
| 最强削顶/符号对手（`Full-TV` 或 `TOP-D`） |                                                     `[待 8×H800 实跑]` |                                        `[待 8×H800 实跑]` |
| **`RProx-Bhatt`（本文）**                 |                                                 **`[待 8×H800 实跑]`** |                                    **`[待 8×H800 实跑]`** |

### 6.4 精准因果消融（RQ3）

表 4 在 P1 同配置 `K=16` 训练下仅隔离**三个决定性因果问题**：（1）去掉平方根（`Prox-Bhatt`, $r=2$）是否退化；（2）锚点放根号内（`RProx-Bhatt`）还是根号外（`Hybrid / Decoupled`, $\sqrt{2B_q+\varepsilon^2}+\lambda B_a$）更好（注记 2）；（3）在相同耦合平方根内换用 FKL（`RProx-FKL`）是否仍造成已对齐位置退化？仅当 P0 诊断显示漏模恢复不足或原点缩放混淆时，再按需触发条件补测（$\alpha=0.25$、精确单中点 $\rho_\varepsilon(B(p, p_s^*))$ 或校准 Huber）。

**表 4：配对 P1 精准因果分解表（8×H800，`K=16`）。**

| 变体                                      | 内层散度              | 外层聚合                                              | 隔离的核心因果问题      | 数学宏平均 / 域外 / 双 KL |
| ----------------------------------------- | --------------------- | ----------------------------------------------------- | ----------------------- | ------------------------: |
| `Prox-Bhatt`（$r=2$）                     | Bhattacharyya $B$     | 线性均值 $B_q + \lambda B_a$                          | 平方根是否必需？        |        `[待 8×H800 实跑]` |
| `Hybrid-RProx-Bhatt`（`rprox_decoupled`） | Bhattacharyya $B$     | $\sqrt{2B_q+\varepsilon^2} + \lambda B_a$             | 锚点放根号内还是外？    |        `[待 8×H800 实跑]` |
| `RProx-FKL`                               | 前向 KL               | 联合 $\sqrt{2F_q + 2\lambda F_a + \varepsilon^2}$     | 对称 $B$ 内层是否必需？ |        `[待 8×H800 实跑]` |
| **`RProx-Bhatt`（本文）**                 | **Bhattacharyya $B$** | **联合 $\sqrt{2B_q + 2\lambda B_a + \varepsilon^2}$** | **完整联合机制**        |    **`[待 8×H800 实跑]`** |

### 6.5 复用前沿、域外保持与具体题目 Token 级动机审计（RQ2、RQ4、RQ5）

1. **Rollout 复用算力前沿（RQ2）**：在 P1 的 $K \in \{1, 4, 16\}$ 上按累计 8×H800 GPU-hours 与新鲜 rollout 预算对比 Top-4 方法。
2. **域外保持与迁移（RQ4）**：在数学配对检查点评测 `LCBv5`、`GPQA-Diamond` 与 `IFEval`，在代码配对 P3 评测 `MATH-500` 与 `IFEval`。
3. **定量分群与具体题目 Token 级案例剖析（RQ5）**：直接在 `Full-RKL`、`Full-FKL`、`Prox-RKL`、`Full-TV (BinaryOPD)`、`TOP-D` 与 `RProx-Bhatt` 的 `u80`（及 `u16–u80` 轨迹）检查点上量化：（1）已对齐队列（`初始 TV < 0.01`）附带漂移；（2）漏模队列（$p_0(v^*)<0.01, q(v^*)>0.3$）残留率；（3）跨 outer 符号翻转与过冲率（`u16→u80`，量化 BinaryOPD 震荡）；（4）具体数学题目的逐 token 候选概率演化案例，直观展示推理分叉、漏模与排版边界词在不同目标下的真实变化。

---

## 7. 总结与局限

本文面向标准一阶优化器（AdamW）下的高复用全词表在线蒸馏，从第一性原理推导出**鲁棒近端 Bhattacharyya 蒸馏（`RProx-Bhatt`）**。通过将对称对数重叠散度 $B=-4\log C$——在无需参数空间自然梯度的前提下同时保持输出单纯形 Fisher–Rao 几何与低重叠 $O(1)$ 欧氏 logit 梯度——与联合 Charbonnier 平方根近端和相结合，`RProx-Bhatt` 同时获得了唯一球面测地近端目标、自动涌现的对齐选择性 Fisher 拉回曲率、无条件固定状态外层下降与精确两遍词表流式执行。

**局限性。** 首先，定理 3 针对固定状态近端代理目标；外层刷新 rollout 引入的状态访问偏移余项仍受全变差漂移控制。其次，耦合 `RProx-Bhatt` 在极大漂移处同步衰减教师与锚点梯度，并在原点处相对未缩放线性 $h$ 产生 $1/\varepsilon$ 乘子；我们的正交消融显式对照了 Hybrid 线性锚点、精确单目标中点与尺度校准 Huber 方案。第三，`RProx-Bhatt` 约束的是 logit 梯度而非乘以网络 Jacobian 后的参数梯度，且 $\alpha=0.5$ 在其他词保持大概率时的漏模梯度按 $O(p_v^{1/2})$ 衰减。第四，第 6 节全部多模型对 8×H800 训练表格处于 5-outer 预验证与 20-/60-outer 多种子确认阶段，最终实证结论将严格以真实 H800 实测为准。

---

## 影响声明（Impact Statement）

本文围绕大语言模型全词表在线蒸馏的优化稳定性与算力效率展开基础算法与理论研究。提高高复用蒸馏质量有助于降低后训练阶段的自回归推理能耗与 GPU 资源消耗，提升紧凑推理模型的可及性。由于蒸馏会将教师模型的能力迁移至学生模型，教师模型或训练数据中固有的偏见与安全缺陷也可能随之迁移，实际部署前仍需执行标准的安全对齐与评测流程。

---

## 参考文献

- Agarwal, R., Vieillard, N., Zhou, Y., Stanczyk, P., Garea, S. R., Geist, M., & Bachem, O. (2024). On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. _ICLR_.
- Bhattacharyya, A. (1943). On a measure of divergence between two statistical populations defined by their probability distributions. _Bulletin of the Calcutta Mathematical Society_, 35, 99–109.
- Charbonnier, P., Blanc-Féraud, L., Aubert, G., & Barlaud, M. (1994). Two deterministic half-quadratic regularization algorithms for computed imaging. _ICIP_.
- Cichocki, A., & Amari, S. (2010). Families of Alpha- Beta- and Gamma-Divergences: Flexible and Robust Measures of Similarities. _Entropy_, 12(6), 1532–1568.
- Fletcher, P. T., Venkatasubramanian, S., & Joshi, S. (2009). The geometric median on Riemannian manifolds with application to robust atlas estimation. _NeuroImage_, 45(1), S143–S152.
- Gu, Y., Dong, L., Wei, F., & Huang, M. (2024). MiniLLM: Knowledge Distillation of Large Language Models. _ICLR_.
- Huber, P. J. (1964). Robust Estimation of a Location Parameter. _Annals of Mathematical Statistics_, 35(1), 73–101.
- Jukić, J., & Titov, I. (2026). Geometric Self-Distillation for Reasoning Generalization (GeoSD). _arXiv:2607.06855_.
- Ko, J., Kim, S., Chen, T., & Yun, S.-Y. (2024). DistiLLM: Towards Streamlined Distillation for Large Language Models. _ICML_.
- Ko, J., et al. (2025). DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs. _arXiv_.
- Lascu, R.-A., Šiška, D., & Szpruch, Ł. (2025). PPO in the Fisher-Rao Geometry. _arXiv:2506.03757_.
- Lin, et al. (2026). BinaryOPD: Directional Rewards for On-Policy Distillation. _arXiv:2609.33791_.
- Nielsen, F., & Boltz, S. (2011). The Burbea-Rao and Bhattacharyya Centroids. _IEEE Transactions on Information Theory_, 57(8), 5455–5466.
- Rao, C. R. (1945). Information and the accuracy attainable in the estimation of statistical parameters. _Bulletin of the Calcutta Mathematical Society_, 37, 81–91.
- Rockafellar, R. T. (1976). Monotone Operators and the Proximal Point Algorithm. _SIAM Journal on Control and Optimization_, 14(5), 877–898.
- Schulman, J., Levine, S., Abbeel, P., Jordan, M., & Moritz, P. (2015). Trust Region Policy Optimization. _ICML_.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. _arXiv:1707.06347_.
- Song, Y., & Dhariwal, P. (2024). Improved Techniques for Training Consistency Models. _ICLR_.
- Sun, et al. (2026). SR-OPSD: Self-Referenced On-Policy Self-Distillation. _arXiv:2608.09745_.
- Teboulle, M. (1992). Entropic Proximal Mappings with Applications to Nonlinear Programming. _Mathematics of Operations Research_, 17(3), 670–690.
- Tomar, M., Shani, L., Efroni, Y., & Ghavamzadeh, M. (2020). Mirror Descent Policy Optimization. _ICLR 2022_ (_arXiv:2005.09814_).
- Wang, G., Yang, Z., Wang, Z., Wang, S., Xu, Q., & Huang, Q. (2025). ABKD: Pursuing a Proper Allocation of the Probability Mass in Knowledge Distillation via $\alpha$-$\beta$-Divergence. _ICML (Oral)_.
- Weiszfeld, E. (1937). Sur le point pour lequel la somme des distances de $n$ points donnés est minimum. _Tohoku Mathematical Journal_, 43, 355–386.
- Wen, Y., Li, Z., Du, W., & Mou, L. (2023). $f$-Divergence Minimization for Sequence-Level Knowledge Distillation. _ACL_.
- Wu, et al. (2025). Adaptive Kullback-Leibler Divergence for Knowledge Distillation (AKL). _ICLR_.
- Xie, et al. (2026). TOP-D: Proximal Arithmetic Target On-Policy Distillation. _arXiv_.
- Xu, et al. (2026). Policy Mirror Descent with Mean-Reward Log-Partition Approximation (PMD-mean). _arXiv:2602.05933_.

---

## 附录 A：完整逐行证明

### A.1 命题 1 的证明（精确 Logit 几何与低重叠双度量二分性）

记 $C_{\mathrm{lse}}(z) = \operatorname{LSE}(z) = \log\sum_v e^{z_v}$ 与 $T_t(z) = \operatorname{LSE}(\alpha z + (1-\alpha)\log t)$（$t_v = 0$ 处记作 $-\infty$）。由 $p_v = e^{z_v - C_{\mathrm{lse}}(z)}$ 得 $\log Z_\alpha(p,t) = T_t(z) - \alpha C_{\mathrm{lse}}(z)$，从而

$$B_\alpha(p(z), t) = \frac{\alpha C_{\mathrm{lse}}(z) - T_t(z)}{\alpha(1-\alpha)}.$$

利用 $\nabla_z C_{\mathrm{lse}}(z) = p$ 与 $\nabla_z T_t(z) = \alpha m_t$（$m_{t,v} = p_v^\alpha t_v^{1-\alpha}/Z_\alpha(p,t)$），得 $\nabla_z B_\alpha(p,t) = \frac{1}{1-\alpha}(p - m_t)$；再由 $\nabla_z p = S(p)$ 与 $\nabla_z m_t = \alpha S(m_t)$ 求二阶导得 $\nabla_z^2 B_\alpha(p,t) = \frac{1}{1-\alpha}(S(p) - \alpha S(m_t))$。由 $\Delta_V$ 上 $\|u-v\|_1 \le 2$、$\|u-v\|_2^2 \le 2$、$p=t$ 时 $m_t=t$ 及 $0\preceq S(u)\preceq \frac{1}{2}I$ 证得第 1–3 条；在 $\alpha=1/2, p=(0.99,0.01), t=(0.01,0.99)$ 处 $m_t=(1/2,1/2)$，非零特征值为 $-0.4604$。

对第 4 条，令 $C = Z_{1/2}(p,t) = \sum_v\sqrt{p_v t_v}$。由 $\nabla_z \log C = \frac{1}{2}(m_t - p)$ 得 $\nabla_z C = \frac{1}{2} C(m_t - p)$ 及 $\nabla_z f(C) = \frac{1}{2} C f'(C)(m_t - p)$。对内点 $p \in \Delta_V^\circ$ 上任意零和余向量 $g = \gamma(m_t - p)$，伪逆 $S(p)^+$ 满足 $g^\top S(p)^+ g = \sum_v g_v^2 / p_v$，从而

$$\|\nabla_z f(C)\|_{F^+}^2 = \frac{1}{4} C^2 f'(C)^2 \sum_{v=1}^{V} \frac{(m_{t,v} - p_v)^2}{p_v} = \frac{1}{4} C^2 f'(C)^2 \left(\sum_{v=1}^{V} \frac{p_v t_v / C^2}{p_v} - 1\right) = \frac{1}{4} f'(C)^2 (1 - C^2),$$

即 $\|\nabla_z f(C)\|_{F^+} = \frac{1}{2}|f'(C)|\sqrt{1-C^2}$。依次代入 $f(C)=2(1-C)$、$2\arccos C$ 与 $-4\log C$ 即证毕。$\square$

### A.2 定理 1 的证明（概率空间精确近端目标）

记 $U = \operatorname{supp}(q) \cup \operatorname{supp}(a)$。因 $\frac{1}{2}(q+a)$ 具有有限 $h$，由 $\Delta_V$ 紧致性与下半连续性知必存在有限极小值点 $p^+$。

1. **最优支撑恰为 $U$。** 若 $p(U) = b < 1$，重归一化至 $\bar{p}_i = p_i / b$（$i \in U$）使两项亲和度均乘以 $b^{-\alpha}$，目标严格减少 $\frac{1+\lambda}{1-\alpha}\log b < 0$，故 $p^+(U)=1$。反之若某 $i \in U$ 有 $p_i = 0$，令 $p(t)=(1-t)p+t e_i$（$t>0$），新增支撑带来 $\Omega(t^\alpha)$ 阶增量而缩放代价仅 $O(t)$，由 $t^\alpha/t \to \infty$ 知对全部 $i \in U$ 必有 $p_i^+ > 0$。
2. **$\operatorname{relint}(\Delta_U)$ 上的严格凸性与唯一性。** 记 $b_i = t_i^{1-\alpha}$、$Z = \sum_i b_i p_i^\alpha$，对 $B_\alpha(p,t)$ 求二阶导得

$$\nabla_p^2 B_\alpha(p,t) = \operatorname{diag}\!\left(\frac{b_i p_i^{\alpha-2}}{Z}\right) + \frac{\alpha}{(1-\alpha)Z^2} u u^\top \succeq 0, \qquad u_i = b_i p_i^{\alpha-1}.$$

教师项与锚点项之和在每个 $i \in U$ 上对角元严格为正，故 $h$ 严格凸且存在唯一极小值点 $p^+$；$\rho_{\varepsilon, r}$ 严格递增，保持同一唯一极小值点。3. **KKT 方程与漏模正质量。** 在 $\Delta_U$ 上最大化 $\log Z_q + \lambda\log Z_a$ 得 $\frac{\alpha q_i^{1-\alpha} p_i^{\alpha-1}}{Z_q} + \lambda\frac{\alpha a_i^{1-\alpha} p_i^{\alpha-1}}{Z_a} = \mu$；同乘 $p_i$ 对 $i\in U$ 求和得 $\mu=\alpha(1+\lambda)$，即式（8）。当 $a_i=0<q_i$ 时解得 $p_i^+ = q_i / ((1+\lambda)Z_q)^{1/(1-\alpha)} > 0$。当 $\operatorname{supp}(a)\cap\operatorname{supp}(q)=\emptyset$ 时，在 $\operatorname{supp}(q)$ 求和联立 $Z_q = (p^+(\operatorname{supp}(q)))^\alpha$ 得 $p^+ = \frac{q+\lambda a}{1+\lambda}$。4. **$\alpha = 1/2$ 球面闭式解。** 设 $x_i=\sqrt{p_i}, u_i=\sqrt{q_i}, v_i=\sqrt{a_i}, c=u^\top v$，球面驻点条件 $\frac{u}{u^\top x}+\lambda\frac{v}{v^\top x}=(1+\lambda)x$ 导出 $x \propto v + k u$（$k = \frac{v^\top x}{\lambda u^\top x} > 0$），代入得 $k^2 + c(1-\tau)k - \tau = 0$（$\tau=\lambda^{-1}$），取唯一正根即式（9）（当 $d=c(\tau-1)<0$ 时用 $k=2\tau/(D-d), D=\operatorname{hypot}(d,2\sqrt{\tau})$ 防抵消）。写 $u^\top x = \cos\phi, v^\top x = \cos(\Theta-\phi)$ 得 $\tan\phi = \lambda\tan(\Theta-\phi)$，故 $\lambda=1$ 时 $\phi=\Theta/2$ 为精确测地线中点。$\square$

### A.3 定理 2 的证明（无 NGD 的 Fisher 拉回曲率与离群界）

在 $p=a$ 处，$B_\alpha(p,a)=0$、$\nabla_z B_\alpha(p,a)=0$、$\nabla_z^2 B_\alpha(p,a)=S(a)$。对 $\rho_{\varepsilon, r}(h(p(z)))$ 求二阶导分离出 $\Delta H_{\mathrm{anchor}, s} = \lambda w(d_s) S(a_{m,s})$。经 $z_s(\theta)$ 拉回参数空间时，$\nabla_\theta^2 B_\alpha(p_{\theta,s}, a_{m,s})|_{p=a} = J_s^\top S(a_{m,s}) J_s + \sum_v (\nabla_z B_\alpha)_v \nabla_\theta^2 z_{s,v} = J_s^\top S(a_{m,s}) J_s$，即得精确无 NGD 的参数空间 Fisher 拉回增量。比值给出式（10）；结合命题 1 与 $w(h)=(2h+\varepsilon^2)^{-(2-r)/2}$ 得式（11）。当 $\varepsilon=0, r=1$ 时，由 $\nabla_z^2 h \preceq \frac{1+\lambda}{2(1-\alpha)} I$ 与 $h\ge 0$ 及下降引理得 $\|\nabla_z h\|_2^2 \le \frac{1+\lambda}{1-\alpha} h$，故 $\|\nabla_z\sqrt{2h}\|_2 \le \sqrt{\frac{1+\lambda}{2(1-\alpha)}}$。$\square$

### A.4 定理 3 的证明（固定状态外层单调下降与优化地形）

由 $B_\alpha(p,a)\ge 0$（当且仅当 $p=a$ 取等）与 $\rho_{\varepsilon, r}$ 严格递增，对任意 $\theta$ 有 $F_\rho(\theta) \le \mathcal{L}_{\alpha, r}(\theta;\theta_m)$ 且在 $\theta=\theta_m$ 取等，故 $\mathcal{L}_{\alpha, r}(\theta_{m+1};\theta_m) \le \mathcal{L}_{\alpha, r}(\theta_m;\theta_m)$ 蕴含

$$F_\rho(\theta_m) - F_\rho(\theta_{m+1}) = \big(\mathcal{L}(\theta_m;\theta_m) - \mathcal{L}(\theta_{m+1};\theta_m)\big) + \frac{1}{N}\sum_{s} \big[\rho_{\varepsilon, r}(b_s + \lambda d_s) - \rho_{\varepsilon, r}(b_s)\big] \ge 0,$$

等号当且仅当全部 $s$ 上 $d_s = 0$。在 $\Delta_V$ 中下水平集 $\{p:\rho_{\varepsilon, r}(h(p))\le c\} = \{p:h(p)\le \rho_{\varepsilon, r}^{-1}(c)\}$ 为凸集，证得单纯形拟凸性。原始 logit 非拟凸反例取 $\alpha=1/2, a=q=(1/2,1/2,0), z_A=(0,-20,-5), z_B=(-20,0,-5)$，有 $B(z_A,q)=B(z_B,q)=1.3995$ 而中点为 $8.6405$（将 $0$ 换为 $10^{-8}$ 仍成立）。展开 $\mathbb{E}_{d_{m+1}}[f_{m+1}]-\mathbb{E}_{d_m}[f_{m+1}]=\langle d_{m+1}-d_m, f_{m+1}\rangle$ 并套用 Hölder 不等式即得刷新策略余项。$\square$

### A.5 定理 4 的证明（词表基数一致性）

零质量扩充仅向 $Z_\alpha$ 加入 $0^\alpha 0^{1-\alpha}=0$；公共比例细分下 $\sum_j (p_i r_{j|i})^\alpha (q_i r_{j|i})^{1-\alpha} = p_i^\alpha q_i^{1-\alpha}$，故 $Z_\alpha$、$h$ 与 $\rho_{\varepsilon, r}(h)$ 严格不变。对划分为 $A\cup B$ 的中心化 logit 残差，$E_B/E_A = (|B|\sigma_B^2)/(|A|\rho_A^2)$ 为直接代数恒等式。$\square$

---

## 附录 B：已核验的 FP64 数值审计与候选设计对照记录

全部理论恒等式、低重叠双度量对照与真实 Qwen 151,936 词表诊断均已完成 FP64 独立核验：

1. **定理与流式内核校验**：400 组随机几何校验（梯度最大误差 `4.00e-15`，Hessian 最大误差 `2.78e-15`）；303 组球面闭式近端求解（最大概率误差 `3.4e-16`，驻点残差 `1.4e-15`）；100 组 FP64 稠密 PyTorch 自动微分校验覆盖线性、耦合、双根号、Hybrid、校准 Pseudo-Huber、Cauchy 与重叠损失（最大误差 `1.4e-15`）；$V=151{,}936$ 两遍流式与稠密 NumPy 比对（logit 梯度 `2.26e-17`，头梯度 `3.12e-17`）；9/9 项 H800 BF16 精确相等（`p==a`）边界测试全部通过。
2. **低重叠双度量审计（镜像二分类 $p=(x,1-x), t=(1-x,x)$；欧氏 logit 范数 / 内蕴 Fisher 范数）**：
    - 在 $C = 10^{-6}$ 处：平方 Hellinger $2(1-C)$ 为 `7.07e-7 / 1.000`；精确 Fisher–Rao $2\arccos C$ 为 `7.07e-7 / 1.000`；线性 Bhattacharyya $-4\log C$ 为 **`1.414 / 2.00e6`**；耦合 `RProx-Bhatt`（$\varepsilon=0.1$）为 **`0.135 / 1.90e5`**。
3. **四工况耦合 vs. Hybrid 梯度审计（$\lambda=1, \varepsilon=0.1$；欧氏 $\ell_2$ logit 范数）**：
    - 外层起点（$p=a$）：Coupled、Two-Root 与 Hybrid 第一步梯度完全一致（已对齐 `0.139`、中等偏差 `0.718`、不相交漏模 `0.455`）。
    - 后期锚点大漂移（`p=.99, q=.98, a=.01`，$(B_q, B_a)=(0.0035, 6.458)$）：耦合 `RProx-Bhatt` 为 `0.389`，Hybrid（`rprox_decoupled`）为 `1.476`（锚点拉回力强 3.8 倍）。
4. **漏模内层散度拉回审计（$p_1=10^{-4}, q_1=0.8$，$\partial D/\partial z_1$）**：
    - `FKL`：`-0.7999`；`Rényi (α=0.25)`：**`-0.2939`**；`Bhattacharyya (α=0.5)`：`-0.0390`；`Rényi (α=0.75)`：`-0.00525`；`RKL`：`-0.00106`；`Skew-KL`：`-0.00088`；`JSD`：`-0.00044`。
5. **真实 151,936 词表 Qwen 诊断**：在 `initial`、`rkl-u960` 与 `fkl-u960`（各 960 位置、17 种严格可积散度，最差有限差分误差 `1.77e-9`）上，`Sqrt-Rényi (α=0.5)` 在全部三状态 TV 降幅均列第一（`55.2% / 62.2% / 72.5%`），最大/中位梯度范数比降低 `65×–91×`，前 10% 范数占比降低 `−23.1 pp`（`72.3% → 49.2%`）。
