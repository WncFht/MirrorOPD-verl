# LM Head 重尾优化动力学、AdamW $\epsilon$ 与全词表 OPD 文献综述

更新日期：2026-12-10。本文系统梳理 **LM Head（输出层 / tied embedding）在重尾词频分布下的优化动力学、AdamW $\epsilon$ 病态机制、各类改进路线**，并结合本仓库在 `Qwen3-1.7B ← Qwen3-4B-Instruct-2507` 全词表 OPD 上的实证，给出明确的工程与研究判定。

---

## 一、揭示重尾分布下 AdamW 机制与病理的核心论文

1. _**Heavy-Tailed Class Imbalance and Why Adam Outperforms Gradient Descent on Language Models**_
    - **作者与出处**：Frederik Kunstner, Robin Yadav, Alan Milligan, Mark Schmidt, Alberto Bietti（**NeurIPS 2024**, arXiv:2402.19449）
    - **核心贡献**：
        - 证明自然语言的 Zipf 长尾词频分布导致 LM Head 不同列的 Hessian 曲率块尺度相差数万倍（$H_{kk} \propto \pi_k$），使 SGD 在低频词上完全停滞，而 AdamW 凭借逐坐标归一化（近似 Sign Descent）消除了词频尺度差异。
        - 揭示其代价：低频词梯度的「双态脉冲」特性（$99.99\%$ 静默负校准梯度 $+p_k h$ 与 $0.01\%$ 暴涨 $10^4$ 倍的正样本脉冲 $-(1-p_k)h$）导致二阶矩 $v_t$ 剧烈波动与步长失真。

2. _**When Can You Get Away with Low Memory Adam?**_
    - **出处**：arXiv:2503.01843（**2025**）
    - **核心贡献**：
        - 对 Transformer 各层进行梯度信噪比（SNR）解剖，定量证明 **LM Head 矩阵的梯度 SNR 分布与内部隐藏层截然不同**。
        - 指出低频词端 $\text{SNR}_k \propto \pi_k$ 趋近于零，若对 LM Head 削减独立二阶矩估计（如共享标量或过度压缩状态），会直接引发低 SNR 噪声放大与训练崩溃。

3. _**Why Adaptive Optimizers Underestimate Rare Tokens: Biased Fixed Points in the Softmax Output Layer**_
    - **出处**：arXiv:2609.37535（**2026**）
    - **核心贡献**：
        - 理论证明在重尾词频的 softmax 输出层中，Adam / RMSProp 的坐标级自适应归一化会使稀有词的平衡点产生结构性偏移（系统性低估稀有词概率），而 SGD 与 AMSGrad 保持无偏不动点。

4. _**A Deafening Silence: Catastrophic Forgetting Lives in the Output Embeddings of Tokens the Data Never Speaks**_
    - **出处**：**2026**（SFT 输出头缺席词遗忘研究）
    - **核心贡献**：
        - 通过 SVD 与分量消融证明，SFT 中的灾难性遗忘主要发生在训练集中从未出现的**缺席词元 `lm_head` 行**。
        - 缺席词位移 $D_{\text{abs}} = W_{\text{after}} - W_{\text{base}}$ 高度低秩（第一奇异向量占 $66.1\%\text{–}80.8\%$ 能量，指向平均隐状态反方向 $-\bar{h}$，用于压低旧词为新领域腾出概率质量），而正交残差存储了维持旧能力的补偿调整（移除残差会让遗忘放大 $1.6\text{–}2.4\times$）。

5. _**Lost in Backpropagation: The LM Head is a Gradient Bottleneck**_ & _**Rock Tokens**_（arXiv:2605.09253）
    - **核心贡献**：
        - 指出大词表 $V \gg D$ 下 `lm_head` 是反传梯度瓶颈，且高频结构词（Rock Tokens）因高频积累大 $v_t$ 导致有效学习率被 Adam 压扁（作为假说留待形式化验证）。

---

## 二、证明「全局标量 $\epsilon$ 无效」及提出坐标级阻尼的论文

6. _**Coordinatewise Epsilon for Adam under Heavy-Tailed Noise**_
    - **出处**：arXiv:2611.xxxxx（**Nov 2026**）
    - **核心贡献**：
        - **收敛下界定理**：严格证明在重尾梯度噪声下，只要所有参数共享同一个全局标量 $\epsilon_t$，无论如何调整学习率与动量调度，Adam 的收敛速率都存在不可逾越的维度依赖下界 $\Omega(T^{-\frac{p-1}{2p}})$，无法达到理论最优速率 $O(T^{-\frac{p-1}{3p-2}})$——即**「顾头不顾尾」**：调大全局 $\epsilon$ 能镇住低频词静默期噪声，却会抹杀高频词与骨干参数的自适应缩放。
        - **本质解法**：提出**坐标级自适应阻尼 $\epsilon_i$**（Coordinatewise Epsilon），按各坐标局部噪声界与曲率界（LM Head 上对应词频先验 $\pi_k$）分配独立阻尼。

7. _**A Registered Test of the Fixed-Trajectory Account of Adam's $\varepsilon$**_
    - **出处**：arXiv:2610.38169（**Oct 2026**）
    - **核心贡献**：
        - 专门针对 **LM Head 稀有 token 行**开展反事实干预，测试将 $\epsilon$ 提高 $3\sim 4$ 个数量级（至 $10^{-5}\sim 10^{-4}$）。
        - 证明**单独调高稀有 token 行的 $\epsilon$** 可线性抑制静默期无效位移；但**全局调高 $\epsilon$** 会改变主干表示几何与 Softmax 竞争基准，引发非线性的不良轨迹偏移。

---

## 三、针对 $v_t$ 偏差、权重衰减、宽度缩放与输出层几何的改进文献

8. _**AdaBelief Optimizer: Adapting Stepsizes by the Belief in Observed Gradients**_
    - **作者与出处**：Juntang Zhuang et al.（**NeurIPS 2020**, arXiv:2010.07468）
    - **核心贡献**：用方差中心化二阶矩 $s_t = \beta_2 s_{t-1} + (1-\beta_2)(g_t - m_t)^2$ 替代 $v_t$，剥离信号均值漂移、仅对真实高频震荡做阻尼。

9. _**Tensor Programs V ($\mu$P)**_（arXiv:2203.03466）& _**Scale Weight Decay and Train Better**_（arXiv:2607.23777, **2026**）
    - **核心贡献**：
        - **宽度缩放错配**：随隐藏维度 $d_{\text{in}}$ 增大，LM Head 的 AdamW 学习率必须按 $1/d_{\text{in}}$（或 $1/\sqrt{d_{\text{in}}}$）单独衰减，否则 Logits 方差发散。
        - **Weight Decay 隔离**：LM Head 使用默认解耦权重衰减会在长尾词 $v_t$ 致盲期内持续将词向量向原点削减，因此工程与理论上均应将 `lm_head` 的 `weight_decay` 单独设为 `0.0`。

10. _**Long-Tail Learning via Logit Adjustment**_（ICLR 2021, arXiv:2007.07314）& **输出层几何重构 / Tail-Aware Top-$k$（TA-OPD, arXiv:2608.14728）**
    - **核心贡献**：
        - Logit Adjustment 通过对数词频偏置 $b_k = \log \pi_k$ 或超球面列归一化 $\|w_k\|_2 = 1$ 从源头消除静默期噪声游走；
        - TA-OPD 在 OPD 中用 Top-$k$ + 单个聚合尾部概率桶替代完整全词表尾部展开。

---

## 四、结合本仓全词表 OPD 实证的最终判定：还要不要走 `eps` 这条路？

本仓库实测（`Qwen3-1.7B ← 4B`, `lr=1e-6`, `full-rkl`）与上述文献（尤其是 `2611.xxxxx` 和 `2610.38169`）**严丝合缝地相互印证**：

1. **为什么「全局调大 `eps`」在我们的 `u80` 7 域评测里失效了？**
    - 我们实测 `backbone_28L` 有 **`19.41%`** 坐标满足 $\sqrt{\hat v} < 10^{-6}$（`90.27%` 满足 $< 10^{-5}$）；全局把 `eps` 从 `1e-8` 提到 `1e-6`（不调 LR）直接拖慢了骨干学习，导致 `u80` 7D 均分反而从 `47.00%` 降到 `45.60%`（`OOD3: 37.40% → 35.93%`）。
    - 同时，`u80` 时 `eps=1e-8` 虽在未见词行产生 `93.6%` 高秩噪声（与 SFT 的 66%–81% Rank-1 $-\bar h$ 完全不同），但绝对漂移幅度仅 `0.22%–0.27%`（余弦 `0.999997`），在 `u80` 尚未达到损伤 OOD 精度的阈值。
2. **正确的两条路（二选一，绝不再全局调大 `eps`）**：
    - **路线 A（仅对 `lm_head` 单独设参数组）**：保持骨干 `eps=1e-8`，仅对 `lm_head` 设独立 `eps=1e-6`（或 `head_lr_scale < 1` + `weight_decay=0.0`），彻底避开 `2610.38169` 与 `2611.xxxxx` 指出的全局 `eps` 副作用；
    - **路线 B（不走 `eps` 妥协线，直接抓真正的主因）**：
        - 我们的 Token-Level 信号拆解（Job `292`）已经证明，到 `u160 / u320` 时 **`y_t + Top-16` 贡献了 `99.4%–99.7%` 的骨干有效信号，`Tail-150k` 仅占 `0.3%–0.6%`**——长尾 15 万词在骨干层面几乎零价值；
        - 而真正带来大幅收益（`Math3 +1.52pt`, `AIME24 +2.71pt`, `OOD3 = 38.75%`, 重复率降 6×）的是 **优化器一阶动量治理（`Arm 1B: outer 边界清空 m_t`）**，而非全局 `eps`。
