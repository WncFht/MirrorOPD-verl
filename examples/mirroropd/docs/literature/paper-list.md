# 论文清单

按主题分类，各类优先读的放在前面。汇总仓库文献与以往 Codex 会话中讨论的相关论文；同一篇只收录一次，博客标在标题中。

当前关注 TIM／SC／IS，可以先读 **REINFORCE Zero → Origin and Evolution → Score Centering → Regularized Score Centering → Baselines and Score Centering → OPD Mismatch Tolerance**。深入比较见[阅读路线](learning-signal/2026-11-22-重要论文精读路线.md)。

各方法的核心 loss、统一符号和反向传播方式见 [TIM 与离策略校正算法参考](learning-signal/TIM与离策略校正算法参考.md)，包括 TIS、IcePop、KPop、SC/RSC、CTPO、MinPRO、VESPO 等。

## TIM 与 Score Centering

<a id="p30"></a>

### 1. [REINFORCE Zero: Kernel Alignment Unlocks Stable Asynchronous RL with Importance Sampling](https://github.com/hijkzzz/REINFORCE-Zero/blob/a22153de4b8c4b47faf5bf88a598d6d54801bfc7/REINFORCE-Zero.pdf)

先以 TII 消除同权重 kernel mismatch，再用未截断 token IS 优化固定 rollout-history surrogate；没有 prefix IS。

<a id="p10"></a>

### 2. [On the Origin and Evolution of Training-Inference Mismatch in LLM Reinforcement Learning](https://arxiv.org/abs/2610.40945v1) · arXiv:2610.40945

分开 engine 数值差异与更新产生的 policy lag，分析 SC、IS 和反馈累积；DLC 组合 discrepancy centering、lag correction 和 ESS 触发同步。

<a id="p08"></a>

### 3. [Score Centering Stabilizes Off-policy Reinforcement Learning (SC)](https://arxiv.org/abs/2609.20807v1) · arXiv:2609.20807

将期望更新拆成 drift 与 reward–score covariance；SC 减去 behavior 下的平均 score。

<a id="p07"></a>

### 4. [Regularized Score Centering (RSC)](https://arxiv.org/abs/2611.21791v1) · arXiv:2611.21791

SC 在大 lag 下仍可能失败；采用辅助动作采样估计 center，并加入 learner 对 behavior 的 reverse-KL，可组合 TIS。

<a id="p09"></a>

### 5. [Baselines and Score Centering in Policy Gradient Estimation](https://arxiv.org/abs/2610.22263v1) · arXiv:2610.22263

baseline、SC 与 regularized IS 的偏差／方差关系；先核对 token 与 sequence 各自的 estimand。

<a id="p11"></a>

### 6. [VeXact — Diagnosing Training-Inference Mismatch in LLM Reinforcement Learning via a Zero-Mismatch Reference](https://arxiv.org/abs/2605.14220v2) · arXiv:2605.14220

用零失配参照隔离 TIM 的影响，检查 recomputation、bypass 和算法补偿。

<a id="p12"></a>

### 7. [CIS — Rethinking Training–Inference Mismatch in LLM Reinforcement Learning: Where It Arises and How to Correct It](https://arxiv.org/abs/2609.32444v1) · arXiv:2609.32444

从 log-odds 位移解释 ratio 对置信度的依赖，提出置信度相关截断；与 CISPO 是不同方法。

<a id="p13"></a>

### 8. [How Much Training-Inference Mismatch Can On-Policy Distillation Tolerate?](https://arxiv.org/abs/2611.11450v1) · arXiv:2611.11450

sampled reverse-KL OPD 的 mismatch budget、teacher 信号和修正实验。主要研究一个师生对、单次配置短跑；不能直接外推到我们的 full-vocab OPD。

<a id="p02"></a>

### 9. [TML 博客 — Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

Batch-invariant execution：batch 形状、归约顺序怎样改变同权重概率。

<a id="p05"></a>

### 10. [Defeating the Training-Inference Mismatch via FP16](https://arxiv.org/abs/2510.26788v1) · arXiv:2510.26788

FP16 缓解跨引擎概率失配；与随机舍入工作对照，区分执行差异和参数写回舍入。

## 重要性采样、weight lag 与异步 RL

### 11. [Prosperity before Collapse: How Far Can Off-Policy RL Reach with Stale Data on LLMs?](https://arxiv.org/abs/2510.01161v2) · arXiv:2510.01161

研究陈旧数据训练先获益、后崩溃的边界，结合策略漂移与梯度诊断提出 M2PO；数据年龄本身不足以衡量可复用程度。

<a id="p21"></a>

### 12. [Anatomy of Off-Policy Policy Gradient: Importance Sampling, KL Regularization, and Baselines](https://arxiv.org/abs/2610.25725v1) · arXiv:2610.25725

区分恢复 on-policy 梯度与保留正确 stationary target；KL、IS、baseline 分别保证什么。

<a id="p31"></a>

### 13. [Enabling Token-wise Importance Sampling in Off-Policy RLVR with Proximal KL Regularization](https://arxiv.org/abs/2610.18738v1) · arXiv:2610.18738

在覆盖与表达能力条件下，full future-KL credit 让有偏 token 更新拥有正确 proximal stationary target；实践采用有界反馈。

<a id="p27"></a>

### 14. [Rethinking Importance Sampling in LLM Policy Optimization: A Cumulative Token Perspective (CTPO)](https://arxiv.org/abs/2605.07331v1) · arXiv:2605.07331

累计至当前动作的 ratio＋位置自适应 clipping；无偏分析依赖给定 token advantage，不自动修正旧 continuation。

<a id="p22"></a>

### 15. [AIS: Adaptive Importance Sampling for Quantized RL](https://arxiv.org/abs/2605.13907v1) · arXiv:2605.13907

自适应混合未修正与 IS 梯度，研究量化失配下的修正强度。

<a id="p24"></a>

### 16. [Target-ESS Tempered Policy Optimization (TETPO): Smooth Variance Control via Bridge Importance Sampling](https://arxiv.org/abs/2610.14440v1) · arXiv:2610.14440

每个 prompt 组内按目标 ESS 选择 sequence 权重指数；改变测度以减小集中程度，保留原始 ESS 诊断。

<a id="p25"></a>

### 17. [Let the Batch Decide, On- or Off-Policy: Effective Sample Size for RL Post-Training](https://arxiv.org/abs/2605.12380v2) · arXiv:2605.12380

用 batch token ESS 调整 score 权重和 off-policy 正则。

<a id="p23"></a>

### 18. [Stable Asynchrony: Variance-Controlled Off-Policy RL for LLMs (VCPO)](https://arxiv.org/abs/2602.17616v2) · arXiv:2602.17616

用 ESS 调学习率，并设计 off-policy baseline，控制更新可靠性。

<a id="p28"></a>

### 19. [VESPO: Variational Sequence-Level Soft Policy Optimization for Stable Off-Policy LLM Training](https://arxiv.org/abs/2602.10693v3) · arXiv:2602.10693

从变分问题推导 sequence 权重软重塑；重塑后不再是原始目标的 exact IS。

<a id="p29"></a>

### 20. [Stabilizing Off-policy LLM Optimization with Prefix Importance Ratio (MinPRO)](https://arxiv.org/abs/2601.22718v2) · arXiv:2601.22718

早版题为 A Step Back；使用 prefix 中的 minimum token ratio 稳定代理，区别于精确累计乘积。

<a id="p26"></a>

### 21. [Deconstructing Off-Policy Ratios: Entropy-Normalized Trust Regions for Asynchronous Reinforcement Learning (ENTR)](https://arxiv.org/abs/2607.22186v5) · arXiv:2607.22186

ratio 的自然尺度与 token entropy 有关，特别检查低熵下的 TIM 噪声。

<a id="p50"></a>

### 22. [Is the Importance Ratio Necessary for Stable Reinforcement Learning in LLMs?(LGPO)](https://arxiv.org/abs/2611.15404v1) · arXiv:2611.15404

分离 correction 与 trust region；受限实验中去 correction 仍可稳定，不代表强 off-policy 下普遍可省。

<a id="p48"></a>

### 23. [MiniMax-M1 / CISPO](https://arxiv.org/abs/2506.13585) · arXiv:2506.13585

裁剪后的 detached token ratio 乘 logprob 梯度，区别于 PPO 饱和区的梯度屏蔽。

<a id="p49"></a>

### 24. [DAPO](https://arxiv.org/abs/2503.14476v2) · arXiv:2503.14476

Clip-Higher、动态采样、token-level loss 与过长回答处理；不是 prefix occupancy correction。

<a id="p57"></a>

### 25. [Group Sequence Policy Optimization (GSPO)](https://arxiv.org/abs/2507.18071v2) · arXiv:2507.18071

Sequence likelihood 的几何平均与 sequence clipping；长度归一化 ratio 不是完整轨迹密度比。

<a id="p53"></a>

### 26. [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](https://arxiv.org/abs/2505.24298v5) · arXiv:2505.24298

Staleness control、异步调度与 decoupled PPO；结合实际 reuse window 阅读。

<a id="p58"></a>

### 27. [SPIRE: Unifying Partial Rollouts, Replay, and Asynchrony in LLM Reinforcement Learning via Segment-wise Prefix Importance Sampling](https://aclanthology.org/2026.emnlp-main.1613/)

分段记录 behavior 有用；正文的分段估计器与附录完整乘积证明不一致，专题保留反例，不采纳其无偏命题。

<a id="p32"></a>

### 28. [Adaptive Layerwise Perturbation: Unifying Off-Policy Corrections for LLM RL (ALP)](https://arxiv.org/abs/2603.19470v3) · arXiv:2603.19470

在多层 hidden states 引入可学习扰动，用扰动策略作为 ratio 分子，缓和尖锐分布和极端梯度。

### 29. [LLMs Can Learn to Reason Via Off-Policy RL](https://arxiv.org/abs/2602.19362v2) · arXiv:2602.19362

OAPL 不再以“把旧数据恢复成 on-policy”为唯一目标，而是直接构造可容忍较大 policy lag 的 off-policy 优化方法。适合对照 IS 校正与目标函数设计两条路线。

### 30. [Learning to Reason under Off-Policy Guidance](https://arxiv.org/abs/2504.14945v5) · arXiv:2504.14945

LUFFY 混合学生探索和外部推理轨迹，用 regularized IS 平衡模仿与探索，研究如何从 off-policy 示范中学到原策略不擅长的推理。

## OPD 的学习信号与数据复用

### 31. [Trust Region Policy Distillation (TOP-D)](https://arxiv.org/abs/2607.04751v2) · arXiv:2607.04751

将教师与参考策略混合成近端目标，配合 sampled-token 更新稳定蒸馏；混合目标、future return 和组内标准化需要分别理解。

<a id="p38"></a>

### 32. [AsyncOPD: How Stale Can On-Policy Distillation Be?](https://arxiv.org/abs/2606.24143v1) · arXiv:2606.24143

分开旧状态、当前动作分布、教师缓存支持集；比较 FKL／RKL 对 staleness 的敏感度。

<a id="p35"></a>

### 33. [Rollout-Efficient Off-Policy Distillation via Variance-Guided Reuse (REVO)](https://arxiv.org/abs/2609.37500v1) · arXiv:2609.37500

当前动作重采样、prefix 几何权重及方差优先级；prefix kernel 是稳定代理。

### 34. [Lightning OPD: Efficient Post-Training for Large Reasoning Models with Offline On-Policy Distillation](https://arxiv.org/abs/2604.13010v3) · arXiv:2604.13010

预先缓存教师在固定 rollout 上的 logprob，省去在线教师服务；强调 SFT 数据教师与蒸馏教师的一致性，分析离线复用何时有效。

### 35. [Lightning OPD 2.0: Mitigating Style Bias in Cross-Teacher On-Policy Distillation for Large Reasoning Models](https://arxiv.org/abs/2607.28449v1) · arXiv:2607.28449

针对跨教师蒸馏，把教师与参考策略分歧中反复出现的风格成分估计并减去，减少措辞、格式和推理节奏差异带来的监督偏置。

### 36. [On the Position Bias of On-Policy Distillation](https://arxiv.org/abs/2606.22600v3) · arXiv:2606.22600

IW-OPD 研究越靠后的 token 为何越难学，按累计师生分歧调整 token 权重。这里的师生兼容性加权，与 learner／behavior 的 IS 校正是不同问题。

<a id="p40"></a>

### 37. [When Do We Need On-Policy Distillation? Distilling on Offline Student Rollouts Is Often Better](https://arxiv.org/abs/2610.11291v1) · arXiv:2610.11291

Semi-OPD 固定初始学生 rollout；17 个配对中 14 个优于 OPD，结合 teacher coverage 解读。

### 38. [Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe](https://arxiv.org/abs/2604.13016v2) · arXiv:2604.13016

系统分析 OPD 的成功与失败，强调师生共享支持区域、初始化和模板；结合 SFT 预热等配方解释为什么强教师不一定带来强学生。

### 39. [Revisiting On-Policy Distillation: Empirical Failure Modes and Simple Fixes](https://arxiv.org/abs/2603.25562v2) · arXiv:2603.25562

梳理 sampled-token OPD 在长前缀、局部支持集和特殊 token 上的故障，提出 teacher-top-k 局部匹配等修复。

### 40. [The Many Faces of On-Policy Distillation: Pitfalls, Mechanisms, and Fixes](https://arxiv.org/abs/2605.11182v2) · arXiv:2605.11182

从多种 OPD 设置分析学生前缀、教师监督与初始化之间的关系，讨论通过 SFT 桥接缓解不兼容。

### 41. [Not All Disagreement Is Learnable: Token Teachability in On-Policy Distillation](https://arxiv.org/abs/2605.26844v1) · arXiv:2605.26844

区分学生有效支持集内外的教师分歧，研究哪些 token 真正可教；大 KL 与高可学习性并不等价。

### 42. [Unmasking On-Policy Distillation: Where It Helps, Where It Hurts, and Why](https://arxiv.org/abs/2605.10889v2) · arXiv:2605.10889

估计能提高任务成功率的理想逐 token 梯度，用梯度对齐诊断教师信号何时有益；原始 KL 大小不足以预测监督价值。

<a id="p39"></a>

### 43. [Dr. OPD: Learning What to Follow](https://arxiv.org/abs/2609.38025v1) · arXiv:2609.38025

用双层优化和 JVP 学 token 权重，目标是任务收益，不是恢复访问密度比。

<a id="p41"></a>

### 44. [Why On-Policy Distillation Sometimes Fails](https://arxiv.org/abs/2610.11247v1) · arXiv:2610.11247

学习信号消失、支持集与 prefix coverage。

### 45. [Rethinking On-Policy Distillation of Large Language Models II: One Training Example](https://arxiv.org/abs/2609.04172v1) · arXiv:2609.04172

One-shot OPD 展示极少 query 也能覆盖大量训练状态；通过 state coverage 与吸收速度区分“缺数据”和“已有监督学不进去”。

<a id="p43"></a>

### 46. [On-Policy or Off-Policy Learning? A Systematic Study of Distillation Dynamics](https://arxiv.org/abs/2609.35259v1) · arXiv:2609.35259

独立控制 rollout 来源、KL 方向、学习率与遗忘；不要把所有变化归因于 on/off-policy。

<a id="p44"></a>

### 47. [Reverse-KL Policy Distillation: Statistical Guarantees and Limits](https://arxiv.org/abs/2610.30844v2) · arXiv:2610.30844

区分 full-action 和 sampled feedback；历史轨迹拟合的失败与 visitation correction。

<a id="p42"></a>

### 48. [Scaling Properties of Same-Family On-Policy Distillation](https://arxiv.org/abs/2609.32722v1) · arXiv:2609.32722

同家族尺寸、拟合残差和能力迁移；训练 RKL 与 held-out 能力分别看。

<a id="p45"></a>

### 49. [KL for a KL (vOPD)](https://arxiv.org/abs/2605.07865v1) · arXiv:2605.07865

用负 per-token RKL 作 detached control-variate baseline，可用 top-k 近似 baseline。

<a id="p46"></a>

### 50. [Tail-Aware Top-k OPD](https://arxiv.org/abs/2608.14728v1) · arXiv:2608.14728

将 top-k 外概率聚为 tail token；粗粒度 KL 不等于完整 RKL。

<a id="p47"></a>

### 51. [ResOPD: Tail Residualization for Sparse OPD](https://arxiv.org/abs/2610.04882v1) · arXiv:2610.04882

精确 head／聚合 tail 梯度，只采样 tail 内残差；是动作估计器优化，不是状态修正。

### 52. [Entropy-Aware On-Policy Distillation of Language Models](https://arxiv.org/abs/2603.07079v3) · arXiv:2603.07079

EOPD 在教师高熵位置补入 forward-KL，平衡 reverse-KL 的 mode-seeking 与生成多样性。

### 53. [Cornerstones or Stumbling Blocks? Deciphering the Rock Tokens in On-Policy Distillation](https://arxiv.org/abs/2605.09253v4) · arXiv:2605.09253

研究长期保持高损失的 rock tokens，区分它们对优化的负担和对推理结构的作用。

### 54. [On the Geometry of On-Policy Distillation](https://arxiv.org/abs/2606.07082v3) · arXiv:2606.07082

观察 OPD 更新很快锁定在低维参数子空间，并通过子空间约束实验与 SFT、RLVR 对照，研究蒸馏的优化几何。

<a id="p36"></a>

### 55. [On-policy Distillation of Language Models: Learning from Self-Generated Mistakes (GKD)](https://arxiv.org/abs/2306.13649) · arXiv:2306.13649

用学生生成分布指导蒸馏，理解 rollout 来源为何影响学习目标。

<a id="p37"></a>

### 56. [MiniLLM: Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2306.08543) · arXiv:2306.08543

Reverse-KL 蒸馏、生成质量与 mode-seeking；与 full-vocab 和 sampled estimator 分开讨论。

## 低精度训练与低精度 RL

<a id="p01"></a>

### 57. [TML 博客 — End-to-End 4-Bit Training](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/)

Inkling 2 Small 的 expert NVFP4 forward、MXFP8 backward、随机舍入及通信量化；速度对照是全 MXFP8。

<a id="p04"></a>

### 58. [Fair Cast — bf16 Rounding Silently Discards Most RL Policy Updates: A Hidden Training-Inference Mismatch and an Unbiased One-Line Fix](https://arxiv.org/abs/2610.41073v1) · arXiv:2610.41073

区分 FP32 master、BF16 trainer 与 served policy；两端同受舍入影响时，常规 TIM 检查可能看不到更新丢失。

<a id="p03"></a>

### 59. [Closing the BF16–FP16 Convergence Speed Gap in RL Post-Training with Stochastic Rounding](https://arxiv.org/abs/2611.13545v1) · arXiv:2611.13545

小学习率下的 weight sticking；随机舍入如何让 FP32 master 更新更及时地反映到 BF16 执行权重。

<a id="p14"></a>

### 60. [Jet-RL: Enabling On-Policy FP8 Reinforcement Learning with Unified Training and Rollout Precision Flow](https://arxiv.org/abs/2601.14243v2) · arXiv:2601.14243

统一训练和 rollout 的 FP8 精度流，对照共同执行路径。

<a id="p16"></a>

### 61. [Towards Full Pipeline FP8 Reinforcement Learning for LLMs](https://arxiv.org/abs/2609.22870v1) · arXiv:2609.22870

量化噪声改变 ratio 和 clipping，可能错误屏蔽负优势梯度；Calibrated Clipping 对齐高精度 clipping 分布。

<a id="p15"></a>

### 62. [FP8-RL: A Practical and Stable Low-Precision Stack for LLM Reinforcement Learning](https://arxiv.org/abs/2601.18150v2) · arXiv:2601.18150

FP8 rollout、KV-cache scale 校准和 TIS／MIS，侧重 verl 工程。

<a id="p18"></a>

### 63. [TRACE: Rollout-Guided Quantization-Aware Training for FP4 Reinforcement Learning of MoE Language Models](https://arxiv.org/abs/2610.07767v2) · arXiv:2610.07767

使用 rollout 量化结果指导 learner rounding；关注额外元数据的存储和通信。

<a id="p19"></a>

### 64. [TRIAGE: Direction-Aware Mismatch Stabilization of Native NVFP4 Reinforcement Learning](https://arxiv.org/abs/2610.07043v2) · arXiv:2610.07043

联合失配方向与 advantage 符号，做片段诊断、选择性 gating 和 bounded repair。

<a id="p20"></a>

### 65. [FourSight: Stable FP4 RL Post-Training via Sequence Filtering and Sparse Channel Compensation](https://arxiv.org/abs/2611.04887v1) · arXiv:2611.04887

通过序列过滤和稀疏通道补偿处理低精度不稳定。

<a id="p33"></a>

### 66. [QUADS: Stabilizing NVFP4 Reinforcement Learning for MoE via QUantization-error Alignment across Dual Sides](https://arxiv.org/abs/2607.15810v1) · arXiv:2607.15810

区分权重与激活量化误差，研究双侧补偿。

<a id="p34"></a>

### 67. [Aligning Training and Rollout Policies for End-to-End FP4 RL on Mixture-of-Experts LLMs (MoEResQ)](https://arxiv.org/abs/2611.04376v2) · arXiv:2611.04376

recovery 的训练／rollout 对称性与离散 expert routing。

<a id="p17"></a>

### 68. [End-to-End MXFP8 Reinforcement Learning on Blackwell: What Matching Buys, When It Pays Off, and How It Fails](https://arxiv.org/abs/2610.34915v1) · arXiv:2610.34915

共同量化网格、同步后的真实权重与性能临界点；单 seed、最多 60 步，不用于判断最终质量。

<a id="p06"></a>

### 69. [Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation](https://arxiv.org/abs/2601.22813v2) · arXiv:2601.22813

TML 引用的低精度梯度估计工作；关注前向量化值的反向重量化和随机舍入。

## 多教师、能力方向与奖励外推

### 70. [Rethinking Relative Policy Differences Transfer of On-Policy Distillation](https://arxiv.org/abs/2610.13205v1) · arXiv:2610.13205

比较 RL／SFT 阶段差、模型尺寸差等相对策略信号，研究能力增量可以在什么师生关系下迁移；SFT 增量已有直接证据，纯尺寸差的收益更依赖设置。

### 71. [MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training](https://arxiv.org/abs/2606.30406v1) · arXiv:2606.30406

MOPD 在学生自己的 rollout 上吸收多个领域 RL 教师，用密集监督整合能力；是我们多教师蒸馏的重要参照。

### 72. [Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation](https://arxiv.org/abs/2602.12125v2) · arXiv:2602.12125

G-OPD 将 OPD 写成带参考策略的 KL 正则 RL，通过奖励外推和 pre-RL reference 分离能力增量与原有策略差异。

### 73. [Weak-to-Strong On-Policy Distillation](https://arxiv.org/abs/2607.26246v2) · arXiv:2607.26246

W2S-OPD 用较弱模型的正负对照提取能力方向，再与强学生的 base 组合成代理教师，研究弱到强迁移。

### 74. [Proxy OPD: On-Policy Distillation with Transferable Relative Proxy Update for Large Language Models](https://arxiv.org/abs/2607.11505v3) · arXiv:2607.11505

Proxy OPD 传递 proxy 经过 RL 后的相对策略变化，并以目标学生的 base 作参考，减少模型原始差异对迁移的干扰。

### 75. [The Teacher Is a Direction, Not a Destination: Extrapolating RL-Induced Representation Residuals in On-Policy Distillation](https://arxiv.org/abs/2609.36484v2) · arXiv:2609.36484

RIDE 将教师相对 pre-RL 模型的变化提取为隐藏表示方向，并沿该方向外推目标，减少输出层和 sampled log-ratio 对信号的扭曲。

### 76. [Latent-MOPD: Latent Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2610.02381v1) · arXiv:2610.02381

将多教师蒸馏扩展到潜在表示层，研究输出分布之外的教师信息如何用于能力整合。

## 泛化、SFT／RL 衔接与持续学习

### 77. [Every Coin Has Two Sides: On the Dual Nature of Generalization in On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2608.16647v3) · arXiv:2608.16647

分析 OPD 泛化的两面性，结合师生关系和训练条件解释何时迁移能力、何时出现退化。

### 78. [On-Policy Distillation Teaches New Skills but Not New Knowledge](https://arxiv.org/abs/2610.09639v1) · arXiv:2610.09639

区分技能迁移与新知识内化，分析 OPD 的能力收益来自哪里，以及哪些任务不能仅靠分布匹配获得。

### 79. [RL Starts before RL: On Policy Distillation for Better Reinforcement Learning](https://arxiv.org/abs/2609.28145v2) · arXiv:2609.28145

把 OPD 作为 RL 的准备阶段：即使初始准确率收益有限，也可能改善后续 RL；并比较 KL 方向和 rollout 来源。

### 80. [Good SFT Optimizes for SFT, Better SFT Prepares for Reinforcement Learning](https://arxiv.org/abs/2602.01058v2) · arXiv:2602.01058

PEAR 区分让 SFT 当下成绩最好与让后续 RL 最容易学，研究冷启动阶段应该为探索保留什么。

### 81. [SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training](https://arxiv.org/abs/2501.17161v2) · arXiv:2501.17161

比较 SFT 与 RL 的分布内外泛化，提出“SFT 偏记忆、RL 偏泛化”的观察；适合作为后续反例和条件分析的起点。

### 82. [Debunk the Myth of SFT Generalization](https://arxiv.org/abs/2510.00237v1) · arXiv:2510.00237

重新检验 SFT 泛化的常见说法，分析实验条件如何改变结论，避免把 SFT 的能力边界归结成一句口号。

### 83. [Rethinking Generalization in Reasoning SFT: A Conditional Analysis on Optimization, Data, and Model Capability](https://arxiv.org/abs/2604.06628v2) · arXiv:2604.06628

按优化、数据与初始模型能力拆解推理 SFT 泛化条件，讨论推理提升与其他能力退化可以同时出现。

### 84. [RL Fine-Tuning Heals OOD Forgetting in SFT](https://arxiv.org/abs/2509.12235v3) · arXiv:2509.12235

逐 checkpoint 分析 SFT 的 OOD 遗忘和 RL 的恢复，指出部分“RL 泛化收益”其实是找回 SFT 早期已有能力。

### 85. [Proximal Supervised Fine-Tuning](https://arxiv.org/abs/2508.17784v2) · arXiv:2508.17784

Proximal SFT 在监督训练中约束策略漂移，以保持分布外能力并为后续 RL 留出空间。

### 86. [SFT Conflicts, RL Coexists: A Theoretical and Empirical Analysis of Multi-Task Learning for LLMs](https://arxiv.org/abs/2608.03573v2) · arXiv:2608.03573

从理论与实验比较 SFT、RL 的多任务干扰，研究不同训练信号为什么产生不同的能力共存行为。

### 87. [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837v5) · arXiv:2504.13837

用多样采样与能力边界评测追问 RLVR 是扩展推理能力，还是把 base 已有的正确解变得更容易采到。

### 88. [ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models](https://arxiv.org/abs/2505.24864v1) · arXiv:2505.24864

ProRL 通过更长训练和探索控制研究能力边界扩展，与“RL 主要重分配已有能力”的结论形成对照。

### 89. [Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories](https://arxiv.org/abs/2606.03979v2) · arXiv:2606.03979

用 sleep／dreaming 过程把短期上下文记忆巩固进参数，结合回放、蒸馏与自生成数据研究持续学习。

### 90. [Self-Adapting Language Models](https://arxiv.org/abs/2506.10943v2) · arXiv:2506.10943

SEAL 让模型生成自己的微调数据和更新指令，以更新后的任务表现作 RL 奖励，研究学习过程本身的自适应。

## 经验回放与动态采样

### 91. [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952v4) · arXiv:1511.05952

PER 按 TD error 优先回放，再用 IS 权重补偿非均匀采样；是理解“优先级”和“分布校正”区别的基础。

### 92. [Revisiting Prioritized Experience Replay: A Value Perspective](https://arxiv.org/abs/2102.03261v1) · arXiv:2102.03261

从一次回放能带来的价值提升解释优先级，分析 TD error 作为价值代理的条件与边界。

### 93. [DisCor: Corrective Feedback in Reinforcement Learning via Distribution Correction](https://arxiv.org/abs/2003.07305v1) · arXiv:2003.07305

DisCor 按价值估计误差的传播调整训练分布，强调更大的误差不一定意味着更值得优先训练。

### 94. [Boosting Soft Actor-Critic: Emphasizing Recent Experience without Forgetting the Past](https://arxiv.org/abs/1906.04009v1) · arXiv:1906.04009

ERE 通过逐渐缩小到近期样本窗口来安排更新，在复用旧经验和跟随当前策略之间折中。

### 95. [A Deeper Look at Experience Replay](https://arxiv.org/abs/1712.01275v3) · arXiv:1712.01275

分析 replay buffer 大小和样本新鲜度，提出将最新 transition 混入回放，说明容量增大并不自动提高效率。

### 96. [Efficient Online Reinforcement Learning with Offline Data](https://arxiv.org/abs/2302.02948v4) · arXiv:2302.02948

RLPD 将离线数据用于在线 RL，结合数据混合与训练设计提高样本效率，适合参考新旧数据的配比。

## 技术报告：精度、系统与工业后训练

### 97. [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437v2) · arXiv:2412.19437

DeepSeek-V3 是理解 FP8 混合精度训练的重要报告：矩阵乘、累加、主权重和敏感算子采用不同精度。

### 98. [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348v1) · arXiv:2606.19348

DeepSeek-V4 介绍长上下文架构、MoE 与优化系统升级，可与 V3 对照新一代训练基础设施。

<a id="p52"></a>

### 99. [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534v2) · arXiv:2507.20534

BF16 参数／FP32 梯度累加、FP8 激活存储、RL 基础设施；不能据此称作 FP8 GEMM 训练。

### 100. [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653v2) · arXiv:2607.24653

Kimi K3 的架构、长上下文与大规模后训练报告，适合查看 frontier MoE 的系统设计和精度实践。

### 101. [Kimi K2.5: Visual Agentic Intelligence](https://arxiv.org/abs/2602.02276v2) · arXiv:2602.02276

Kimi K2.5 的多模态、agent 与后训练报告，可与 K2 对照模型训练链和工程变化。

### 102. [MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780v2) · arXiv:2601.02780

MiMo-V2-Flash 介绍混合注意力、MTP 与多教师 OPD，提供工业规模能力整合的实际背景。

### 103. [MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement](https://arxiv.org/abs/2610.11959v1) · arXiv:2610.11959

MiMo-V2.6 讨论扩大 RL 与自我改进的训练体系，适合与早期 MiMo 的蒸馏和后训练流程对照。

### 104. [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763v2) · arXiv:2602.15763

GLM-5 介绍异步 RL 基础设施和长程 agent 训练，适合查阅 rollout／learner 解耦及陈旧度管理背景。

### 105. [GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models](https://arxiv.org/abs/2508.06471v1) · arXiv:2508.06471

GLM-4.5 的多阶段训练、专家迭代和 ARC 能力整合报告，提供 MoE 后训练配方参照。

### 106. [Nemotron-Cascade 2: Post-Training LLMs with Cascade RL and Multi-Domain On-Policy Distillation](https://arxiv.org/abs/2603.19220v2) · arXiv:2603.19220

Nemotron-Cascade 2 通过跨领域 Cascade RL 和多领域 OPD 整合中间教师能力，讨论如何恢复领域回退。

### 107. [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948v2) · arXiv:2501.12948

DeepSeek-R1 展示纯 RL 的推理行为涌现及多阶段后训练，并用推理数据训练小模型，区分 RL 与蒸馏两条路径。

<a id="p51"></a>

### 108. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) · arXiv:2505.09388

GRPO、大 batch 与数据复用背景；公开细节不足以判定 prefix IS。

## 经典基础：surrogate、trace 与访问分布校正

<a id="p55"></a>

### 109. [Proximal Policy Optimization Algorithms (PPO)](https://arxiv.org/abs/1707.06347) · arXiv:1707.06347

局部 ratio surrogate 与 clipping；clipping 不等于任意状态上的硬 trust-region 保证。

<a id="p54"></a>

### 110. [Trust Region Policy Optimization (TRPO)](https://proceedings.mlr.press/v37/schulman15.html)

旧状态 surrogate 在旧策略点一阶相合，结合策略距离控制近似误差。

<a id="p56"></a>

### 111. [IMPALA / V-trace](https://proceedings.mlr.press/v80/espeholt18a.html)

截断 TD residual 与 trace 递推处理异步 actors；需连 critic 一起理解。

### 112. [Safe and Efficient Off-Policy Reinforcement Learning](https://arxiv.org/abs/1606.02647v2) · arXiv:1606.02647

Retrace 用截断 trace 构造低方差、收缩的 off-policy 价值更新；它依赖 return／critic 结构，并非给 policy loss 直接乘完整 prefix ratio。

### 113. [Sample Efficient Actor-Critic with Experience Replay](https://arxiv.org/abs/1611.01224v2) · arXiv:1611.01224

ACER 结合截断 IS、偏差补偿与 trust region，让 actor-critic 有效使用回放；适合理解截断之后怎样补偿期望。

### 114. [Breaking the Curse of Horizon: Infinite-Horizon Off-Policy Estimation](https://arxiv.org/abs/1810.12429v1) · arXiv:1810.12429

直接估计稳态访问分布密度比，避免整条轨迹权重随 horizon 爆炸，是从轨迹 IS 转向 occupancy correction 的代表工作。

### 115. [DualDICE: Behavior-Agnostic Estimation of Discounted Stationary Distribution Corrections](https://arxiv.org/abs/1906.04733v2) · arXiv:1906.04733

DualDICE 通过优化估计折扣状态—动作分布比，无需已知 behavior policy；适合理解访问分布校正与动作 ratio 的区别。

<a id="p59"></a>

### 116. [Policy Optimization via Importance Sampling (POIS)](https://arxiv.org/abs/1809.06098) · arXiv:1809.06098

用 IS 不确定性与回报下界控制旧数据复用；经验 ESS 不能直接替代总体二阶矩保证。

## TIM 校正规则的技术来源补充

### 117. [Ling and Ring 2.6 Technical Report](https://arxiv.org/abs/2606.15079v1) · arXiv:2606.15079

§3.2.3 给出 KPop 的双向 binary-KL mask，并回顾 IcePop 的双侧 ratio gate；适合直接核对两者的目标函数。

### 118. [KPop: Taming Training–Inference Mismatch in Reinforcement Learning with Adaptive Masking Regions](https://ringtech.notion.site/kpop) · 技术博客

把固定 ratio 接受区间改成 sampled token 对其余词表的 binary KL 区域。它使用 KL 产生 mask，区别于 RSC 的可微 KL loss。

### 119. [Small Leak Can Sink a Great Ship—Boost RL Training on MoE with IcePop!](https://ringtech.notion.site/icepop) · 技术博客

用双侧区间屏蔽异常 train/inference ratio。实际使用时需区分 gate 乘 PPO 与区间内保留 IS 权重的组合。

### 120. [Your Efficient RL Framework Secretly Brings You Off-Policy RL Training](https://fengyao.notion.site/off-policy-rl) · 技术博客

解释现代 rollout/trainer 的概率失配与 TIS 校正；token 与 sequence 校正必须分别注明比率的定义。
