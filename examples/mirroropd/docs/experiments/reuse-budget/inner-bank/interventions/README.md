# TIM 对齐后怎么处理 reuse：IS、条件 KL 与 weighted teacher

本报告比较同一批历史复用 16 次时的更新方案：在 checkpoint 29/30/31 恢复模型与 Adam，完成 **63 个训练分支、1008 次更新**。其中 39 个分支比较状态权重、完整 prefix 导数和条件 KL，24 个分支补测 weighted teacher。三个起点来自同一条轨迹。

本页“TIM 对齐”指该次独立分支在保存批次上的起点验收，不能推广为当时所有生产训练均已对齐。后来发现的 CPU 初始化 RoPE 缓存缺陷及修复回放见[执行一致性审计](../../../../infra/numerics/train-inference/README.md#cpu-初始化与-rope-缓存生命周期)；本页保留原 63 分支结果，尚未按新修复重跑整套干预。

另有[origin0/160单批32更新扫描](prefix-sweeps.md)，与本页 63 分支使用不同起点、轨迹和历史执行条件，单独报告。

阅读顺序：[推荐方案](#1-现在最值得推进什么) → [共同设置](#2-比较条件与指标) → [条件 KL 与 weighted teacher](#3-条件-kl-与-weighted-teacher结果和机制) → [IS 为什么没有胜出](#4-is覆盖与完整-prefix-导数) → [全部方法设置](#5-完整方法设置与实现核验) → [下一步](#6-下一步验证什么)。

## 1. 现在最值得推进什么

**最有希望的是在原 OPD 上加系数 1 的条件 anchor KL，并将原生词表实现 `anchor_kl1` 作为下一轮优先候选。** 它在三个起点的两个 heldout bank 都优于未加权基线，测得额外运行时间约 13%。原来的合法支持 `behavior_kl1` 保留为效果参照：其 teacher-bank 平均收益稍大，但耗时约多 48%。

它们都让学生在朝教师移动时保留生成时 learner 的约束：

$$
\mathcal L=\mathbb E_{h\sim\widehat d_\beta}\left[
\mathrm{KL}(p_\theta(\cdot\mid h)\Vert T(\cdot\mid h))
+\mathrm{KL}(p_\theta(\cdot\mid h)\Vert q(\cdot\mid h))\right],
$$

其中 $q$ 是本批起始 learner，16 次更新内冻结。原生实现让两项 KL 共用 full-vocab 支持；合法支持实现的第二项使用 rollout 合法 token 分布。共同支持下，它对应 **κ=0、η=0.5 的几何 weighted teacher**。这是控制条件漂移的方案，没有恢复新策略的历史分布。

| 方案                      | initial 额外改善 | teacher 额外改善 | 测得额外耗时 | 当前定位                           |
| ------------------------- | ---------------: | ---------------: | -----------: | ---------------------------------- |
| 原生 anchor KL=1          |         0.001122 |         0.000935 |       约 13% | 优先验证效果与成本的候选           |
| 合法支持 behavior KL=1    |         0.001052 |         0.001052 |       约 48% | 效果参照，三起点两个 bank 均改善   |
| 生产几何 MDPO，κ=0、η=0.5 |         0.001100 |         0.000374 |       约 10% | 有潜力的执行路径，先核对数值一致性 |

“额外改善”是相对同起点未加权基线、三起点的平均 RKL 下降，越大越好；不是百分比。时间包含动作评分与固定 heldout 评估，尚不是生产吞吐测试。两种 KL=1 实现没有证明谁在最终质量上更好。后续[算子核对](../../../../infra/performance/full-vocab/operators.md#legal-vocab-layout)已定位到合法词表紧凑裁剪导致的 GEMM 退化；保持合法支持的对齐原型能接近原生 anchor 的成本，因此 13% 与 48% 的差距不代表两种算法的固有开销。

![候选方案的收益、成本与训练拟合](figures/weighted-target-cost.png)

**读图：** 左栏为两个 bank 等权后的平均额外改善，正值更好；中栏为每个起点相对基线的耗时增量再取平均；右栏为原教师 training RKL 的首末变化。保留两个 bank 的分别比较见第 3 节，不能只按左栏总平均选方案。

当前不优先增加 κ：平方根、算术目标虽然能进一步改善 initial bank，却损害 teacher bank。也不优先接入严格 prefix IS：起点 TIM 已经为零，reuse 仍造成长 prefix 权重集中，直接加权没有稳定收益。

最需要解决的仍是 **teacher-bank MATH-500 的负结果**。下一轮扩大该来源的 heldout，并补 fresh rollout 与相同预算下减少 reuse 的对照。生产默认保留未加权 OPD，待这一步验证后再决定切换。

<a id="1-实验在比较什么"></a>

## 2. 比较条件与指标

问题是：**TIM 已对齐、同批 reuse=16 时，修正旧历史分布是否比直接优化这些历史上的条件 KL 更有效？** 本实验实际更新参数，区别于[原始论文权重的端点回放](../../../../infra/numerics/train-inference/README.md#在真实-reuse16-轨迹上回放-ctpominprogspovespo)。

```mermaid
flowchart LR
    A[checkpoint 29 / 30 / 31<br/>恢复 model + Adam] --> B[对应 rollout 30 / 31 / 32<br/>每批 64 条完整回答]
    B --> C[同一起点的配对分支<br/>固定历史更新 16 次]
    C --> D[训练：局部 RKL、梯度、ratio]
    C --> E[固定 heldout：0 / 4 / 8 / 16<br/>initial 与 teacher 两个 bank]
    D --> F[分别判断优化收益与历史覆盖]
    E --> F
```

| 项目      | 实际设置                                                                                                               |
| --------- | ---------------------------------------------------------------------------------------------------------------------- |
| 模型      | Qwen3-1.7B ← Qwen3-4B-Instruct-2507                                                                                    |
| 原 run    | `tim-aligned-full-vocab-50outer-20261122`                                                                              |
| 起点对应  | checkpoint 29/30/31 → rollout 30/31/32；Adam step 464/480/496                                                          |
| 每个分支  | 64 条完整回答，最长 7168 token；固定顺序累积后更新，复用 16 次                                                         |
| Optimizer | 原 Adam 一、二阶矩与 FP32 master；固定 LR $10^{-6}$、betas=(0.9, 0.999)、eps=$10^{-8}$、weight decay 0.01、clip norm 1 |
| 学生执行  | 生产 aligned backbone、V2 scorer、BF16 forward、FP32 master/累积、activation checkpointing、`precompute_fused` KL      |
| 教师执行  | 独立原生 BF16、BI 关闭；一次缓存 hidden/head，各分支共用                                                               |
| Heldout   | 6 来源 × 4 题 × initial/teacher 两个 bank，共 48 条完整保存回答                                                        |
| 评估      | 更新 0/4/8/16 后记录逐题、分来源 token-mean 与 question-mean RKL；主比较为六来源 question-mean 等权平均                |

Initial bank 是初始学生生成的固定历史，teacher bank 是教师生成的固定历史。它们测量两种状态分布上的条件 RKL，不是当前分支重新 rollout 的答案准确率。每个来源按 source ID 排序取 4 题，来源为 MATH-500、AMC23、AIME24/25/26、DAPO。

八张 H800 上运行独立副本，各分支恢复相同起点，使用同一批历史、教师缓存和回答顺序。该执行不复制原 FSDP 的通信与 shuffle 求和顺序，因此对照始终是本轮 `none`。三个起点来自同一条训练轨迹，并共用一个 48 条历史面板；配对 bootstrap 表示面板内题目差异，不表示多 seed 不确定性。

主组比较 8 种方法、3 个起点；另外 13 种方法先在 rollout 31 比较。条件 KL 系数 1 在该起点表现较好后，再补 rollout 30/32，共 39 个分支。所有分支均完成 16 次更新。

补测的 24 个分支为 6 组 κ/η 加未加权与原生 anchor KL 两个对照，三个起点全部运行，没有按首个起点的结果筛选。三个重跑未加权分支的最终动作评分和全部 heldout 均与原实验逐位一致。

<a id="5-behavior-kl收益来源差异与成本"></a>

## 3. 条件 KL 与 weighted teacher：结果和机制

在原 OPD 目标上增加生成时 learner 的条件 reverse KL：

$$
\mathcal L_{\rm reg}
=\frac1{N_{\rm tokens}}\sum_{i,t}
\left[K_{it}+\lambda\,\mathrm{KL}\bigl(\pi_\theta(\cdot\mid h_{it})\Vert\beta(\cdot\mid h_{it})\bigr)\right].
$$

参考 hidden/head 来自冻结的生成时 learner，使用与 rollout 一致的合法 token 支持。它限制每个旧状态上的条件漂移，改变优化目标，而不是补齐 prefix 测度。

### 系数 1 在三个起点均改善平均 RKL

| 起点 | initial：未加权 → KL=1 | teacher：未加权 → KL=1 | KL=1 的严格 prefix ESS/N |
| ---- | ---------------------: | ---------------------: | -----------------------: |
| 30   |        -0.952 → -1.382 |        -0.679 → -1.149 |                    2.54% |
| 31   |        +0.625 → -1.180 |        -1.257 → -2.640 |                    3.03% |
| 32   |        -1.523 → -2.444 |        -5.604 → -6.909 |                    2.39% |

RKL 列单位为 $10^{-3}$。三起点平均，相对未加权基线，KL=1 在 initial 和 teacher 上分别多改善约 0.001052 / 0.001052。Rollout 31/32 的两个 bank 配对区间均落在改善方向；rollout 30 的区间包含零。KL=1 是在 rollout 31 筛选后再补另两个起点，因此这是相邻起点确认，不是预先固定超参数的多 seed 验证。

### 平均收益掩盖了 MATH-500 的负结果

![KL=1 相对基线的分来源 RKL 差值](figures/regularizer-by-source.png)

**读图：** 蓝色代表 KL=1 更好，红色代表更差，单位 $10^{-3}$。每个格子是同一起点、同一来源的题目均值差；最右列为三个起点平均。

Teacher-bank 的 AIME、AMC、DAPO 在三个起点均改善；MATH-500 却三次都变差，分别为 +0.005572 / +0.002413 / +0.001207。Initial-bank 的 MATH-500 三起点平均也略差。该来源每个 bank 仅 4 题，下一轮应增加题目、检查逐题和回答长度，不能用总平均盖过这项风险。

### 更强的 KL 约束并不更好

Rollout 31 上，$\lambda=0.1/1/10$ 的 initial ΔRKL 为 +0.709 / −1.180 / −0.632，teacher 为 −0.810 / −2.640 / −0.969，单位 $10^{-3}$。系数 0.1 接近基线；系数 10 将末次更新前的平均 behavior KL 从系数 1 的约 0.01047 压到约 0.00144，但最终 prefix ESS 仍只有 6.65%，RKL 收益也没有更好。

条件 KL 小并不保证几千步历史 ratio 的乘积稳定。约束增强同时削弱朝教师的更新，超参数应按跨状态收益与成本选择，不能仅按 ESS 选择。

若教师和 behavior 在同一支持集上，单个状态的目标可写成

$$
\mathrm{KL}(\pi\Vert T)+\lambda\mathrm{KL}(\pi\Vert\beta)
=(1+\lambda)\mathrm{KL}(\pi\Vert q_\lambda)+\mathrm{const},\qquad
q_\lambda\propto T^{1/(1+\lambda)}\beta^{\lambda/(1+\lambda)}.
$$

这解释了它与 weighted teacher 的关系：目标被拉向 behavior 锚点。本实验的教师 KL 保留原生 full-vocab 支持，behavior KL 使用合法 token 支持，因此该恒等式用于共同支持下的机制解释，不把实际两个 loss 直接合并为一个头。此处只验证条件 KL 正则，没有实现完整 RSC 的 score-centering/TIS 组合。

这里已缓存冻结 learner hidden/head；生产每个 outer 还需要准备参考。统一的运行时间与显存比较见本节末尾及第 1 节成本图。

### 三起点比较：几何目标较平衡，新增形状没有同时改善两个 bank

![Weighted teacher 在三个起点相对未加权基线的 RKL](figures/weighted-target-heldout.png)

**读图：** 每行是一种方法，圆点、方块、三角分别为 rollout 30/31/32，黑色短竖线为三起点均值，彩色横线连接三起点范围，不是置信区间。横轴是相对同起点 `none` 的最终 RKL 差值，左侧绿色区域更好。η=0.5 时，增大 κ 改善了 initial bank，却明显损害 teacher bank。η=0.1 也没有消除这个取舍。

下表是三起点平均的最终 RKL 相对训练起点的变化，单位 $10^{-3}$；ESS 列按 rollout 30/31/32 顺序列出。`behavior_kl1` 引用原来的三组结果，其余均来自本次补测。

| 方法                   | initial ΔRKL | teacher ΔRKL | 4096-prefix ESS/N：30 / 31 / 32 |
| ---------------------- | -----------: | -----------: | ------------------------------- |
| 未加权                 |       -0.617 |       -2.513 | 2.45% / 2.77% / 3.34%           |
| 合法支持 behavior KL=1 |       -1.669 |       -3.566 | 2.54% / 3.03% / 2.39%           |
| 原生支持 anchor KL=1   |       -1.739 |       -3.448 | 4.88% / 3.12% / 2.40%           |
| κ=0，η=0.5             |       -1.717 |       -2.888 | 2.80% / 2.81% / 2.38%           |
| κ=0.5，η=0.5           |       -2.285 |       +0.422 | 5.14% / 4.49% / 4.54%           |
| κ=1，η=0.5             |       -2.263 |       +2.493 | 6.47% / 6.06% / 2.42%           |
| κ=0，η=0.1             |       -1.072 |       -1.199 | 6.39% / 3.22% / 6.62%           |
| κ=0.5，η=0.1           |       -1.255 |       +0.506 | 11.72% / 13.86% / 9.60%         |
| κ=1，η=0.1             |       -1.386 |       +0.237 | 6.42% / 6.20% / 3.23%           |

几何目标 η=0.5 相对未加权，在 initial/teacher 上平均多改善约 **0.001100 / 0.000374**；其中 rollout 32 的 teacher bank 比基线差约 0.000172。原生 anchor KL=1 对应为 **0.001122 / 0.000935**，三个起点的两个 bank 均优于基线。合法支持 behavior KL=1 的三起点平均为 **0.001052 / 0.001052**。现有面板更支持保留系数 1 的条件约束，而不是切换到更大的 κ。

平方根 η=0.5 的 initial 平均改善最多，但 teacher bank 平均较基线差约 0.002935；算术 η=0.5 则差约 0.005007。算术目标 η=0.1 的 teacher bank 在 rollout 30/31 上升、rollout 32 下降，三个起点都弱于各自未加权基线。历史 30B 教师实验的 κ 排名没有直接迁移到这里的固定历史 RKL。

![Weighted teacher 的严格 prefix ESS 轨迹](figures/weighted-target-prefix-ess.png)

图按 η 分成两行，每个面板只对比同一强度的三个 κ 与基线；虚线为单条回答主导时的 ESS 下限。平方根 η=0.1 的末次 prefix ESS/N 为 **11.72% / 13.86% / 9.60%**，明显高于基线，却在三个起点都损害 teacher-bank RKL。几何 η=0.5 的 ESS 仍只有约 2%–3%。**Weighted teacher 可以改变更新方向与漂移强度，没有替代 prefix 换测度；提高 ESS 也不自动改善蒸馏。**

### 来源差异与训练信号

![Weighted teacher 相对未加权的分来源 RKL](figures/weighted-target-by-source.png)

**读图：** 每格是三个起点平均、相对未加权的最终 RKL 差值，单位 $10^{-3}$，蓝色更好。所有加约束方法的 teacher-bank MATH-500 都较弱，增加 κ 后，负结果还扩展到 AIME 和 DAPO，不能只归因于一项 MATH-500 平均值。

三起点平均的未加权 training RKL 首末变化为 −0.05059，几何 η=0.5 为 −0.04811，平方根/算术 η=0.5 为 −0.03327 / −0.02582；对应 η=0.1 为 −0.02570 / −0.01420 / −0.01260。末次训练测量在第 16 次更新前。它们直接改变了蒸馏信号，不只是给相同梯度乘一个常数。算术 η=0.1 在三个起点的 16 次更新中分别裁剪 15/13/16 次，几何 η=0.5 为 3/3/3 次，实际 Adam 更新还受到原有裁剪的影响。

### 理论等价不等于 BF16 轨迹逐位一致

CPU FP64 下，六组生产 MDPO 梯度与显式幂均值目标的相对 L2 误差不超过 $6\times10^{-15}$；κ=0 与两个独立 KL 的梯度对照也通过。实际 CUDA BF16 fused 梯度相对 FP64 为约 **0.03%–0.34%**。

短批中，原生 anchor KL=1 与 κ=0、η=0.5 的首次更新后动作分数逐位一致；完整长批的首次更新也一致。但两条路径分别计算 VJP：一个累加两个 KL 梯度，另一个先构造 MDPO 梯度再施加 $1/\eta$。生产 `PrecomputedVJP` 会将中间梯度存为 BF16；后续参数改变后，舍入和累加顺序不同。16 次更新后的动作 logprob RMS 差为 **0.0365 / 0.0366 / 0.0340**，因此不能将两个实现的最终差值解释为目标函数不同，也不能只用理论恒等式保证训练结果一致。这里没有把该数值差异的各个环节单独做因果消融。

三个重跑 `none` 的末次动作评分和全部 heldout 均与原实验逐位一致，排除了本次整体执行漂移。κ=0、η=0.1 的首次更新已不逐位一致，说明较大的 $1/\eta$ 尺度也值得单独核对；本轮保留生产算子路径作为实测条件，不据此改写历史精度结论。

三起点平均运行时间：未加权约 836 秒，生产几何 η=0.5 约 918 秒，增加约 **10%**；原生两个 KL 约 948 秒，增加约 **13%**。原合法支持 behavior KL=1 约 1233 秒，增加约 **48%**。都包含固定评估和评分，不包含本次 checkpoint 合并；较快的执行尚不能视作与原 `behavior_kl1` 无差别替换。显存峰值约 33.4 GiB，基线约 32.8 GiB。

2026-11-24 的[算子走读与受控计时](../../../../infra/performance/full-vocab/operators.md#legal-vocab-layout)将主要时间差定位到 151669 行紧凑合法词表触发的 GEMM 退化：每 chunk128 的 hidden 梯度为 6.008 ms，对齐宽度为 0.356 ms。保持合法支持的对齐原型与原生 anchor 成本接近，但尚未接入正式训练。研究脚本的 heldout 还在 `no_grad` 下预计算了无用 VJP，进一步限制了上述百分比作为训练吞吐指标的含义；原始实验时间与结果保持不变。

![两个 KL 实现与几何 MDPO 的 heldout 轨迹](figures/weighted-target-candidates.png)

**读图：** 各面板显示相对自身起点的 RKL 变化；同一列为同一 rollout，上下为两个 bank。曲线只连接 0/4/8/16 的固定评估点。原生 anchor KL 与几何 MDPO 的中后段轨迹会分开，说明理论等价不能代替实际数值验收。

### 我们以前测过 weighted teacher 吗

**测过，而且有完整的长程训练。** [Weighted teacher / TOP-D 报告](../../../learning-signal/weighted-targets.md)记录了 E55/E56/E57：学生 Qwen3-1.7B-Base，教师 Qwen3-30B-A3B-Instruct-2507，分别取 $\kappa=0/0.5/1$，共同使用 $\eta=0.1$、batch 64、reuse 16、100 outer，共 1600 次更新。五基准最终宏平均准确率分别为 **27.37% / 29.39% / 29.93%**，生成长度触顶率为 **44.03% / 17.65% / 13.20%**。这些实验表明目标形状影响长尾与训练结果；更细的 $\kappa/\eta$ 短程网格和固定池对照见[机制核对](../../../learning-signal/weighted-targets-controls.md)。

本轮 behavior KL 与 weighted teacher 的联系可以精确到参数。在共同支持集上，取冻结 anchor $q=\beta$、$\kappa=0$，目标为

$$
m_{0,\eta}\propto q^{1-\eta}T^\eta,\qquad
\frac1\eta\mathrm{KL}(p\Vert m_{0,\eta})
=\mathrm{KL}(p\Vert T)+\frac{1-\eta}{\eta}\mathrm{KL}(p\Vert q)+\mathrm{const}.
$$

因此 $\lambda=(1-\eta)/\eta$，即 $\eta=1/(1+\lambda)$。本轮 $\lambda=0.1/1/10$ 分别对应 $\eta=10/11,\ 1/2,\ 1/11$；历史 E55 的 $\eta=0.1$ 对应 **$\lambda=9$**，并不是本轮表现较好的 $\lambda=1$。这里保留了 MDPO 的 $1/\eta$ 尺度，不能只混合目标而忽略 loss 尺度。

主比较的 regularized KL 实际使用两个独立 KL，教师和 behavior 的支持集按前文设置。后续补测直接调用生产 MDPO weighted-target 路径，比较 $\kappa=0/0.5/1$，结果见本报告后文。历史 E55–E57 的教师、执行精度和停止协议不同，不能把其准确率当成本轮的对照结果。一般 $\kappa$ 的目标与实现约定见[镜像理论](../../../../theory/mirror-descent/objectives.md#weighted)。

两种加权也作用于不同位置：prefix IS 改变历史状态的系数；weighted teacher 改变每个状态里的目标动作分布。后者的几何特例能提供条件 behavior KL 约束，但不会恢复历史分布或保证 prefix ESS。

<a id="2-tim-消除后prefix-ess-为什么仍然下降"></a>

<a id="3-各种权重真正更新参数后是否更好"></a>

<a id="4-完整-prefix-导数为何表现更差"></a>

## 4. IS：覆盖与完整 prefix 导数

### TIM 消除后，prefix ESS 为什么仍然下降

所有起点的动作 logprob 与 behavior **逐位一致**，inner 0 的 ratio 全为 1。下图只看未加权分支，隔离权重变形的影响。

![三个起点的单 token ESS 与严格 prefix ESS](figures/lag-token-prefix.png)

**读图：** 蓝线是当前动作 ratio 的 ESS，橙线是此前 4096 个动作 ratio 连乘后的 ESS。Rollout 30/31 在第 16 次更新时，单 token ESS/N 仍为 98.55% / 98.41%，prefix ESS/N 却只有 2.45% / 2.77%；rollout 32 的 prefix ESS/N 为 3.34%。局部概率变化不大，不代表累计历史概率变化小。

以 rollout 30 为例，仅一次 Adam 更新后，4096-prefix ESS/N 就从 100% 降至 29.50%；4 次更新降至 4.28%。16 次更新时，41 条存活回答中，一条占归一化权重的 99.70%，有效样本数约为 **1.01 条**。

$$
\frac{\mathrm{ESS}}N=\frac{(\sum_i W_i)^2}{N\sum_i W_i^2},\qquad
\log W_{i,<t}=\sum_{j<t}\log\frac{\pi_\theta(a_{ij}\mid h_{ij})}{\beta(a_{ij}\mid h_{ij})}.
$$

ESS 的分母是该位置仍存在的回答数，图中虚线为单条回答主导时的 $1/N$。不同位置的存活集合不同；同一回答内 token 也不作为独立样本。ESS 随更新可能回升，因为主导权重的回答会变化。

同时存在尺度问题：rollout 30/31 的末次 4096-prefix ratio 样本均值约为 $5.1\times10^{-15}$ / $3.3\times10^{-11}$。这来自有限的存活回答截面，不能将其当作总体期望。对实际更新而言，它意味着旧样本上的权重既集中，又整体变小。**自归一化只能恢复整体尺度，不能增加覆盖。**

### 各种权重真正更新参数后，是否更好

![主组八方案与 KL=1 在三个起点相对基线的最终 RKL](figures/paired-three-starts.png)

**读图：** 每个点是同一起点、16 次更新后相对 `none` 的 RKL 差值；越左越好，黑色短线为三个起点均值。多数权重方案在两个 bank 间存在取舍，条件 KL=1 的六个点均在改善方向。

下表为主组及 KL=1 的三起点平均变化，相对各自训练起点，单位 $10^{-3}$。负值表示 RKL 下降；不是相对基线的百分比提升。

| 方法                  | initial ΔRKL | teacher ΔRKL | 结论                             |
| --------------------- | -----------: | -----------: | -------------------------------- |
| 未加权                |       -0.617 |       -2.513 | 当前基线                         |
| 严格 prefix           |       +0.496 |       -2.576 | initial 平均变差                 |
| 自归一化 prefix       |       +1.305 |       -3.057 | 恢复尺度，未恢复覆盖             |
| MinPRO 状态改造       |       +1.396 |       -3.073 | teacher 有改善，initial 变差     |
| GSPO 风格历史几何平均 |       -0.517 |       -2.278 | 系数近均匀，接近基线             |
| VESPO 状态改造        |       +0.923 |       -2.178 | 没有统一收益                     |
| ESS 80% 控制          |       -0.264 |       -3.330 | teacher 更好，initial 改善较小   |
| 最近 128 动作         |       +0.087 |       -3.935 | teacher 更好，initial 接近零变化 |
| 条件 behavior KL=1    |       -1.669 |       -3.566 | 三个起点两个 bank 均优于基线     |

#### ESS 改善和 RKL 改善是两回事

![Rollout 31 所有方案的最终 RKL 差值、配对区间与 ESS](figures/outer31-comparison.png)

**读图：** 左两栏是最终 RKL 相对 `none` 的逐题配对差值及分来源 bootstrap 95% 区间；右栏分别展示严格 prefix ESS 和实际系数 ESS。未加权、条件 KL 的橙圈为 100%，只因它们没有进行重要性加权。CTPO cost 的高 ESS 来自截断下界，GSPO 风格的高 ESS 来自削弱累计指数，含义不同。

主组的严格 prefix 在 4096 位置最终系数 ESS/N 为 3.6% / 3.1% / 8.3%；ESS 80% 控制将实际系数 ESS/N 保持在 85.8% / 81.0% / 88.5%，但对应原始 prefix ESS/N 仍只有 2.5% / 4.3% / 3.6%。提高了更新系数的均匀程度，没有让新旧历史分布重新接近。

#### 自归一化还会改变回答内的训练位置

![Rollout 30 各相对位置的平均权重](figures/outer30-allocation.png)

`prefix_sn` 末次前 10% 相对位置的平均系数约为 9.70，最后 10% 约为 0.0008。回答内各十分位的 token 数近似相同，因此约 97% 的系数总量落在开头；MinPRO 状态改造约为 79%。VESPO 状态改造另有约 49.5% 的 FP32 系数为零。

这说明全批归一化后的“平均系数为 1”仍可能让长回答后半段几乎没有训练信号。几何平均、短窗口和温度控制都在减弱这一现象，但也主动改变了严格换测度的目标。

#### 完整回答级加权也没有消除取舍

Rollout 31 的完整回答级 `sequence_sn`、`vespo_sequence1`、`vespo_sequence2` 的 initial ΔRKL 分别为 +2.413 / +2.037 / +2.465，teacher 为 −3.704 / −3.384 / −1.215，单位 $10^{-3}$。它们仍未同时胜过基线。`gspo_sequence` 为 −0.004 / −0.532，系数 ESS 接近 100%，相对均匀基线的改变较弱。

这些系数依赖当前状态之后的动作，用来筛选或重加权整条保存回答；不能解释成只依赖过去的 prefix 修正。原始论文公式与本实验 OPD 改造的区别见第 5 节。

### 完整 prefix 导数为何表现更差

仅给局部 KL 乘 detached prefix 系数，和对 $\sum_t W_{<t}K_t$ 完整求导，是两种更新。后者多出未来 cost 的 score 项：

$$
\nabla_\theta\sum_t W_{<t}K_t
=\sum_tW_{<t}\nabla_\theta K_t
+\sum_j\nabla_\theta\log\pi_\theta(a_j\mid h_j)
\sum_{t>j}W_{<t}K_t.
$$

因此即使 inner 0 的权重全为 1，完整导数也不同于普通 OPD；长回答的未来 cost 累加还会放大 score 项。

![Rollout 31 不同目标的训练 RKL 端点与 heldout 轨迹](figures/objective-training-heldout.png)

**读图：** 左图仅连接两个已保存的未加权 training RKL 测量端点，分别在更新前 0/15；右图是更新后 0/4/8/16 的 heldout 变化。实线为 initial bank，虚线为 teacher bank；颜色对应左图方法。训练 loss 的末次记录发生在第 16 次更新前，不能当作更新 16 次后的测量。

Rollout 31 上，完整 prefix 导数的原始 training RKL 从约 0.2499 变到约 0.2532，自归一化完整导数变到约 0.2541；initial heldout ΔRKL 分别为 +0.007480 / +0.010553。与此同时，未归一化完整导数在第 11 步附近的加权 loss 已降至约 0.00079，平均系数约 0.0037。

**加权目标下降没有转化成局部蒸馏改善。** 对有限旧样本目标，降低已采历史的概率也是减小 $W K$ 的方向；再叠加大尺度、高方差的未来 cost 项，就可能出现本轮的偏移。本实验支持排除这个未经中心化的直接接法，尚未验证增加 baseline 或 score centering 后的结果。

CTPO cost 改造使用 $\max(W_{<t},e^{-0.025\sqrt{t-1}})K_t$。末次全批下界触发率为 99.76%，4096 位置全部触发，局部系数统一为约 0.202，所以系数 ESS 为 100%，原始 prefix ESS 仍为 2.70%。此时它主要成为位置相关的 KL 缩放；initial/teacher ΔRKL 为 −0.000030 / −0.001126，尚未显示稳定优势。

<a id="6-方法定义与实现核验"></a>

## 5. 完整方法设置与实现核验

### Full-vocab OPD 的历史系数

令行为策略为 $\beta$，当前学生的原生 full-vocab 分布为 $p_\theta$，实际 rollout 的合法 token 分布为 $\pi_\theta$，教师为 $T$。第 $t$ 个回答位置的历史是 $h_{it}$，当前 sampled action 为 $a_{it}$。条件 full-vocab RKL 为

$$
K_{it}=\sum_a p_\theta(a\mid h_{it})\log\frac{p_\theta(a\mid h_{it})}{T(a\mid h_{it})}.
$$

局部 KL 保留生产代码的原生输出词表；动作 logprob 则屏蔽 tokenizer 不支持的输出行，再归一化为 $\pi_\theta$。当前动作已在局部 KL 中精确求和，训练一个状态上的条件目标不再需要 sampled-action IS。要改变历史分布，使用严格排除当前动作的

$$
\ell_{it}=\sum_{j<t}\log\frac{\pi_\theta(a_{ij}\mid h_{ij})}{\beta(a_{ij}\mid h_{ij})},\qquad W_{it}=e^{\ell_{it}}.
$$

主比较的更新场来自

$$
\mathcal L_C=\frac1{N_{\rm tokens}}\sum_{i,t}\operatorname{sg}[C_{it}]K_{it}.
$$

归约始终除以原始训练有效 token 数。归一化方案先在完整 64 条历史上计算系数均值，再送入生产 full-vocab 的逐行 VJP；不在每条回答或 microbatch 内重新归一化。

这个比较固定了回答长度和归约分母。它检验旧历史上的更新方式；若目标改成 fresh rollout 的平均每 token RKL，还要处理新策略改变终止概率及期望长度的影响。完整 prefix 求导也不自动补上这一层归约变化。

### 主比较的 21 种设置与运行范围

下面的 30/31/32 均指 **rollout 编号**，对应 checkpoint 29/30/31。每个表格行是一种实际执行的方法；合计 39 个分支，每个分支 16 次 Adam 更新。所有方法保持原学习率、梯度裁剪和训练预算，不使用 PPO clipping、sampled-action TIS 或 score centering。

记 $r_{it}=\pi_\theta(a_{it}\mid h_{it})/\beta(a_{it}\mid h_{it})$，历史长度 $n=t-1$。定义

$$
\operatorname{SN}(f)_{it}=\frac{f_{it}}{\frac1{N_{\rm tokens}}\sum_{k,u}f_{ku}}.
$$

SN 在完整 64 条回答的所有有效 token 上只做一次，长回答贡献更多位置；它不是逐回答均值归一化。除下面明确标出的完整导数方法外，全部系数停止梯度。所有 ratio 每次 inner 更新前重算，权重在 CPU FP64/log 空间构造，应用时转为 FP32；没有额外裁剪原始 prefix ratio。VESPO 内部对指数输入设上界 700 防止溢出，最终 FP32 权重仍可能下溢为零。

**历史系数：** 只使用当前动作之前的信息。

| 方法标识          | 实际系数 $C_{it}$                                                         | Rollout  |
| ----------------- | ------------------------------------------------------------------------- | -------- |
| `none`            | $1$                                                                       | 30/31/32 |
| `prefix`          | $W_{it}$，不归一化                                                        | 30/31/32 |
| `prefix_sn`       | $\operatorname{SN}(W)_{it}$                                               | 30/31/32 |
| `minpro_state`    | $\operatorname{SN}(\min\{5,\min_{j<t}r_{ij}\})$；空历史取 1，没有下界裁剪 | 30/31/32 |
| `geometric_state` | $\operatorname{SN}(\exp(\ell_{it}/\max(n,1)))$                            | 30/31/32 |
| `vespo_state2`    | $\operatorname{SN}(W_{it}^{2}e^{3(1-W_{it})})$                            | 30/31/32 |
| `vespo_state1`    | $\operatorname{SN}(W_{it}e^{1-W_{it}})$                                   | 31       |
| `ess80`           | $\operatorname{SN}(W_{it}^{\gamma})$，目标 ESS/N ≥ 0.8                    | 30/31/32 |
| `ess50`           | 同上，目标 ESS/N ≥ 0.5                                                    | 31       |
| `window128`       | $\operatorname{SN}(\prod_{j=\max(1,t-128)}^{t-1}r_{ij})$                  | 30/31/32 |
| `window32`        | 同上，窗口改为 32                                                         | 31       |

MinPRO 的历史最小值不额外包含一个虚拟 ratio=1，因此非空历史的系数可以大于 1，最多为 5，再进行 SN。历史几何平均是 GSPO 风格改造，不是完整回答级 GSPO。

ESS 控制每次 inner 选择一个全批共享的 $\gamma\in[0,1]$。同时要求以下两类 ESS/N 达标：64 条回答各自的平均系数之间的 ESS；固定位置 32/128/512/1024/2048/4096/6144 的回答截面 ESS，且该位置至少有 16 条回答存活。实现先扫描 101 个指数网格点，再对最大可行网格点右侧区间二分 24 次。它通过减弱指数主动引入偏差，是本实验的 ESS 温度控制，不是原论文 TETPO 的原样实现。

**完整回答系数：** 设回答长度为 $H_i$，$S_i=\prod_{j=1}^{H_i}r_{ij}$。每条回答的同一个系数重复应用到全部位置，SN 仍按全批 token 计算。

| 方法标识          | 实际系数 $C_{it}$                       | Rollout |
| ----------------- | --------------------------------------- | ------- |
| `gspo_sequence`   | $\operatorname{SN}(S_i^{1/H_i})$        | 31      |
| `sequence_sn`     | $\operatorname{SN}(S_i)$                | 31      |
| `vespo_sequence1` | $\operatorname{SN}(S_i e^{1-S_i})$      | 31      |
| `vespo_sequence2` | $\operatorname{SN}(S_i^2 e^{3(1-S_i)})$ | 31      |

这些方法会使用当前位置之后的动作。`gspo_sequence` 采用完整回答的长度归一化 ratio，但没有原 GSPO 的 advantage、PPO clip 或逐回答 $1/H_i$ loss 归约；本实验仍是全批 token-mean。VESPO 固定比较两种形状，没有给非负 OPD KL 虚构正负 advantage 分支。

**改变求导或增加条件约束：**

| 方法标识         | 实际目标与求导                                                                     | Rollout  |
| ---------------- | ---------------------------------------------------------------------------------- | -------- |
| `prefix_full`    | $\sum_{it}W_{it}K_{it}/N_{\rm tokens}$ 的完整导数，不归一化                        | 31       |
| `prefix_full_sn` | 完整 prefix 导数乘 $1/\bar W$；SN 分母停止梯度                                     | 31       |
| `ctpo_cost`      | $\sum_{it}\max(W_{it},b_t)K_{it}/N_{\rm tokens}$，$b_t=e^{-0.025\sqrt n}$；不做 SN | 31       |
| `behavior_kl0p1` | $K_{it}+0.1\,\mathrm{KL}(\pi_\theta\Vert\beta)$，$C=1$                             | 31       |
| `behavior_kl1`   | $K_{it}+1\,\mathrm{KL}(\pi_\theta\Vert\beta)$，$C=1$                               | 30/31/32 |
| `behavior_kl10`  | $K_{it}+10\,\mathrm{KL}(\pi_\theta\Vert\beta)$，$C=1$                              | 31       |

`prefix_full_sn` 是未归一化目标的完整导数再乘固定尺度，不对 SN 分母求导。`ctpo_cost` 的局部 KL 导数使用 $\max(W,b_t)$，prefix-score 项仅保留 $W\ge b_t$ 的位置，并使用原始 $W$；这是 CTPO 思想的非负 OPD cost 改造。原始 CTPO 的 clipping 依赖 advantage 符号，不能将本设置称为原算法复现。

条件 KL 的参考是本分支起始 checkpoint 的 learner，缓存 hidden/head，16 次更新内冻结，不是每个 inner 重新设置为当前学生。原教师 KL 的系数始终为 1，加入正则后没有再除以 $1+\lambda$。

论文原式、参数与引用见[统一算法参考](../../../../literature/learning-signal/TIM与离策略校正算法参考.md)；权重、完整导数与 CLI 分别由 `state_weights.py` (`ff7b2ecd0:examples/mirroropd/research/studies/learning_signal/off_policy/state_weights.py`)、`prefix_objective.py` (`ff7b2ecd0:examples/mirroropd/research/studies/learning_signal/off_policy/prefix_objective.py`) 和 `off_policy 包` (`ff7b2ecd0:examples/mirroropd/research/studies/learning_signal/off_policy/README.md`) 维护。

验收包括：

- 各起点与 behavior 的动作 logprob 逐位一致；连续更新数与恢复后的 Adam 计数一致。
- 固定 deterministic FA2 backward 后，完整长批 327,174 个动作的首步评分在八个中性分支间全部逐位相同。此前未固定 FA2 backward 的尝试出现差异，已排除出正式结果。
- 完整 prefix 与 CTPO cost VJP 对 FP64 自动微分恒等式通过；CUDA BF16 相对 FP32 dense 的 hidden/head 梯度相对 L2 误差分别约 0.177%/0.220%、0.195%/0.244%，包含非法 token mask 与跨块 future-cost 累积。

### Weighted teacher 补测设置

补测保持本报告的三个 checkpoint、完整 64 条训练回答、reuse=16、Adam 状态、48 条 heldout 历史及评估时机不变。以下 8 种方法均已在 rollout 30/31/32 完成，共新增 24 个分支、384 次更新；前文 39 分支结果保持原比较范围。

冻结的 anchor $q$ 为起始 learner 的原生 full-vocab 分布。生产 MDPO 的固定目标为

$$
m_{\kappa,\eta}(a\mid h)\propto
\begin{cases}
q(a\mid h)^{1-\eta}T(a\mid h)^\eta,&\kappa=0,\\
\left[(1-\eta)q(a\mid h)^\kappa+\eta T(a\mid h)^\kappa\right]^{1/\kappa},&\kappa>0.
\end{cases}
$$

优化 $\mathrm{KL}(p\Vert m)/\eta$，实现使用等梯度、扣除冻结 normalizer 常数的生产 MDPO objective。历史系数均为 1，不叠加 prefix IS。

| 方法标识           | κ   | η   | 用途                                |
| ------------------ | --- | --- | ----------------------------------- |
| `none`             | —   | —   | 重跑未加权基线，检查执行一致性      |
| `anchor_kl1`       | —   | —   | 原生词表 teacher KL + anchor KL     |
| `mdpo_k0_eta0p5`   | 0   | 0.5 | 与 `anchor_kl1` 等梯度的几何目标    |
| `mdpo_k0p5_eta0p5` | 0.5 | 0.5 | 平方根目标，同一 η 的形状比较       |
| `mdpo_k1_eta0p5`   | 1   | 0.5 | 算术目标，同一 η 的形状比较         |
| `mdpo_k0_eta0p1`   | 0   | 0.1 | 几何目标，对应原生 anchor KL 系数 9 |
| `mdpo_k0p5_eta0p1` | 0.5 | 0.1 | 平方根目标，历史实验使用的 η        |
| `mdpo_k1_eta0p1`   | 1   | 0.1 | 算术目标，历史实验使用的 η          |

原生支持对照用于分开“目标表达式变化”和已有 behavior KL 的合法支持选择。每组都直接测 teacher RKL、anchor KL、严格 prefix ESS、梯度及分来源 heldout；κ/η 不根据首个起点的结果再筛选。实验协议与冻结研究代码保存在 `runs/opd-prefix-study-20261123/weighted-teacher`，SwanLab 记录沿用同一项目。

<a id="7-下一步怎么选"></a>

## 6. 下一步验证什么

生产默认继续保留未加权 OPD。本轮没有找到能可靠恢复长 prefix 分布、又同时改善两个 bank 的 ratio 方案；完整 prefix 导数也不适合直接启用。

Weighted teacher 的 κ/η 补测已完成，未发现优于条件 KL=1 的统一替代。生产 MDPO 的几何路径成本较低，但接入前需统一支持集并核验 VJP 缩放和 BF16 舍入。下一轮优先比较 **原生 anchor KL=1、合法支持 behavior KL=1、未加权与减少 reuse 的同预算方案**：扩大每个来源的固定 heldout，补 fresh rollout 指标，重点追踪 MATH-500 的负结果以及额外运行时间。KL=1 的参考来源、合法支持集和每个 outer 的刷新时机，应统一接入现有 reference 流程。

若继续探索完整 prefix score，则先验证 baseline/方差控制能否避免本轮的加权目标坍缩，再进行训练。ESS 温度和短窗口可保留为候选，但其改善的是系数集中，不能当作精确换测度。

<a id="8-数据代码与复算"></a>

## 7. 数据、代码与复算

[结构化证据](data/state-weight-branches.json)保留全部 39 分支的来源级曲线、逐题 RKL、配对区间、ESS 截面、梯度范数和 optimizer 验收。`研究代码` (`ff7b2ecd0:examples/mirroropd/research/studies/learning_signal/off_policy/README.md`) 维护训练、权重、汇总与绘图实现；原始运行输出在 `runs/opd-prefix-study-20261123`，冻结源码在其 `source/`。正式主组为 `deterministic/`，补充为 `supplement/`、`sequence/`、`regularizer-confirm/`；中止的 `main/` 不参与结论。

Weighted teacher 的[结构化证据](data/weighted-teacher-branches.json)保留 24 个新分支及原 behavior KL 三分支对照；绘图由 `plot_weighted_teacher.py` (`ff7b2ecd0:examples/mirroropd/research/studies/learning_signal/off_policy/plot_weighted_teacher.py`) 生成。原始配置、算子核验、源码与 SwanLab 信息在 `runs/opd-prefix-study-20261123/weighted-teacher`，其中 `train/` 为正式结果，`smoke/` 仅用于短批验收。

本轮未保存每个分支的模型副本。原始 checkpoint、保存历史和恢复配置保持原位；三个可再生成的合并 model/Adam 文件在补测后清理，重跑训练需先执行包内 `branch_data` 恢复。

新报告图仅从长期保存的证据生成，无需 GPU：

```bash
OMP_NUM_THREADS=2 .venv-tim/bin/python \
  -m examples.mirroropd.research.studies.off_policy.plot_branch_report \
  --evidence examples/mirroropd/docs/experiments/reuse-budget/inner-bank/interventions/data/state-weight-branches.json \
  --output examples/mirroropd/docs/experiments/reuse-budget/inner-bank/interventions/figures
```

Weighted teacher 的结果、ESS、来源、成本和候选轨迹图由同一份证据生成：

```bash
OMP_NUM_THREADS=2 .venv-tim/bin/python \
  -m examples.mirroropd.research.studies.off_policy.plot_weighted_teacher \
  --evidence examples/mirroropd/docs/experiments/reuse-budget/inner-bank/interventions/data/weighted-teacher-branches.json \
  --output examples/mirroropd/docs/experiments/reuse-budget/inner-bank/interventions/figures
```

原始完整汇总与总览图使用包内 `analyze_branches`，具体入口见包 README。超参数端点扫描可用 `sweep_state_weights --scores runs/tim-aligned-lag-20261122 --output runs/opd-prefix-study-20261123/endpoint-sweep.json` 复算；扫描结果不替代真实更新结果。
