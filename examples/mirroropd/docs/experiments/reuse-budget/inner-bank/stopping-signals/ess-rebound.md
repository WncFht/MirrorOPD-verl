# Prefix ESS 很低，是否预示后续 RKL rebound

已保存实验支持把 prefix ESS 当作训练侧的访问漂移警报，但尚未证明它比 inner 更新次数更能选择刷新时机。本报告将当前 ESS 与**未来**的 RKL 变化配对，避免将更新后的低 ESS 和同一区间的 rebound 混为提前预测。没有新增 GPU 训练，训练停止信号只来自原训练轨迹；held-out 读数仅作离线标签。

## ESS 口径对齐与 RL/OPD 下降曲线

### 两种公式：经验归一化 ESS 与二阶矩倒数

对同一个样本集合上的正权重 $w_1,\ldots,w_N$，本实验之前使用经验 Kish ESS。正文的比例为

$$
e_{\rm Kish}=\frac{\mathrm{ESS}}N
=\frac{(\sum_iw_i)^2}{N\sum_iw_i^2}
=\frac{\overline w^{\,2}}{\overline{w^2}}.
$$

等权时为 1，一条样本支配时接近 $1/N$；对所有权重同时乘常数不改变结果。这个量描述相对权重集中，不能直接读成独立 token 数或精确梯度有效样本数。未加权 OPD 的实际 loss 没有采用这些 IS 系数，因此这里是**假设做 IS 校正时的权重诊断**，不是说当前 loss 已经只使用剩余的几条历史。

[On the Origin and Evolution of Training-Inference Mismatch](https://arxiv.org/html/2610.40945v1#S6.SS1) 在 stale sampler 实验中，使用未截断单 token lag ratio $\rho_t=p_\theta(a_t\mid h_t)/p_{\theta_{\rm old}}(a_t\mid h_t)$，将 $1/\mathbb E_q\rho_t^2$ 称为 ESS 比例。它对应经验二阶矩倒数 $e_2=1/\overline{w^2}$，与 Kish 的关系为

$$
e_{\rm Kish}=\overline w^{\,2}e_2.
$$

若精确行为比率满足覆盖、总体均值为 1 且经验均值也接近 1，两者近似一致；它们不是有限样本下相同的公式。存在数值 TIM 时，lag 分母为旧 trainer，而采样来自实际引擎 $q$，总体均值也未必严格为 1。对当前长 prefix，长度筛选改变归一化，有限样本未覆盖重要尾部、自适应拟合也影响经验均值，因此不能直接使用二阶矩倒数作为有界 ESS。

例如 TIM 对齐 rollout32 的 inner16，4096-prefix 经验均值仅约 $7.08\times10^{-23}$，Kish ESS/N 为 3.34%；若套 $e_2$ 得到约 $6.65\times10^{42}$。这不是有效样本增加，而是该倒数不再能按 0–1 的 ESS 比例解释。单 token 情况的经验均值却接近 1：三批所有保存截面中，两个口径最大只差约 0.092 个百分点。

### 权重对象不同，样本单位也不同

| 对象            | 输入权重                                               | 本次 N 与平均方式                                     | 测量含义                        |
| --------------- | ------------------------------------------------------ | ----------------------------------------------------- | ------------------------------- |
| 单 token        | $r_{it}=p_k(a_{it}\mid h_{it})/p_0(a_{it}\mid h_{it})$ | 所有有效训练动作位置拼接，约 29.8–32.7 万；token-mean | 给定旧历史上的局部动作失配      |
| 固定长度 prefix | $W_{i,<h}=\exp\sum_{j<h}\log r_{ij}$                   | 每个 h 上每条仍存活回答一个权重；h=4096 时 N=41/37/42 | 到达该历史的相对访问漂移        |
| 完整 sequence   | $W_i=\exp\sum_{j<H_i}\log r_{ij}$                      | 64 条回答，每条一个权重，回答长度可变                 | 完整保存回答的 likelihood ratio |
| 变换后权重      | clip、tempering 或其他核作用后的系数                   | 必须另报样本集合与 reduction                          | 所选估计器的权重集中程度        |

Prefix 不包含当前位置动作，sequence 包含记录的全部回答动作。不能把单 token 的约三十万个相关位置、prefix 的四十条存活回答、以及 sequence 的 64 条回答当成同一批独立样本。对同一批轨迹同时报告多个 h，也不会增加独立 batch 数。

### 对照数据与实际配置

RL 取论文 Figure 4(b) 的**measured 紫色曲线**，从其[公开 SVG](https://arxiv.org/html/2610.40945v1/tim_range.svg)绝对路径及线性坐标轴重建 step1–25，未把灰色 Gaussian 预测当成实测，也没有原始逐 seed 日志。数值是绘图路径的近似还原，检查了 step11 首次低于 0.5 与正文一致。[本地源图](ess-alignment/rl-tim-range-source.svg)和 SHA 保留在产物中。

OPD 主图用 TIM 对齐的三个普通未加权 `none` 分支，而非混合不同加权算法：checkpoint29/30/31 → rollout30/31/32，64 条相同回答复用 16 次。生成时概率与 step0 同评分器概率逐位一致，因此此处 anchor 分母也是真实 behavior 分母。使用保存的 step0/1/2/4/8/16 逐动作评分重算 token、sequence 与 prefix，验证各 prefix 统计与原逐步日志一致，最大误差 $5.55\times10^{-16}$；prefix 曲线的其他 step 读取同一原始日志。

| 条件         | 论文 RL                                         | 本次 OPD                               |
| ------------ | ----------------------------------------------- | -------------------------------------- |
| 学生         | Qwen3-1.7B                                      | Qwen3-1.7B                             |
| 目标         | Countdown 奖励 RL，IS 校正基线                  | Qwen3-4B 教师的 full-vocab reverse KL  |
| 优化器       | SGD，无动量，LR $10^{-2}$                       | AdamW，LR $10^{-6}$，恢复原 moments    |
| 数据         | 每步 64 prompt × 8 新回答，sampler 权重保持旧版 | 64 prompt × 1 保存回答，重复训练同一批 |
| 最大回答长度 | 377 token                                       | 7168 token                             |
| 横轴         | trainer 更新次数／sampler 版本年龄              | 本批 inner 更新次数                    |

更新数可以展示各自设置下的下降过程，不能解释为匹配了更新距离、GPU 成本或数据量。SGD 与 AdamW 的学习率数值也不能直接折算速度。

![RL 与 OPD 的 ESS 口径对齐和下降曲线](ess-alignment/rl-vs-opd.png)

左图统一为论文的单 token $e_2$ 口径；RL 为论文 IS 基线曲线，未同步 sampler，**不是有刷新控制的 DLC 曲线**。右图在同一批 OPD 更新上，统一用 Kish 公式，只改变权重对象；纵轴为 log scale。OPD 线为三批比例各自计算后取均值，阴影是三批最小／最大值，不是置信区间。连线仅连接已保存评分截面，不推断未保存的 token 统计或未来阈值 crossing。

| 更新数 | RL token $e_2$，图上还原 | OPD token $e_2$，三批均值 | OPD 1024-prefix Kish | OPD 4096-prefix Kish |
| ------ | ------------------------ | ------------------------- | -------------------- | -------------------- |
| 4      | 96.21%                   | 99.78%                    | 22.87%               | 9.46%                |
| 8      | 84.27%                   | 98.90%                    | 7.40%                | 4.25%                |
| 16     | 6.27%                    | 94.99%                    | 3.04%                | 2.85%                |

论文 RL 的 token $e_2$ 在 step11 首次低于 50%，约 37.14%；OPD 在已观测的 16 步内没有触及 50%。但同一 OPD 的长 prefix 在早期就退化，两种现象可以同时成立：局部 ratio 变化较小，不妨碍上千个 ratio 的乘积高度集中。4096-prefix 只有 37–42 条存活回答时，下限约为 2.4%–2.7%，曲线已接近一条历史支配的地板。

此前未对齐 TIM 的原三批 probe 也重新计算了两种分母。Inner16 的 token Kish 三批均值约为 90.03%（同评分器 anchor）和 93.75%（真实 behavior），4096-prefix 分别为 3.28% 和 2.48%。这些与新分支是不同平台和历史，单独保存在数据中，不和主图拼成一个训练序列。

### 可复算产物与当前解释

`口径对齐脚本` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/ess_alignment.py`) 保存[定义、SHA 和全部统计](ess-alignment/summary.json)、[OPD 曲线 CSV](ess-alignment/opd-curves.csv)、[RL 图上数值 CSV](ess-alignment/rl-figure4b.csv)，以及可导出的 [PDF 图](ess-alignment/rl-vs-opd.pdf)。复算使用已经保存的源 SVG，无需重新联网：

```bash
python3 examples/mirroropd/research/studies/reuse_budget/ess_alignment.py
```

这些曲线说明，当前设置下 OPD 的单 token 漂移比这条 RL 基线慢，但 prefix 漂移很快。它们不能证明所有 OPD 都比 RL 稳定，也不能把论文 token ESS 的 50% 阈值移植成我们的 4096-prefix 阈值。即使 token ESS 很高，旧历史上的拟合和跨状态泛化仍可能变差；即使 prefix ESS 已很低，也未定位收益转折点。停止信号是否有效仍需当前 ESS 与后续 RKL 的配对检验，见以下结果。

## 原三批固定 16 诊断：先测 ESS，再看后续变化

使用[原 prefix 诊断](../policy-drift/README.md)的 update480→528 三个连续 outer，每批 64 条轨迹，保留原模型、AdamW LR1e-6、reuse16。逐 token 当前概率观测在 inner0/1/2/4/8/12/16，Math bank 在 0/4/8/12/16。主标签为 128 题固定 initial Math question-mean RKL，teacher Math 作为取舍读出，两者分别报告。

主信号用同一 FSDP 评分器的 $p_k/p_0$，排除真实行为分母中的大部分引擎差异；另保留实际行为分母作敏感性比较。对固定长度 $h$，严格 prefix 只累计当前位置之前的动作，使用仍有当前位置的 $N_h$ 条历史：

$$
\ell_{i,h}^{(k)}=\sum_{j<h}(\log p_k(a_{ij}\mid s_{ij})-\log p_0(a_{ij}\mid s_{ij})),
\qquad
\frac{\mathrm{ESS}_{k,h}}{N_h}
=\frac{(\sum_i e^{\ell_{i,h}^{(k)}})^2}{N_h\sum_i e^{2\ell_{i,h}^{(k)}}}.
$$

从原始逐 token 概率重新计算 128/512/1024/4096 四个长度、全部 21 个评分截面、两种分母，误差最大 $3.33\times10^{-16}$，存活数全部与原统计一致。ESS 为比例，5% 表示 ESS/N<0.05，不是绝对 ESS<5 条。

对 inner $k=0/4/8/12$，下一段标签是 $K_{k+4}-K_k$；剩余区间标签是 $K_{16}-K_k$，正值表示变差。考察 5%/10%/20% 阈值作为敏感性网格，没有从这些点选择已验证阈值。每个长度与 bank 只有 12 个重复检查点，真实训练单位仍只有三个连续 outer；不同长度、分母、bank 不增加独立样本数。

![同评分器 prefix ESS 与后续 RKL 回升](ess-analysis/ess-rebound.png)

上排为同评分器 ESS，虚线为 10%；下排为相对本批 inner0 的 Math RKL，越低越好，淡红区域表示接下来的 4 次更新使 initial Math 变差。不同面板纵轴范围不同。

### 一个支持信号，也有过早触发的反例

| Outer | inner8 的 4096-prefix ESS/N | 此后 8 次更新 initial Math 变化 | 此后 4 次更新 initial Math 变化 |
| ----- | --------------------------- | ------------------------------- | ------------------------------- |
| 1     | 2.65%（N=41）               | +0.000883                       | +0.000145                       |
| 2     | 3.86%（N=40）               | +0.001009                       | +0.000510                       |
| 3     | 4.65%（N=43）               | +0.000514                       | −0.000070                       |

三批 inner8 的长 prefix ESS 都低于 5%，接下来的 8 次更新都回升，符合待检验假设。但第三批接下来 4 步仍略有改善，低 ESS 没有准确定位转折点。

更早的反例：outer1/3 在 inner4 的 4096-prefix ESS 分别只有 5.79%/5.99%，随后 4 步 initial Math 仍改善 0.000295/0.001039。如果 10% 阈值在 inner4 就触发，会过早放弃仍有效的更新。Outer3 在 inner4 停止甚至比做满 16 差 0.000526。

### 混合检查点后确实有关系，但有 inner 混杂

| 信号条件              | 接下来 4 步 rebound | 未触发条件时 rebound |
| --------------------- | ------------------- | -------------------- |
| 4096-prefix ESS/N<5%  | 5/6                 | 1/6                  |
| 4096-prefix ESS/N<10% | 5/8                 | 1/4                  |
| 1024-prefix ESS/N<10% | 4/5                 | 2/7                  |

这是三个 outer 的重复检查点计数，不能读成独立样本估计的 83% 或 80% 泛化概率。随着 inner 增加，ESS 降低和 rebound 增多同时发生；仅按固定 inner 预测，0/4/8/12 处的下一段 rebound 分别为 1/3、0/3、2/3、3/3。需要检验同一 inner、不同 batch 下 ESS 是否仍有辨识力。

在这三批上，从 inner4/8/12 检查 4096-prefix ESS<5% 的规则，**全部首次在 inner8 停止**，因而与固定 8 完全相同。回放保留的 initial-bank 权重都优于 inner16，但不能证明信号带来额外收益。Teacher bank 在 outer2/3 的 inner8→16 仍改善 0.001797/0.001522，说明同一个低 ESS 不能决定不同 bank 的变化方向。

### 该怎么理解 ESS

低 ESS 表示这些旧历史的相对重要性权重集中，适合衡量状态访问漂移；它不是 teacher 拟合收益。对同 prompt 下真正分布的独立样本，理想大样本归一化 ESS 可联系 $E_\beta W^2$，而这里是不同 prompt 混合、存活筛选后的有限经验值，不能直接把上述百分数当作总体散度或有效梯度样本数。

长 prefix 只剩约 1–2 条有效轨迹时，ESS 接近 $1/N$ 的下限，进一步更新很难再区分风险。128/512/1024 等较短 prefix 可能保留更多动态范围；本报告同时展示多个长度，不按结果挑选“最优长度”。原实验第一批的实际行为分母在 inner0 的 4096-prefix ESS 已只有约 6.48%，所以该分母的低 ESS 包含 TIM，不能全部归因于 reuse。

## TIM 对齐分支：固定 inner 以后，低 ESS 没有稳定区分回升

[状态权重与 weighted-teacher 实验](../interventions/README.md)提供另一个面板：checkpoint29/30/31 分别对应 rollout30/31/32；TIM 对齐，64 条训练历史，Adam 恢复，每分支 16 次更新。去除重复的 none 和 behavior 对照，得到 60 个独特的起点×方法组合，但**仍只有三个 rollout 批次**。每步 0–16 都有 ESS，held-out 只在 0/4/8/16；每 bank 为六来源各 4 题，共 24 题，指标是六来源 question-mean 等权平均。它不等同于上节 128 题 Math，不合并均值或样本数。

这里使用原始严格 prefix 的 current/initial 评分比，逐 token 已经验证初始评分与真实行为一致；变换后的实际训练权重 ESS、单 token ESS 均单独保存，不能代替 raw prefix ESS。4096 位置的 N 依 rollout 为 41/37/42。只用 step8 的 ESS 预测后 8 步，便可固定 inner，避免把更新次数本身当成 ESS 贡献。

| step8 的 4096-prefix ESS/N | 后 8 步 initial 面板回升 | 后 8 步未回升 |
| -------------------------- | ------------------------ | ------------- |
| <5%                        | 11                       | 10            |
| ≥5%                        | 20                       | 19            |

描述性回升比例为 52.4% 和 51.3%，几乎相同；10% 阈值也是 28/54 对 3/6。跨方法 Pearson 为−0.128。训练方法同时改变目标、方向与漂移，所以这些是敏感性和反例检查，不是已去混杂的预测评估，也不使用按 60 个独立样本计算的显著性。

### 普通未加权 OPD 的三个配对样本

| Rollout | step8 的 4096-prefix ESS/N | initial 面板 8→16 变化 |
| ------- | -------------------------- | ---------------------- |
| 30      | 7.22%                      | −0.000118              |
| 31      | 3.02%                      | +0.001362              |
| 32      | 2.50%                      | −0.000046              |

Rollout32 的 ESS 比 31 更低，后续 initial 面板却没有回升。样本很少，−0.000046 的幅度也小；这个结果已足以提醒不能将低 ESS 当作确定停止条件，尚不足以估计普通 OPD 下的回升概率。

另有同起点、几乎相同 ESS 却相反结果的例子：rollout31，step8 的 CTPO 分支 raw ESS 为 5.38556%，后 8 步 initial 面板改善 0.001080；ESS80 分支 raw ESS 为 5.38628%，却变差 0.000539。二者使用相同 bank，后续训练方法不同。这个例子说明 ESS 不决定更新方向；它不是在同一个 OPD 算法内否定 ESS 的所有预测价值。

`分支分析脚本` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/ess_branch_rebound.py`) 读取各分支原始 metrics 并保存 SHA，[分支统计](ess-analysis/ess-branches.json)包含按起点、方法族、长度、bank 和预测窗口拆分的结果，[分支配对 CSV](ess-analysis/ess-branches.csv)保留 1440 行交叉视图。1440 行是重复读取相同分支的多个视图，不增加独立训练样本。

## 证据、复算与下一步

`分析脚本` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/ess_rebound.py`) 校验历史输入 SHA、从逐 token 数据复算 ESS 并生成图；[统计 JSON](ess-analysis/ess-rebound.json)保存输入 hash、全部截面、阈值网格和停止敏感性，[配对 CSV](ess-analysis/ess-rebound-pairs.csv)保留当前 ESS 与后续标签。运行：

```bash
python3 examples/mirroropd/research/studies/reuse_budget/ess_rebound.py
```

当前结果足以支持测量 ESS，但不足以冻结停止阈值。下一轮有判别力的训练实验应保持原 OPD 和固定 16 诊断路径，在更多新 batch 保存 inner4/8/12 的训练概率，并在少量固定读出点离线检验后续 rebound；在线控制最终只读取 ESS。分析应在相同 inner 内比较低 ESS 和较高 ESS 的 batch，并与固定 8/12 停止匹配预算，避免把训练阶段或 inner 时钟当作 ESS 的预测收益。若低 ESS 在所有 batch 都很早饱和，则应选更短 prefix 或承认该量不足以动态分配 reuse。
