# Reuse、prefix IS 与 rollout 来源：11 月 27 日进展

本页汇总四组已有证据，图表按本次汇报冻结；三条长训练均已完成 480 次更新，来源截断实验仍为中途快照。RKL 越低越好，本文不将其等同于 benchmark accuracy。

## 1. 最低点需要多少次 reuse

后续统一重算与新增方法见[每 outer 最低点位置](../experiments/reuse-budget/inner-bank/within-outer/minimum-position/README.md)；本节保留 11 月 27 日冻结截面。

**结论：第一次反弹不等于本批数据已经用尽；历史 reuse16 后期的最低点仍常在第 9–11 次更新。reuse8 多次触及观察上限，不能据此断定 8 次就是最优。**

对 outer $o$，令 $R_{o,k}$ 为该批数据复用 $k$ 次后的固定 initial-bank Math RKL，定义

$$
k_o^*=\min\arg\min_{0\le k\le K}R_{o,k}.
$$

包含 inner0，即允许“不更新最好”；同值取最早最低点。它不同于“从 inner0 起连续下降的步数”。若最低点在 $K$，只知道观察窗口内的最佳点，窗口外是否更低未知。

![历史 reuse8 与 reuse16 最低点](figures/20261127-reuse-prefix/historical-minimum.png)

历史 reuse16 覆盖 80 outer／1280 updates；最低点均值从前 160 updates 的 14.9 降至后期约 9.5–10.3。reuse8 接 fork8 共 80 outer／640 updates，四个 160-update 阶段的最低点均值为 7.80、5.85、5.55、5.35。**两组分别使用 Math128 和 Math256 固定 bank，不能横比绝对 RKL，也不是受控的 reuse8/16 因果比较。**

![反弹后继续下降的路径示例](figures/20261127-reuse-prefix/historical-recovery.png)

历史 reuse16 有 76 个 outer 发生上升，其中 74 个后来曾回到首次上升前的 RKL 或更低；但仅 43 个在 outer 末仍恢复。因此“第一次 rebound 就砍半”会错过部分后续下降，反之也不能假设继续更新一定有益。

![三条新长训练的最低点位置](figures/20261127-reuse-prefix/long-minimum.png)

新 Qwen3 长训练的 initial bank 同样呈现前期接近 16、后期约 8–10 的趋势；teacher bank 波动更大。细线为逐 outer、粗线为过去 10 个完整 outer 的均值，三角形表示最低点落在 16 次观察上限；上下两排分别按 outer 和 outer 开始前累计 update 对齐。

## 2. Prefix IS：从 0 与 160 开始的短程消融

**结论：在固定一批数据复用 32 次的实验中，power25 和 rational3 在起点 160 均改善双 bank，优于不校正和 geometric 的末点；起点 0 不存在双 bank 一致的唯一赢家。**

令学生、实际生成行为、教师分别为 $p_\theta,\mu,q$。在生成轨迹的状态 $s_t$ 上，计算

$$
\ell_t=D_{\rm KL}(p_\theta(\cdot\mid s_t)\Vert q(\cdot\mid s_t)),\qquad
\omega_t=\exp\!\left[\sum_{j<t}\log\frac{p_\theta(y_j\mid s_j)}{\mu(y_j\mid s_j)}\right].
$$

当前动作已通过 full-vocab KL 求和，故 prefix 排除当前 token，空 prefix 为 1。实际训练按有效 response token 平均：$L=(\sum_{i,t}m_{i,t})^{-1}\sum_{i,t}m_{i,t}\operatorname{sg}[h(\omega_{i,t})]\ell_{i,t}$，$m$ 为 loss mask；所有权重停止梯度，不做 batch 权重归一化或 clipping。此处不是固定最大长度 $H$ 的归约。

| 策略             | 权重                                                       | 含义                                           |
| ---------------- | ---------------------------------------------------------- | ---------------------------------------------- |
| 不校正           | $h=1$                                                      | 沿行为 prefix 训练                             |
| Exact prefix IS  | $h=\omega$                                                 | 校正 prefix 访问分布；不包含访问分布本身的梯度 |
| Power            | $h=\omega^\alpha$，$\alpha=0.25,0.5,0.75$                  | 压缩密度比差异                                 |
| Rational         | $h=(1+\lambda)\omega/(1+\lambda\omega)$，$\lambda=1/3,1,3$ | 单调饱和，$h(1)=1$，不是质量归一化             |
| Geometric prefix | $h=\omega^{1/\max(t-1,1)}$                                 | 深 prefix 趋向较弱校正                         |
| VESPO prefix     | $h=\omega^c\exp[d(1-\omega)]$                              | 非单调核；扫描 $(c,d)=(2,3),(3,2),(2,1)$       |

Power 和 rational 分别可由双 KL 折中与测度惩罚解释：

$$
\min_Q(1-\alpha)\mathrm{KL}(Q\Vert\nu)+\alpha\mathrm{KL}(Q\Vert p)
\Rightarrow Q\propto\nu\omega^\alpha;
\qquad
\min_{b\ge0}\frac12\mathbb E_\nu\frac{(b-\omega)^2}{\omega}+\frac\lambda2\mathbb E_\nu b^2
\Rightarrow b=\frac{\omega}{1+\lambda\omega}.
$$

Rational 部署时再乘 $1+\lambda$。Power25 与 rational3 均有 $h'(1)=0.25$，但前者无上界，后者上界为 $4/3$；相同局部斜率不意味着尾部权重或训练结果相同。部署直接使用核，不估计 proposal 归一化常数。

![权重曲线与参数扫描，含不校正和 exact IS](figures/20261127-reuse-prefix/prefix-kernels.png)

![从 0 和 160 开始的双 bank RKL 变化](figures/20261127-reuse-prefix/prefix-heldout.png)

实际 setting：Qwen3-1.7B 学生、Qwen3-4B-Instruct-2507 教师，AdamW 学习率 $10^{-6}$，每 arm 新生成 64 条响应后固定复用 32 次；160 分支从公共 checkpoint 恢复原生 optimizer。横轴为本批 inner0–32，纵轴为相对**各 arm 自己的 inner0**的百分比。固定 initial256＋teacher64 每次评估；同 prompt 和 seed 不保证不同 arm 的响应完全相同。图展示 power/rational 三档及不校正、exact、geometric；VESPO 结果不挤入本图。

| 起点／方法     | Initial 末点变化 | Teacher 末点变化 |
| -------------- | ---------------: | ---------------: |
| 0／不校正      |          −14.49% |           −2.46% |
| 0／power25     |          −16.23% |          −14.78% |
| 0／rational3   |          −15.56% |          −15.66% |
| 160／不校正    |          +0.003% |           −1.10% |
| 160／power25   |           −1.82% |           −4.10% |
| 160／rational3 |           −1.90% |           −3.87% |

## 3. Power25、rational3 与未加权 reuse16 长训练

**结论：短程消融优势没有直接转化成 480-update 长程优势；power25 与未加权末点接近，rational3 的双 bank 末点均更高。**

三组从相同初始学生开始，fresh AdamW／scheduler、seed42、学习率 $10^{-6}$；每 outer 由 current student 新生成 64 条，reuse16，共 30 outer／480 次有效更新。生成温度 1、top-p=1，response 上限 7168；每次更新评估同一 initial256＋teacher64 bank。三组均 480 applied、0 skipped。权重与有效 token 归约同上；各分支会生成不同轨迹，只有一个训练 seed。

![三条长训练的完整双 bank 曲线](figures/20261127-reuse-prefix/long-rkl.png)

| 方法      | Initial RKL：0→480 | Teacher RKL：0→480 |
| --------- | -----------------: | -----------------: |
| Power25   |  0.387989→0.255553 |  0.405484→0.288448 |
| Rational3 |  0.387989→0.261518 |  0.405484→0.290843 |
| 不校正    |  0.387989→0.255826 |  0.405484→0.287593 |

图为每次更新原始读出，无平滑。Power25 的 initial 末点略低、未加权的 teacher 末点略低；不足以宣称统计显著的排名。RKL 沿用日志中 Math 任务的既有总体加权口径，不是仅 MATH500，也不是 accuracy。

## 4. 不同 rollout 来源的离线截断长度

**结论：teacher 来源在单侧规则下可保留很长，但双侧／绝对值累计会更早触发；这来自密度差的符号，不能解释成 teacher 轨迹无需截断或质量更高。Current 来源的保留长度随训练增长。**

各分支从 0 训练，未加权 full-vocab RKL、batch64、reuse16；目标 160 updates。Current 每 outer 由当时学生生成；teacher 和 initial 来源固定生成模型身份，但每 outer 重新生成响应。完整 rollout 用于训练，下面只是离线停止诊断，**训练没有真正截断**。

令 $\delta_j=\log q(y_j\mid s_j)-\log p_\theta(y_j\mid s_j)$，比较首次满足下列条件的位置：

$$
S_n=\sum_{j\le n}\delta_j<-a;\qquad |S_n|>a;\qquad A_n=\sum_{j\le n}|\delta_j|>a.
$$

保留触发 token；未触发时保留完整实际响应，因此均值受 EOS 和长度上限截尾。$A_n$ 不能称为 prefix log 密度比，也不是 KL 或 TV。这里的 teacher/current 比值不同于第二节的 current/behavior importance ratio。

![按 outer 对齐的来源停止长度](figures/20261127-reuse-prefix/source-stopping.png)

图中实线 $a=256$、虚线 $a=512$，统一只取新 rollout 的 inner0；冻结数据覆盖 current outer1–10、teacher outer1–8，initial 尚无完整数据。Current 历史 trace 用采样 behavior 代理该时刻学生，不能推断后续 inner；teacher 分支使用当时学生真实打分。阈值为探索性选择，尚未验证真实截断后的 accuracy 或墙钟收益。更多单来源图和定义见[来源停止长度实验](../experiments/rollout-policy/prefix-stopping/README.md)。

## 来源与复算

以上为既有本地日志和图的汇总，没有新增 GPU 实验。[来源哈希](data/20261127-reuse-prefix/sources.json)、[短程数值表](data/20261127-reuse-prefix/prefix-summary.csv)、[长程逐点数据](data/20261127-reuse-prefix/long-rkl.json)、[来源停止长度快照](data/20261127-reuse-prefix/source-stopping.json)随本页保存。汇总与补图脚本为`progress_reuse_report.py` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/progress_reuse_report.py`)；历史最低点、短程消融的原分析分别为`reuse_feasible.py` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/reuse_feasible.py`)、`analyze_prefix_sweeps.py` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/analyze_prefix_sweeps.py`)。
