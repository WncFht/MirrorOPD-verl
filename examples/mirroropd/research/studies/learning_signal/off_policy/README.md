# 离策略权重与 OPD 分支实验

本包区分三种测量：论文原始权重的离线回放、full-vocab OPD 的历史权重改造、真正执行 optimizer 的配对分支。实际配对结果见[状态权重干预报告](../../../../docs/experiments/reuse-budget/inner-bank/interventions/README.md)。既有机制解释归 [prefix 诊断](../../../../docs/experiments/reuse-budget/inner-bank/policy-drift/README.md)和 [TIM 报告](../../../../docs/infra/numerics/train-inference/README.md)；论文公式归[统一算法参考](../../../../docs/literature/learning-signal/TIM与离策略校正算法参考.md)。`plot_corrections.py` 仅画合成示意，不生成训练实测。

## 离线回放

`replay_weights` 读取已保存的 aligned checkpoint/rollout 动作分数，按 CTPO、MinPRO、GSPO、VESPO 原始公式计算权重与 score 系数。正负 advantage 分开假设，不生成 RL 训练效果结论。`sweep_state_weights` 扫描 prefix 指数、局部窗口、MinPRO 下界和 VESPO 形状；全程不使用 GPU。

```bash
OMP_NUM_THREADS=2 .venv-tim/bin/python \
  -m examples.mirroropd.research.studies.off_policy.replay_weights \
  --scores runs/tim-aligned-lag-20261122 --output runs/off-policy-replay/weights.json
```

主比较的 **21 种设置、39 个分支**，以及 weighted teacher 的 **24 个补测分支**，包括每种公式、超参数、梯度语义和 rollout 覆盖，统一维护在[报告的方法定义](../../../../docs/experiments/reuse-budget/inner-bank/interventions/README.md#6-方法定义与实现核验)。

## OPD 的实际接入含义

每个响应位置先计算完整词表的 $K_{it}=\mathrm{KL}(p_\theta(\cdot\mid h_{it})\Vert T(\cdot\mid h_{it}))$。研究分支将 detached 历史系数 $C_{it}$ 传给生产 `full_reverse_kl_result(..., row_weights=...)`，再按原始全批有效 token 数归约。系数不含当前 sampled action；这些方法是论文思想的 **OPD state-weight 改造**，不是原始 RL loss 的复现。

局部 KL 使用原生 full-vocab 分布 $p_\theta$，动作评分使用合法 token 分布 $\pi_\theta$。令 $\ell_{it}=\sum_{j<t}\log[\pi_\theta(a_{ij}\mid h_{ij})/\beta(a_{ij}\mid h_{ij})]$，$W_{it}=e^{\ell_{it}}$。`state_weights.py` 保持各回答独立扫描，统一在 CPU FP64 构造权重。

| 分支                                                | 历史系数及归一化                                                                                          |
| --------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `none`                                              | $C=1$，原 OPD                                                                                             |
| `prefix`                                            | $C=W$，原始严格 prefix IS 半梯度                                                                          |
| `prefix_sn`                                         | $C=W/\operatorname{mean}_{\rm tokens}W$                                                                   |
| `minpro_state`                                      | 历史最小 token ratio，空历史为 1；上界 5；全批均值归一化                                                  |
| `geometric_state`                                   | $\exp(\ell/\max(t-1,1))$；全批均值归一化                                                                  |
| `vespo_state2`                                      | $W^2e^{3(1-W)}$；全批均值归一化。无 RL advantage，固定使用一个形状                                        |
| `vespo_state1`                                      | $We^{1-W}$；全批均值归一化                                                                                |
| `window32` / `window128`                            | 最近 32 / 128 个历史动作的 ratio 乘积；全批均值归一化                                                     |
| `ess50` / `ess80`                                   | 选择共享 $\gamma\in[0,1]$，令 $C\propto W^\gamma$；全批均值归一化                                         |
| `prefix_full` / `prefix_full_sn`                    | 前两种 prefix 系数，另加入 prefix 分布求导产生的 future-cost score 项                                     |
| `behavior_kl0p1` / `behavior_kl1` / `behavior_kl10` | 原 OPD 加 $0.1 / 1 / 10$ 倍条件 $\mathrm{KL}(\pi_\theta\Vert\beta)$，使用冻结的生成时 learner hidden/head |

ESS controller 同时约束每条回答的平均系数及固定位置 32/128/512/1024/2048/4096/6144 的截面，位置至少有 16 条回答才进入控制。先扫描指数网格，再细化最大可行指数；每次实际记录选中的指数。它是有偏的方差控制，既不补齐未采到的历史，也不恢复精确 prefix 分布。

`ctpo_cost` 使用 $\max(W_{<t},e^{-0.025\sqrt{t-1}})K_t$ 的完整导数，不做 SN；下界触发时只保留局部 KL 梯度，不保留该位置的 prefix-score 项。

原始 CTPO 对累计 ratio 求导，而且 clipping 依赖 advantage 符号。Full-vocab OPD 没有一个可直接替代的 RL scalar advantage，因此不把“给 KL 乘累计权重”命名为 CTPO。`prefix_full` 单独验证一个明确目标：固定历史上 $\sum_t W_{<t}K_t$ 的完整导数。除了局部 $W_{<t}\nabla K_t$，还包含

$$
\sum_j\nabla\log\pi_\theta(a_j\mid h_j)\sum_{t>j}W_{<t}K_t.
$$

`prefix_objective.py` 使用生产投影、KL 与预计算 VJP，在回答内反向分块累积。SN 分母停止梯度，所以完整导数指未归一化目标的导数再乘固定尺度。`check_prefix_objective` 对 FP64 自动微分参考核验该项；`--cuda` 另核验实际有界工作区 VJP。

## Weighted teacher 配对补测

`mdpo_k{κ}_eta{η}` 调用生产 `full_vocab_objective_result`，例如 `mdpo_k0p5_eta0p5` 表示 κ=0.5、η=0.5。内层冻结起始 learner 的原生 full-vocab hidden/head，优化 MDPO objective / η，历史系数为 1。`anchor_kl1` 在相同原生支持集上优化 teacher KL + anchor KL，用于核对 κ=0、η=0.5 的等价关系；已有 `behavior_kl1` 的 reference 使用合法 token 支持，二者分开记录。

活动分支的 behavior KL 使用 `ConditionalSupport.compile` 在起点编译一次合法支持，随后调用 `conditional_reverse_kl_result`。连续合法前缀复用对齐的原生 head 视图；其他支持先选行，再补齐到最近的 128 倍数。补齐坐标在有限 residual 构造后屏蔽，不进入归一化，概率及梯度均为零。教师 KL、λ、原始 token 分母及参考冻结周期保持原定义。Heldout 使用 `score_rkl_rows` 的 value-only 路径，不再预计算 VJP；总和的浮点归约顺序可能有微小差别。旧运行的冻结源码与历史计时不改写；[布局诊断与修复验证](../../../../docs/infra/performance/full-vocab/operators.md#legal-vocab-layout)记录两种执行的成本。

`check_weighted_teacher` 对 κ=0/0.5/1、η=0.5/0.1 核验生产梯度与显式幂均值目标，并在 κ=0 时对照两个独立 KL。默认 CPU FP64；`--cuda` 检查实际 BF16 fused 算子。主实验仍记录原教师 RKL、条件 anchor KL、严格 prefix ESS、来源级 heldout 和 optimizer 进度，不能用 weighted-target objective 替代 teacher RKL。`plot_weighted_teacher` 从报告旁的 `weighted-teacher-branches.json` 生成三起点配对结果、prefix ESS、分来源、收益与成本和候选轨迹图。

## 配对更新与资源

`branch_data` 从历史八分片合并 FP32 model 和 Adam 一、二阶矩，按参数顺序和 shape 核对，检查 step 为 checkpoint × 16。原 checkpoint 不改写。训练使用 rollout 30/31/32，各 64 条完整回答；checkpoint 29/30/31 是三个独立起点，不是三个随机 seed。固定评估从 initial/teacher 两个库中，每个来源按 source ID 排序取 4 题，共 48 条完整回答。

`branch_campaign` 在八卡运行八个独立 GPU 副本，每个分支累积完整 64 条回答后才执行一次更新。FP32 master、BF16 forward、生产 aligned adapter、full-vocab fused KL、原 Adam 状态与超参数保留。它不复现原 FSDP 的梯度通信和 shuffle 求和次序；`none` 必须作为当前执行的基线。研究分支固定 deterministic backward，包括 FA2 的 deterministic 路径；短批通过不能代替完整长批的首步中性对照。

教师先由独立原生 BF16 forward 缓存 hidden 和 head，学生各分支共用；不会因学生 BI 配置改变教师目标。缓存和合并的模型/optimizer 是可再生执行资产，保存在 `runs/`。每个 inner 保存 ESS、平均权重、零支持、最大集中度和 optimizer 计数；0/4/8/16 评估固定 bank，保存来源级 token-mean 与 question-mean RKL。0/1/2/4/8/16 另保存逐动作评分，支持独立复算。

GPU 命令必须由 `hq submit --resource gpus/nvidia=8 --cpus 120 --pin taskset python -m gpu_guard run --log <实验目录>/worker.log -- <command>` 管理，安装与服务启动见`../cluster_tools/gpu_guard/README.md`（路径相对训练仓库根目录），启动前核对 guardian 存活；成功或失败均恢复用户指定的 `cluster_tools/gpu_occupy_old.sh` 八卡占用。`branch_campaign` 本身只管理自己的 worker，不管理或停止其他训练。不要把资源守护的失败记录当作已完成算法对比。

## 结果汇总

`analyze_branches` 只接收有 `complete.json` 的分支，检查连续更新、Adam 计数、零起点 TIM、相同初始 heldout，以及 detached 方法首步逐位一致。主比较的完整 16 步结果可这样复算：

```bash
OMP_NUM_THREADS=2 .venv-tim/bin/python \
  -m examples.mirroropd.research.studies.off_policy.analyze_branches \
  --runs runs/opd-prefix-study-20261123/deterministic \
  --output runs/opd-prefix-study-20261123/summary.json \
  --figures runs/opd-prefix-study-20261123/figures
```

额外分支可作为多个 `--runs` 路径传入。`--methods` 筛选画图和汇总的方法，并保留同起点 `none`；`--evidence` 输出用于正式报告的逐题与截面证据。`branch_campaign --parallel-outers` 可在最多八个 GPU worker 内并行不同起点，适合相同方法的确认实验。逐题差值按来源分层 bootstrap，表示这个固定面板内的题目差异；三个相关 checkpoint 不作为三个独立 seed。训练 RKL 的最后一个 update 记录对应**最后一次更新前**；heldout 和末次动作评分对应**所有更新后**。

`gspo_sequence`、`sequence_sn`、`vespo_sequence1/2` 另外比较完整保存回答的几何平均、归一化 sequence IS 和两种 VESPO 形状。它们把相同的回答级 detached 系数乘到所有条件 KL 上，依赖当前状态之后的动作；不是 prefix 测度的无偏恢复，也不包含原始 RL 的 advantage/clipping。`behavior_kl10` 将局部 behavior KL 的系数提高到 10，与 0.1/1 构成剂量对照。

`plot_branch_report` 从正式报告旁保存的 `state-weight-branches.json` 生成跨起点 RKL 对比、token/prefix ESS、分来源差异和目标诊断图。只需 CPU 与 matplotlib，不依赖临时合并的模型文件。复算命令见[报告的数据与代码](../../../../docs/experiments/reuse-budget/inner-bank/interventions/README.md#8-数据代码与复算)。

## Weighted-teacher 结果复算

以下命令从仓库根目录读取既有输出，只做分析和绘图：

```bash
.venv-tim/bin/python -m examples.mirroropd.research.studies.off_policy.analyze_branches \
  --runs runs/opd-prefix-study-20261123/weighted-teacher/train runs/opd-prefix-study-20261123/supplement runs/opd-prefix-study-20261123/regularizer-confirm \
  --methods anchor_kl1 behavior_kl1 mdpo_k0_eta0p5 mdpo_k0p5_eta0p5 mdpo_k1_eta0p5 mdpo_k0_eta0p1 mdpo_k0p5_eta0p1 mdpo_k1_eta0p1 \
  --output runs/opd-prefix-study-20261123/weighted-teacher/summary.json \
  --evidence examples/mirroropd/docs/experiments/reuse-budget/inner-bank/interventions/data/weighted-teacher-branches.json
.venv-tim/bin/python -m examples.mirroropd.research.studies.off_policy.plot_weighted_teacher \
  --evidence examples/mirroropd/docs/experiments/reuse-budget/inner-bank/interventions/data/weighted-teacher-branches.json \
  --output examples/mirroropd/docs/experiments/reuse-budget/inner-bank/interventions/figures
```
