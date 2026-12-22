# 固定刷新对照与动态 reuse 方案

本页分开维护已执行的固定刷新协议与尚未验证的动态停止设计。后续已完成 checkpoint 的任务准确率评测仍未齐全，不能把固定 bank RKL 当成生成准确率。

- [固定刷新实验与完成状态](#固定刷新实验与完成状态)：共同 checkpoint 分支、256/64 面板和单批 reuse128。
- [动态方案的研究依据](#研究问题与证据起点)：相关方法、历史信号回放和实现边界。
- [待验证的实验设计](#推荐实验顺序)：训练侧控制优先，开发面板规则作为独立候选。

## 固定刷新实验与完成状态

截至 2026-11-28，只读本地 `metrics.jsonl` 核验以下已应用更新；[逐文件哈希与计数](data/reuse-comparison-status.json)保留来源。旧 `campaign-status.json` 仍停在 reuse2，不能据此判断实时进度。此表说明更新完成，不代替完整准确率或同预算效果分析。

| 实验                      | 已应用更新 | 绝对范围                  | 证据范围                                                               |
| ------------------------- | ---------: | ------------------------- | ---------------------------------------------------------------------- |
| reuse8 主干               |        480 | 1–480                     | 完成主干训练                                                           |
| fork8                     |        160 | 481–640                   | 共同 checkpoint 的 reuse8 对照                                         |
| reuse2                    |        160 | 481–640                   | 共同 checkpoint 的 reuse2 对照                                         |
| online 续训               |        160 | 481–640                   | 输出在独立委派 run，本地日志已落盘                                     |
| long0 / long160 / long480 |     各 128 | 1–128 / 161–288 / 481–608 | 各为一批 64 条轨迹，不是 128 个 batch                                  |
| 原计划 reuse16 续训       | 未核验完成 | —                         | 原 campaign 的 reuse16 目录未见 metrics；不能拿其他 from0 reuse16 代替 |

### 固定刷新比较范围

本轮先比较固定刷新频率，不引入自适应停止或新的 IS/KL 正则。Online 定义为 reuse1：每次成功更新后，同步当前学生，再取下一批 prompt 重新生成；仍是 batch64 更新，不是逐条回答做一次更新。实际采用共同 checkpoint 续训对照，目录为 `runs/reuse-compare-20261124`；下文动态停止仍是拟议方案。

### 固定 256/64 评测协议

设计为 reuse8 主干训练到绝对 update480，再从同一完整 checkpoint 启动 fork8（reuse8 对照）、reuse2、online、reuse16，各新增 160 次成功更新，目标终点均为绝对 update640；实际完成情况见上表。分支配置恢复同一 model、optimizer/scheduler、RNG、dataloader 和更新计数，只改变 reuse 与分支预算。使用 8 张 H800、batch64、shuffle seed42、TIM 对齐的 vLLM 0.28/BF16 路径。训练题经规范化去重后为 16,919 道，与 heldout 无交集。模型、AdamW LR1e-6、生成预算和 full-vocab RKL 训练目标沿用下文共同条件；评测缩减沿用已冻结的 256/64 题单；分支实验只改变轨迹刷新频率，不加入新的损失项。Model、optimizer、extra/RNG 与 dataloader 在每 160 次更新的完整 outer 边界保存，每组只保留最近两份完整 checkpoint。

启动时 heldout 是 886 题、initial/teacher 各一条固定回答，共 1,772 条轨迹；续训改为 initial 256 题、teacher 64 题，每次成功更新后均评分，未增加周期性全量评测。Initial 是初始学生回答，不是当前学生重新生成的回答；teacher 是相同教师保存的回答，作为辅助参照，两套分别报告。

| 来源     | 原题数 | Initial | Teacher |
| -------- | -----: | ------: | ------: |
| MATH-500 |    500 |     128 |      32 |
| DAPO     |    256 |      64 |      16 |
| AMC23    |     40 |      16 |       4 |
| AIME24   |     30 |      16 |       4 |
| AIME25   |     30 |      16 |       4 |
| AIME26   |     30 |      16 |       4 |
| 合计     |    886 |     256 |      64 |

按表中来源顺序，对每个来源的稳定 `source_id` 排序，再用 `numpy.default_rng(42)` 顺序打乱；前指定数量进入 initial，其前四分之一进入 teacher。Teacher 题目是 initial 的子集，但沿用各自原 bank 的回答，不重新生成。主干与所有分支共享同一份 `shared/heldout-256-64.json`，题单不随 inner、模型指标或训练臂变化。[冻结题单及 update0 基线](data/reuse-compare-heldout-256-64.json)保存完整选择，后续可由现有 bootstrap 复算。

每题先将 full-vocab reverse KL 按有效回答 token 平均，再求来源内题目均值。总指标按原 886 题来源比例加权：$K_b=\sum_s(N_s/886)\overline K_{b,s}$，其中 $N_s$ 是表中原题数，$b$ 分别为 initial 或 teacher。这样缩减配额不会改变总体目标。缩减样本的直接均值另存为 `sample_question_mean`；主指标为 `eval/rkl_256_64/{bank}/all/question_mean`。来源曲线仍为各自题目均值；teacher 每个小来源只有 4 题，适合作辅助诊断，不解释细微回升。

Reuse8 在 update160 的完整恢复点切换，恢复 model、optimizer、RNG、dataloader 和更新计数；切换前的 full-panel 配置、评测事件与旧 SwanLab run 保留。已有逐题结果按新名单离线重算，放在 `shared/heldout-256-64-history.jsonl`，与后续相同口径曲线连接；这不是重新训练，也不把旧全量均值直接接到新均值上。所有续训分支从共同 update480 开始使用 256/64，并在开始更新前评分一次。切换状态在 `panel-switch.json`，实际恢复点以提交的 checkpoint 为准。

新 [SwanLab 项目](https://swanlab.cn/@wnc/MirrorOPD-reuse-compare-20261124)承接主干、四个续训分支及独立标记的离线历史参考；[旧 reuse8 run](https://swanlab.cn/@wnc/MirrorOPD-verl/runs/qt1z9vhk)保留全量面板阶段。Resolved config 与每组 `setting.json` 保存实际训练设置，新评测事件在各组 `evaluation-256-64/`。

配额比较使用固定子集的 1,000 次离线抽样。Update72–96 的最近三个完整 outer 上，initial 推荐配额的单步变化绝对误差第 95 百分位约 0.000311；全量变化绝对值至少 0.0001 时，方向一致率约 97.4%。Teacher64 对应误差约 0.000755、方向一致率约 88.1%。这些是相对原 886 题面板的抽样敏感性，不是训练 seed 的置信区间，也未验证其他训练臂的排名稳定性。按回答 token 估算，新面板约保留 16% 的原评分 token，当时估计单次约 15 秒；切换前实测全量约 53.5 秒。15 秒仍是历史预测，本页未新增聚合后续面板实测计时，不能用它推断当前吞吐或 ETA。

实现入口：`固定题单与历史重算` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/reuse_panel.py`)、`安全切换` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/reuse_panel_switch.py`)、`训练与逐 inner 读出` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/reuse_compare.py`)。

### 共同 checkpoint 的续训设计

```mermaid
flowchart LR
    A[Reuse8 update160] --> B[Reuse8 update480]
    B --> C[Fork8: reuse8]
    B --> D[Reuse2]
    B --> E[Online: reuse1]
    B --> F[Reuse16]
    C --> G[各新增160更新 / 终点640]
    D --> G
    E --> G
    F --> G
```

480 是预先固定的分支点，不根据后续 heldout 最低点选取。主干现已产生共同 update480 恢复点，fork8、reuse2 和委派的 online 续训已完成各自 160 次更新。原设计为同一八卡预约顺序执行；后续插入单批诊断并委派 online，因此该原顺序不能作为实时队列。

| 分支       | Reuse | 新增更新 | 新 rollout 批数 | 新生成回答数 |
| ---------- | ----: | -------: | --------------: | -----------: |
| Fork8 对照 |     8 |      160 |              20 |        1,280 |
| Reuse2     |     2 |      160 |              80 |        5,120 |
| Online     |     1 |      160 |             160 |       10,240 |
| Reuse16    |    16 |      160 |              10 |          640 |

各分支从同一 sampler 位置继续，首批 prompt 相同，之后随 rollout 批数推进。主干已消耗 60 个 batch；online 分支终点为累计 220 个 batch，未超过去重训练池每 epoch 的 264 个完整 batch。等更新比较同时改变新增轨迹数；效果分析需同时报告新增更新、生成 token 和墙钟，回答的是训练后段切换 reuse 的效果。

总预算由原先四组各 800、共 3,200 更新，改为主干 480 加四组各 160、共 1,120 更新；这是当时的设计总量，不代表当前剩余队列。不同 reuse 的生成成本不同，墙钟节省以实测 ETA 为准。

共同 checkpoint 固定保留，通过硬链接共享 model、optimizer、RNG 与 sampler 实体；每个分支独立写入预算和 reuse 控制元数据，不改动原恢复点，也不复制四份大权重。每臂每新增 160 更新保存完整终点，滚动保留最近两份；主干 update480 的共享入口保持可用。恢复仍通过现有严格预算校验。分支来源、绝对计数与新增计数分别写入 `fork-plan.json`、`setting.json` 和 `step/branch_update`。

实现：`分支配置与 checkpoint 入口` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/reuse_forks.py`)。SwanLab 的 optimizer 横轴保持绝对 update480–640，分支新增更新为 0–160。监控按分支起点计算 outer 内回升，并继续报告 ETA、两套 bank 覆盖和实际记录的 ESS；未记录 ESS 时明确注明。

### 三个阶段的单批 reuse128

[完整三起点结果与图](single-batch.md)已从原日志重算，补齐旧 runs 摘要缺少的 long480；下文保留实际采集协议。

long0、long160、long480 均已完成各自 128 次实际更新；原计划在 fork8 后插入，后续执行状态按上表和原日志核对。三个起点为初始学生、主干 update160 和 update480；各执行一次 batch64 rollout，再冻结该批回答与 teacher 分布，连续更新 128 次。每步评测现有 initial256、teacher64，包含更新前 inner0，共 129 个状态。SwanLab 沿用当前项目，实验名为 `math-reuse128-from{origin}-20261125`。

三组使用相同 64 道训练题：从现有训练 parquet 按 `pandas.sample(n=64, random_state=42)` 一次抽取，保存题单及原始行号；不按训练结果挑题。各起点独立生成自己的回答，因此保持起始 on-policy；不要求不同模型产生相同回答。Sampler 在此研究中明确重置到共同题单；initial 使用新建 AdamW，160 和 480 恢复各自 model、optimizer、scheduler、RNG，原始 checkpoint 不修改。

其余沿用当前 full-vocab RKL、kappa0、eta1、AdamW LR1e-6 constant、batch64、temperature1、top-p1、原长度和终止规则、TIM 对齐八卡路径。预算终点分别 128、288、608；评估和保存预算均设为对应绝对终点，避免绝对计数边界将 128 次复用拆成多批。逐 inner 回调独立评分，不依赖 outer-level evaluation budget；检查有效训练题数恰好 64、所有 128 次更新属于同一个 rollout batch。本研究不依据 heldout 早停、回滚或改变 reuse，不新增 IS/KL 修正。

只保存最终完整 model、optimizer、RNG 和数据状态；逐步标量、逐题 RKL 与配置持久保留。若中途失败，优先从原阶段起点重跑整批，不把中间参数配上新生成回答当作原批恢复。三个大起点通过硬链接共享已有文件，无需复制多份。

主分析是 initial 的 `K(inner)-K(0)`、相对截至当前最低点的回升，以及预先固定 0–8、8–16、16–32、32–64、64–128 区间变化；同时报告上涨步数、最长连续上涨区间、最低点位置、teacher 和来源曲线。单批实验解释这 64 题的机制，不能据此声称所有 batch 后期都单调上涨。额外同权重重复评分暂不接入，极小逐步变化不解释为可靠方向。

实现：`长复用配置与读出` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/reuse_long.py`)、`队列交接代码` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/reuse_handoff.py`)。历史预约、交接与清理凭据留在运行目录，不作为实验设置或当前排队顺序。

### 历史 fixed16 的设置与结果

直接参考是 [fixed16 逐 inner 原配置](../../../../../research-evidence/reuse-and-optimizers/fixed16-inner-bank-20261116/configs/reuse-fixed16-shuffle-innerbank-s42.yaml)，不是每 outer 才评估的 [50-outer 主训练](../../../../infra/numerics/train-inference/training-heldout.md)。历史配置为 Qwen3-1.7B student、Qwen3-4B-Instruct-2507 teacher，数学训练池 16,954 行、16,952 个唯一文本；batch64、每题一条回答、shuffle seed42；每批轨迹固定复用 16 次。AdamW LR1e-6、constant、无 warmup、betas=(0.9,0.999)、eps1e-8、WD0.01、clip norm1。生成 temperature1、top-p1、top-k=-1，关闭 thinking；prompt cap4096、response cap7168，原生 EOS 与原重复检测规则。目标为 token-mean full-vocab reverse KL，kappa0、eta1，无 task reward、PG 或额外状态权重。

历史执行为 4GPU FSDP2 shared-sync、FP32 model/master 与 BF16 混合计算、teacher BF16、precompute_fused；它早于 TIM 对齐。完整日志覆盖 80 outer、1280 次更新、1281 个固定 bank 状态。面板是 Math128、Code64、IF64、独立 development Math32，共 288 题，每题 initial-student/teacher 两条冻结回答，共 576 条轨迹；主分析使用 initial Math128，不把 development Math 混入。

以下端点直接读取[完整原日志](../../../../../research-evidence/reuse-and-optimizers/fixed16-inner-bank-20261116/training/reuse-fixed16-shuffle-innerbank-s42/metrics.jsonl)，为固定回答上的 question-mean teacher RKL：

| 面板    | Initial bank：update0 → 1280 | Teacher bank：update0 → 1280 |
| ------- | ---------------------------: | ---------------------------: |
| Math128 |          0.411698 → 0.238315 |          0.422309 → 0.266684 |
| Code64  |          0.935817 → 0.931454 |          1.129593 → 1.445726 |
| IF64    |          1.453039 → 1.417068 |          1.287083 → 1.334875 |

数学改善明显，但 teacher Code/IF 变差，不能用 Math 曲线代表所有域。完整轨迹的最后 45 个 outer 中，41 批后 8 次更新使 initial Math RKL 变差，平均增加 0.000668，批内最低点位置中位数为 inner10；见[完整轨迹分析](../within-outer/trends.md)。这提供减少 reuse 的动机，还不是真实 fixed8 训练优于 fixed16 的结果。

### 已被替代的 from0 计划

原先四组各 800 更新、完整 886×2 面板的设计及预算推导保留于[历史计划](../archive/fixed-refresh-from-zero-plan.md)。本页实际续训协议使用固定 initial256＋teacher64，不把旧计划预算计入已完成更新。

## 研究问题与证据起点

动态 reuse 的目标是在同一批固定轨迹的外部收益耗尽时结束更新，把后续计算交给新 rollout。当前优先研究只使用 training 信息的控制：镜像子问题残差、实际更新的下降效率与行为/anchor 漂移；完整定义、恒等式和已保存训练信号的局限见[Reuse 与镜像残差](../../../../theory/mirror-descent/reuse-residuals.md)。Held-out RKL 仅保留为离线验证读数，不进入在线停止决定。下文开发面板驱动的 D-dev 及其回放保留为此前候选，未实施；本文没有启动训练或更改生产配置。

[原实验报告](../within-outer/census.md)维护历史设置和完整证据：Qwen3-1.7B 向 Qwen3-4B-Instruct-2507 做 full-vocab OPD，batch64、AdamW LR1e-6、reuse16。在 update560 冻结截面的 22 个平台 outer 中，后 8 步有 15 批使 initial Math RKL 变差，最低位置中位数 10.5；早期 13 批的最低位置中位数为 16。减少后期 reuse 具有实测动机，统一从头使用更少 reuse 仍需独立比较。

旧训练在固定 prefix 上重算完整词表条件梯度，不能由“条件梯度精确”推出跨状态收益单调。减少 reuse 同时改变更新次数、新增轨迹量、行为策略与当前策略的距离，以及 Adam 状态演化。实际动态分支会进入新的参数轨迹，无法用原固定 16 路径上的事后最低值替代结果。

[完整 1280 更新的趋势与预算分析](../within-outer/trends.md)扩展了后 45 个 outer：41/45 批后 8 步变差、45/45 批 inner12 优于 inner16，但逐批回吐仍有 23 次加重、21 次减轻。该扩展支持增加 F12 与预定 16→12 对照，并把后期控制检查重点放在 inner8–12；下文 4–16 为原先提出的通用候选，尚非验证后的参数。预算主轴采用同硬件 GPU-hours；原日志约 69% 的 outer 时间属于逐 inner 诊断，不能将其直接视为无诊断训练成本。

## 相关方法与可迁移部分

| 来源                                    | 已核实的方法关系                                                                          | 对本实验的用途与区别                                                                              |
| --------------------------------------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| PPO，Schulman 等，2017[^ppo]            | 对一批行为数据做多轮优化，使用概率比 clipping 或 KL 惩罚约束更新                          | 提供批内复用与信赖域背景；原始 RL 目标与 full-vocab 条件蒸馏不同                                  |
| Spinning Up PPO 实现文档[^spinningup]   | 根据估计的新旧策略 KL 提前停止本批 policy 优化                                            | 是 KL 早停的直接实现参照；阈值衡量漂移，不能直接判断 held-out teacher RKL 的符号                  |
| ESPO，Sun 等，2022[^espo]               | 去掉 ratio clipping，通过新旧策略 ratio 偏移决定何时停止本批后续 optimization epochs      | 动态控制本批复用已有直接先例；不能将“超过漂移阈值即早停”本身作为新方法贡献                        |
| GePPO，Queeney 等，2021[^geppo]         | 将策略改善下界及信赖域思想扩展到近期多个行为策略的数据，并使用自适应学习率                | 提供复用与策略滞后的理论背景；其跨批复用、权重和学习率调整与本提案的批内早停不同                  |
| TRPO，Schulman 等，2015[^trpo]          | 从状态访问分布差异建立策略改善界，实用算法使用平均 old/new KL 约束更新                    | 说明行为与当前策略距离的控制动机；其 RL 性能界不保证固定 bank 的 teacher RKL 下降                 |
| GKD，Agarwal 等，2023/ICLR2024[^gkd]    | 在学生生成的序列上优化教师与学生的广义散度，使用 on-policy 样本缓解训练与生成状态分布差异 | 支持学生状态覆盖与刷新动机；没有验证本地 reuse16 后半段回吐的成因或最优刷新频率                   |
| AR3PO，Zhang 等，2025/2026 修订[^ar3po] | 分阶段生成，首次正确后停止额外回答采样；必要时复用历史正确回答形成 group advantage        | 自适应对象是每题 rollout 数量，复用对象是历史回答；依赖可验证 reward，与纯 OPD 的优化次数调度不同 |

ESPO 使用的可观测量是行为状态和动作上的 ratio deviation。令行为策略为 $\beta$，当前学生为 $p_\theta$，则候选辅助量为

$$
D_{\mathrm{ratio}}(\theta,\beta)=\frac{1}{N}\sum_{i=1}^{N}\left|\frac{p_\theta(a_i\mid s_i)}{\beta(a_i\mid s_i)}-1\right|.
$$

该统计依赖所选动作和状态，不能等同于完整 prefix 访问分布的距离。KL 早停可另测同一状态上的 $D_{\mathrm{KL}}(\beta(\cdot\mid s)\Vert p_\theta(\cdot\mid s))$；实现应记录方向、合法词表、聚合方式及数值评分器。保存完整行为分布比保存 sampled-token 概率成本更高，应先量化观测代价。

本地[平台 prefix 诊断](../policy-drift/README.md)和[TIM 对齐后的分支实验](../interventions/README.md)已经看到长 prefix ESS 迅速下降。4096-token 处 ESS 只有少数有效轨迹时，直接用固定 ESS 阈值可能很早就触发，且阈值还受回答存活集合和评分数值差异影响。Token ratio、条件 KL、prefix ESS 分别描述不同对象，不能用其中一项替代 held-out 收益读数。

## 历史开发信号回放与直接试跑候选

原日志的 32 题`public_initial/dataset/development_math`在 update0–1280 均有固定 bank 读数，可以先在原轨迹上验证候选控制逻辑。`信号回放脚本` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/reuse_signal_replay.py`) 读取完整原日志并校验 SHA256，[完整回放结果](../stopping-signals/data/signal-replay.json)保存逐 outer 停止位置和汇总。本节为当前优先的直接试跑候选；后文 4–16、每 4 步检查的协议保留为此前较通用设计，尚未实施。

信号定义为固定 initial-student 开发回答上的 question-mean 原教师 RKL，相邻检查差值为 $\Delta_k=K_{\rm dev}(\theta_k)-K_{\rm dev}(\theta_{k_{\rm prev}})$。先在 inner4 评分，在 inner8 首次决定；随后检查 10/12/14，最多 16。回放用透明的 $\epsilon=0$ 示意规则：首次 $\Delta_k>0$ 便停止，保留当前参数，不回滚，下一批重新开始 8–16 的选择。实际试跑前应重复同权重评分校准数值噪声并冻结 $\epsilon\ge0$；32 题的抽样不确定性不能由数值噪声阈值消除。此规则没有新增“只能减少 reuse”的跨批约束，每个新 batch 都允许重新用到 16。

| 原轨迹阶段    | 批数 | 回放平均 reuse | 停止状态优于/差于 inner16 | 主 bank 平均变化 vs16 | 固定 inner12 变化 vs16 |
| ------------- | ---- | -------------- | ------------------------- | --------------------- | ---------------------- |
| 起点 0–192    | 13   | 15.08          | 2/2，其余 9 批相同        | −0.000027             | +0.004089              |
| 起点 208–544  | 22   | 12.09          | 18/2，其余2批相同         | −0.000391             | −0.000440              |
| 起点 560–1264 | 45   | 11.33          | 43/1，其余1批相同         | −0.000655             | −0.000656              |

该信号能够在这条历史轨迹上保留早期较多更新、后期减少更新，值得试跑。后段的主 bank 收益却与固定 12 几乎相同，不能据此宣称逐批控制优于简单调度。回放没有执行新的 rollout、没有改变后续 Adam/参数轨迹、没有计入控制评分成本，因此不是真实动态训练结果。

信号的支持程度也有明确边界：同批 training loss 下降与终点回吐的相关在旧平台 22 批是 +0.594，新增 45 批仅 +0.016，前段关系没有稳定外推。开发面板与主 bank 在新增后段 inner8→12 的变化方向只在 23/45 批相同，Pearson 仅 +0.057；这 32 题不能当作可靠预测每批主 bank 转折点的代理。它可以作为明确的开发目标来调度，再在独立测试上验证收益。扩大到 64 题、改变分块或增加确认次数均是待比较的开发选择，不应反复用同一历史主 bank 挑选规则后再宣称无偏测试。

直接探索可以先运行这一 D-dev 方案并与原 F16 日志画历史参考曲线。若新 run 改用 TIM 对齐路径，历史 F16 同时存在执行条件差异；正式归因至少需要同执行路径、同预算的 F16 参照。等更新数曲线可直接对照，旧日志约 69% 的 outer 时间属于诊断，等 GPU-hours 比较必须分别记账公共诊断与控制必需评分。不能把旧日志扣时残差当作新生产训练的精确速度。

## 历史日志与当前可恢复性

完整[原日志](../../../../../research-evidence/reuse-and-optimizers/fixed16-inner-bank-20261116/training/reuse-fixed16-shuffle-innerbank-s42/metrics.jsonl)在本机实存，约 40.9 MB，覆盖 1280 次成功更新与 1281 个 bank 状态；[原配置](../../../../../research-evidence/reuse-and-optimizers/fixed16-inner-bank-20261116/configs/reuse-fixed16-shuffle-innerbank-s42.yaml)和[评估 manifest](../../../../../research-evidence/reuse-and-optimizers/fixed16-inner-bank-20261116/training/reuse-fixed16-shuffle-innerbank-s42/evaluation/manifest.json)也保留。Manifest 中的 32 题 development Math 与 128 题 Math 面板 ID 不交，原日志中两类 bank 的开发题全部 valid。旧 bootstrap 及开发题输入路径当前本机不存在，未重新核验开发题文本与 train 的交集，实际新训练仍须核对控制输入。

以下是该历史证据整理时的恢复实体核查，不涉及后来 reuse8 campaign 的 checkpoint。日志保留不等于恢复文件保留：当时本地 runtime 及 final-model 归档只见控制 JSON、HF 配置/tokenizer/index 等元数据，未见模型权重、optimizer 或 extra/RNG 实体分片；当时的导出审计记录证明曾导出并通过 reload，但不证明这些实体当前仍在。原配置指向的旧 runtime 本机不存在，远端状态未核查。因此下文恢复平台 checkpoint 的方案以重新找到完整恢复实体为前提；当前可确定的是从头新 run 可使用历史曲线作参考，不能承诺直接精确续训旧 checkpoint。

## 已有控制器与新方案的实现差别

当前[reuse 控制器](../../../../../../../verl/trainer/ppo/v1/reuse.py)已支持`fixed`和`adaptive`两种模式。[trainer 调用点](../../../../../../../verl/trainer/ppo/v1/trainer_base.py)在整个 actor RPC 完成后调用`observe`，决策影响下一批的 epochs；它不能在已经开始的当前批 inner8 处停止。

该控制器读取 globally reduced、更新前的`distill/teacher_rkl`。以前一批首末观测的差值作 drop，以新批首观测减前批末观测作 refresh gap；跨 5 个有效间隔求 gap 总量/drop 总量，连续 2 个窗口超过 0.9 时，下一批 reuse 从 16 减至 8、再减至 4。默认 warmup 为 160 次成功更新，只减不增；评估/保存预算边界切短的批次不驱动控制。原实验配置为`mode=fixed`，这些自适应决策没有实际启用。

[原统计](../within-outer/census.md#与-training-loss-和换批-rebound-的关系)中，换批 rebound 与终点回吐的 Pearson 相关为−0.064；同批 loss 下降量与回吐的相关为 +0.594。这支持将 gap/drop 保留为低成本比较组，尚不足以将其作为新方案的主控制信号。

批内早停需要增加全 rank 一致的检查边界：一次处理 4 次更新，读取控制面板，再决定是否继续同一批。继续时保留同一行为版本、teacher 缓存、Adam 状态及固定 token 身份；不能因为拆成多个 RPC 就把 anchor 或 behavior 改成中途学生。所有 rank 使用同一停止决定，检查回调不推进 optimizer/scheduler，控制器状态随 checkpoint 恢复。更少 reuse 完成后才同步新 student，生成下一批轨迹。

## 推荐实验顺序

### 先确认减少后半段更新的实际收益

第一轮恢复同一平台 checkpoint 的 model、Adam、RNG 和 sampler 状态，比较固定 16 与固定 8。另做一组从初始化开始的分段调度：预先固定前 160 次成功更新用 16，之后用 8。160 是历史开发诊断启发的候选切换点，需在新协议中冻结，不能称为原实验已经验证的最优点。平台分支回答局部收益，从头分支回答长期收益，两类结果分别报告；S16→8 须配同 seed 从头运行的 F16/F8，不能拿平台续训作为长期对照。

第二轮加入动态控制，以及与动态组平均 reuse 接近的固定组。若动态组在开发运行中的平均 reuse 约为 10，冻结固定 10 作为确认组；不从正式 test 的动态轨迹选择对照次数。这样能区分动态分配的收益与单纯减少平均复用次数的收益。固定 4 只在 8 仍持续后段回吐、或低成本漂移规则经常触底时扩展，避免第一轮同时增加过多条件。

| 条件          | Reuse 规则                                | 要判断的因素                              |
| ------------- | ----------------------------------------- | ----------------------------------------- |
| F16           | 始终 16                                   | 原高复用基线                              |
| F8            | 始终 8                                    | 简单减少复用是否已足够                    |
| S16→8         | 从头运行，预定 update160 后用 8           | 训练阶段变化是否足以解释收益              |
| D-dev         | 4–16，每 4 次更新检查独立开发面板         | 同阶段不同 batch 的停止时机是否值得自适应 |
| D-drift，可选 | 4–16，按校准的 ratio deviation 或 KL 停止 | 低成本漂移信号能否替代开发面板            |

全部条件保持模型、原始 teacher、LR、optimizer、batch64、n=1、长度和终止协议一致。新正式比较优先采用已通过验证的 TIM 对齐执行路径，并在各组共享；其结果与旧实验的历史曲线分开陈述。多个平台 checkpoint 是相关起点，最终确认宜覆盖至少 3 个独立训练 seed，并报告逐 seed 结果与训练级差异。题目 bootstrap 只说明固定面板内的差异，不能替代训练 seed。

### 控制面板和读出面板分开

原 128 题 initial Math 已经被用于识别现象、提出切换点和比较控制器，不适合作为新方法唯一的 untouched test。应另建 control-dev 与最终 test，冻结 train、control-dev、final-test 两两无交集的题目 ID 与规范化文本审计；最终 test 还排除用于提出控制规则的历史诊断题。生成任务成绩若曾用于开发选择，也应另留最终任务测试题。沿用旧面板可报告历史可比性。建议先用 32–64 道 control-dev 题目，每题保存 initial-student/teacher 两类固定回答，主控制目标使用 initial bank，teacher bank 保留为取舍读出；实际题数应根据评分成本和信号稳定性校准。原 teacher Math 只有 7/22 批后 8 步变差，initial Math 则为 15/22；直接平均可能抵消所研究的 initial 回吐。双 bank 等权另列为预先定义的目标消融。

Control-dev 只用于调度和阈值选择，不参与梯度更新；它属于模型选择过程。最终 test 不进入停止决定或阈值选择，也不按 test 最低点选 checkpoint。数学训练的主目标预先定义为 initial Math RKL，teacher Math 与 Code/IF 作为取舍读出；若要多域调度，应预先改变 control-dev 目标的域权重，不能在结果不理想后临时混合指标。另保留纯 student 重新生成答案的数学任务成绩，检查固定 bank 风险改善是否能迁移到实际解题。

### 基于配对边际收益的早停候选

同一 outer 内，在 inner0/4/8/12/16 读取同一 control-dev 题目、同一保存回答。第 $k$ 次检查相对前次的变化为

$$
\widehat{\Delta}_k=\frac{1}{m}\sum_{q=1}^{m}\left[K_{\mathrm{initial},q}(\theta_k)-K_{\mathrm{initial},q}(\theta_{k-4})\right].
$$

$m$ 为开发题数，$K_{b,q}$ 为该题固定回答上的 token-mean teacher RKL。负值是改善，正值是变差。使用相同题目的配对差值降低状态组成变化。双 bank 目标消融将两个 bank 的 $\widehat{\Delta}_k$ 按权重 0.5 求和，属于另一项明确的目标选择。

建议的第一版规则如下，$\epsilon\ge0$，所有阈值在 control-dev 预跑中确定后冻结。先检查明确恶化，再检查连续收益不足，两者均未触发则继续到下一边界：

1. 最少执行 4 次、最多 16 次成功更新；inner4 建立首个四步区间，inner8 起具备连续两个四步区间的收益记录。
2. 预先将 32 或 64 道开发题按固定 seed 分为 4 个等大块，冻结题目身份。若某区间 $\widehat{\Delta}_k>\epsilon$，且至少 3 个块的平均变化严格大于 0，则停止当前批；最早可在 inner4 触发。等号不计为恶化。配对 bootstrap 区间作为敏感性读出，不将反复检查后的区间声称为受控显著性检验。
3. 从 inner8 起，若连续两个区间均满足 $\widehat{\Delta}\ge-\epsilon$，即每个区间的改善均未超过最小有效收益 $\epsilon$，也停止。等于阈值计为收益不足；两个区间均需先于当前决定观测到，不能使用未来读数。
4. 停止后保留当前参数与 Adam 状态，下一轮生成新轨迹。主实验不回滚到事后最佳 inner；回滚会增加模型与 optimizer 快照成本，并构成另一种算法。
5. 无效或缺失控制读数使该次决策报错并保留恢复点；不把 NaN 解释成平台，也不由各 rank 独立决定继续次数。

$\epsilon$ 应同时考虑同权重重复评分的数值波动和预先约定的最小有用改善，不能直接借用历史报告的 0.0001 敏感性阈值作为噪声界。校准除均值外应检查逐题差值和分块一致性；轮换题块会改变控制目标，第一版先固定面板。开发题数量少、查询频繁会产生适配，需通过独立 test 评价整个调度过程。

每 4 步检查有检测延迟：inner12 发现 8→12 区间有害时，这 4 步已经执行，早停只能省掉 12→16；不能声称保存了 inner8 时的全部收益。若开发集信号足够稳定再比较每 2 步检查，额外读出开销纳入成本。

## 预算、刷新机制与结果判据

主比较使用相同 GPU 数量下的训练计算时间，包含 rollout、teacher scoring、actor 更新、必要同步及控制器专属 probe 成本。共同的诊断读出另行列出时间，同时提供含全部开销的端到端墙钟结果。动态组的 control-dev 查询是方法成本，不能从动态组预算中全部扣除。另报等成功 optimizer 更新和等新增 prompt/response 数量的截面；这三种比较回答不同问题，不能用一条固定 outer 预算同时实现。

若每轮生成与教师评分成本为 $C_r$，每次更新成本为 $C_u$，控制读出总成本为 $C_p(K)$，则一轮成本为

$$
C(K)=C_r+K C_u+C_p(K).
$$

减少 reuse 在等更新数下会增加生成与教师评分次数。只有新增状态带来的收益超过额外刷新成本，动态方案才有实际计算优势。应报告实际新增独立题数、重复访问次数、回答数、生成 token、优化 token、停止位置、控制信号和各阶段 GPU 时间。Early-stop 的主要证据是在匹配计算预算的固定终点优于 F16 和 F8，并在独立 test 与不同 seed 上保留收益；事后最佳 checkpoint 只能补充展示。

提前结束一批后有两种刷新策略。主方案沿用训练 sampler 取下 64 道题，因而同时扩大问题和状态覆盖；辅助机制对照可以保留相同 64 道 prompt、从当前学生重新采样回答，再继续更新。后者用于区分新回答状态与新增问题覆盖，但不等价于主方案，也需记账重新采样和 teacher 成本。另一辅助诊断固定 outer 数量与 prompt 访问序列，只删除每批后 8 次更新后提前结束，不把省下时间转为额外 rollout；它属于非等计算的机制诊断，不能与主时间预算的 F8 重复计为独立方法。

若 D-dev 优于 F16 却不优于 F8 或匹配平均 reuse 的固定组，优先采用简单固定/分段设置。若 D-dev 有效而 D-drift 无效，说明应继续研究可迁移收益代理，不能只靠约束策略距离。若双 bank Math RKL 改善但生成任务成绩未改善，则结论限定为固定状态拟合效率。

## 证据与实施状态

历史实验事实维护在[回升分布报告](../within-outer/census.md)和[同权重平台分析](../within-outer/plateau.md)；prefix 漂移与加权干预维护在各自报告。本文新增的是动态策略定义、控制/测试分工和拟议比较，尚无 D-dev 或 D-drift 训练结果。已有`ReuseController`是下批决策实现；当前批检查、分布式停止广播、控制面板与检查点恢复仍需开发验证。

### 参考文献

[^ppo]: John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov. Proximal Policy Optimization Algorithms. arXiv, 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).

[^spinningup]: OpenAI. Proximal Policy Optimization. Spinning Up documentation. [PPO documentation](https://spinningup.openai.com/en/latest/algorithms/ppo.html).

[^espo]: Mingfei Sun et al. You May Not Need Ratio Clipping in PPO. arXiv, 2022. [arXiv:2202.00079](https://arxiv.org/abs/2202.00079).

[^geppo]: James Queeney, Ioannis Ch. Paschalidis, Christos G. Cassandras. Generalized Proximal Policy Optimization with Sample Reuse. NeurIPS, 2021. [arXiv:2111.00072](https://arxiv.org/abs/2111.00072).

[^trpo]: John Schulman et al. Trust Region Policy Optimization. ICML, 2015. [arXiv:1502.05477](https://arxiv.org/abs/1502.05477).

[^ar3po]: Yuheng Zhang et al. Improving Sampling Efficiency in RLVR through Adaptive Rollout and Response Reuse. arXiv, 2025; v2, 2026-11-01. [arXiv:2509.25808v2](https://arxiv.org/abs/2509.25808v2).

[^gkd]: Rishabh Agarwal et al. On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. arXiv, 2023; ICLR, 2024. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649).
