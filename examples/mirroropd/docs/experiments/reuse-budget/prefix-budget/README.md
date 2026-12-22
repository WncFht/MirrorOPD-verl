# 前缀预算与 token 权重

本专题研究：完整 student rollout 上哪些位置值得继续接受 teacher 监督，以及减少或降低监督权重后，拟合、数学准确率和计算成本怎样变化。范围包含 JustRL pair（R1-Distill-Qwen-1.5B → JustRL-DeepSeek-1.5B）与 Qwen pair（Qwen3-1.7B → Qwen3-4B-Instruct-2507），两者分别比较。

**已有训练结果：R512 软权重在 JustRL 上降低固定 heldout RKL；在 Qwen 上优于 Full，但略逊于硬 R512 / R1024 与 Top16。** 这是相同 outer10 / update160 的单 seed 分布拟合结果，尚不能判断软权重的数学 performance。JustRL 硬截断的 50 个 checkpoint 已全部完成数学评测；本次软权重的两 pair 各 10 个 checkpoint 已准备为独立评测批，不能用历史 backlog 的准确率代替其结果。

## 按问题阅读

| 问题                                                       | 正文与证据                                                                                                                                                                                                                        |
| ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| JustRL 硬截断是否保留准确率、能省多少训练 token？          | [JustRL 硬预算完整报告](justrl-hard-budget.md)：实际设置、50 个 checkpoint、RKL、gap recovery、长度和成本                                                                                                                         |
| Qwen 硬截断 / Top16 如何定义，长回答与结束监督有什么证据？ | [Qwen 硬截断与结束行为](qwen-hard-budget.md)：正式训练统计、Top16 matched-R512 协议、EOS 假设与判别实验                                                                                                                           |
| S、P、Z、R、KL 和 Top-K 哪些接近、怎样分配 token？         | [同轨迹信号对照](signal-comparison.md)：理论关系、逐 checkpoint 相关、mask 重合度、entropy 消融与等量匹配                                                                                                                         |
| R 是否越到后面累积越快？                                   | [Qwen full5 逐轨迹诊断](trajectory-diagnostics.md)：原始路径、固定窗口总量、配对首末窗和尖峰                                                                                                                                      |
| B512 指数曲线的尾部会多小？                                | [P / R 离线权重预览](soft-weight-preview.md)：逐回答曲线与 log10 权重；输入不是软权重训练轨迹                                                                                                                                     |
| 软权重训练结果怎样，Qwen 如何改进？                        | [R512 结果与改进分析](reweight-analysis.md)：目标分母、相对分配、MaxRL 联系与优先消融                                                                                                                                             |
| 相同 outer 下谁的 heldout RKL 更低？                       | [两 pair 端点表与曲线](reweight-outer-comparison.md)：固定 initial256 / teacher64 分别比较                                                                                                                                        |
| 前 3k 会随训练对齐吗，是否限制长程学习？                   | [token loss、梯度与学习动态](../../learning-signal/loss-gradient/training.md)：RKL／FKL 的固定位置归因、前后期改善与退步、连续前缀；任务评分见准确率专题；[历史前 3k 与预算对照](../../learning-signal/loss-gradient/controls.md) |
| 每 outer 生成量、训练量、两种 RKL reduction 与时间是多少？ | [完整逐 outer 明细](reweight-outer-comparison.md#完整逐-outer-明细)：区分固定初始与本 outer inner0；eval 是 actor 子项                                                                                                            |

减 entropy 与否的真实同轨迹比较见[entropy 中心化分析](signal-comparison.md#p-减不减-entropy真实同轨迹比较)，区分同 B 和相同保留总量。

## 比较时的共同约定

硬预算 R512 中的 512 是累计异常成本预算，不是 512-token cap。Top16 是分布集合重合度信号，不是 rollout 的 top-k 采样；正式训练用自身 batch 的 R512 总保留量校准 Top16 事件阈值。P/Z/KL 的多数证据仍为离线重放，不能写成已完成训练。

软权重使用 $w_t=\exp(-R_{t-1}/512)$，当前 token 不计入其自身折扣，完整上下文保留，reuse16 内冻结。原实验除以全部有效 response tokens；硬截断则按保留 mask 的 token 数归一化。权重总量不是硬保留率、ESS 或实际参数步长。所有这些训练均先完整生成，不能由训练 token 减少推算 rollout 加速。

训练对照按模型 pair、固定 heldout 身份、实际 optimizer 更新数和 outer 对齐。训练中的 heldout RKL 与重新生成答案的数学准确率分别报告。JustRL 原报告使用 canonical 评分；统一 checkpoint 主表另报主线评分与 canonical 差异，跨表对照时必须使用同一评分器。没有多训练 seed，连续 checkpoint 不是独立重复。

## 数据、刷新与外部方法

[JustRL 原始汇总](data/summary.json)、[gap recovery](data/gap-recovery.json)、[离线信号](data/signal-comparison.json)、[Top-K 扩展证据](data/signal-topk-comparison.json)、[Qwen full5 证据](data/qwen-signal-comparison.json)集中于 [data/ 证据索引](data/README.md)，图片与 PDF 保留于 `figures/`；各正文链接对应来源与复算脚本，原始日志和运行输出不移动。

端点图由 `reweight_outer_report.py` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/reweight_outer_report.py`) 生成；[同轨迹复算命令](signal-comparison.md#复算与证据)负责离线信号、预览和图册。[Checkpoint 数学评测](../checkpoint-accuracy/README.md)负责准确率、分 bench / macro 生成长度与评测上限截断率，执行进度保留于各自 `runs/`。

[MaxRL 论文核对](../../../literature/learning-signal/maxrl.md)说明成功条件归一化与当前 token 权重的联系和边界；[token 梯度筛选调研](../../../literature/learning-signal/token-gradient-selection.md)与[任意 token mask 推导](../../../theory/token-gradient-mask.md)承接进一步的选择算法。实现合同见[配对统计](../../../infra/architecture/prefix-statistics.md)与[前缀 / 软权重执行](../../../archive/engineering/architecture-snapshots/prefix-execution.md)，系统计时见[工程性能](../../../infra/performance/prefix-execution.md)。
