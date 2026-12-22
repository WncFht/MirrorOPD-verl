# Reuse 与训练预算

RQ2 研究新增轨迹、批内更新与回答长度如何影响学习收益和成本。[预算正文](budget.md)集中维护实际对照、曲线和限制。

| 比较         | 改变因素与预算                                        |
| ------------ | ----------------------------------------------------- |
| E13/E16/E17  | 同一生成批数，reuse1/4/16；真实更新数不同             |
| E18/E19/E20  | 固定更新预算，reuse64/32/16；新增回答和 token 不同    |
| E35/短窗参照 | 回答 cap 与完整推理覆盖；硬件、代码和自然长度分别保留 |

[Sampled/Full联合分析](../learning-signal/sampled-full.md)提供历史共享参照；[当前运行表](../运行记录.md)和[评测表](../验证结果汇总.md)负责识别实际末点。历史共同窗口不随新日志回写。学习速度、同预算收益和成本各自声明比较轴，同一 run 的 checkpoint 不能视作独立 seed。

[批内 reuse 专题](inner-bank/README.md)按现象、漂移、预测、干预和刷新策略组织报告，并区分历史冻结窗口与后续完成状态。[原实验设置与回升分布](inner-bank/within-outer/census.md)保存 Qwen3-1.7B ← Qwen3-4B-Instruct-2507 的固定 reuse16 证据；[动态 reuse 方案](inner-bank/rollout-refresh/README.md)记录当前 reuse8 主干 update480 后的四个 160-update 续训分支，以及相关论文、批内早停候选和预算对照。

代码位置、运行资产与多机分工见`研究包` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/README.md`)；第二台机器优先执行`online480→640 续训` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/remote-online.md`)，该 arm 已从主机队列委派。

[Power25 真实 prefix 分布](power25-prefix-distribution/README.md)记录从 0 与公共 checkpoint160 新采样、固定 64 条响应复用 32 次的实际权重、质量、深度分配与 ESS 诊断；16K/96K 执行测速归[工程性能专题](../../infra/performance/token-budget.md)。

[每 outer 最低点位置](inner-bank/within-outer/minimum-position/README.md)统一比较历史 reuse8/16、四种 Qwen 权重方法与 R1 的 Polaris／JustRL，纵轴为达到该 outer 最低 RKL 所需的 inner 更新数。

[训练回答上限 1024 与 7168](response-cap/README.md)比较完整 480 次更新的双 bank 末点、逐 outer 最低点位置、训练时间与生成量。

[Checkpoint 数学准确率](checkpoint-accuracy/README.md)统一维护 reuse8 训练进程、权重方法、Polaris／JustRL 与 cap1024／fixed64 的生成评测，列出已有分数、样本覆盖和两种评分器的差异；未完成的子集明确标记。

[前缀预算与 token 权重](prefix-budget/README.md)统一导航 JustRL / Qwen 的硬截断、Top16、P/Z/R 离线信号、R 指数软权重与相同 outer 对照；训练拟合、下游准确率、生成与训练成本分别解释。

[Loss、梯度与平台形成](../learning-signal/loss-gradient/README.md)集中维护 token 归因、共享参数更新与 checkpoint 机制实验，和任务准确率分别报告。
