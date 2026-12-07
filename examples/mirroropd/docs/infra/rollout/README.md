# Rollout 来源、组合与执行

本目录说明 rollout 阶段如何组织模型来源（current / initial / teacher / checkpoint）、执行参数与重复停止边界。来源策略对训练效果的影响由[六来源实验](../../experiments/rollout-policy/README.md)维护，数学定义见[几何分布定义](../../theory/rollout-policy/objectives.md)。

- **默认执行建议**：标准训练采用 `native` `FLASH_ATTN` + `routing_policy=least_inflight`；严格 TII 逐位对齐边界与失配诊断见[训练/推理一致性](../numerics/train-inference/README.md)。

| 文档                                          | 内容范围                                                     |
| :-------------------------------------------- | :----------------------------------------------------------- |
| [使用说明](usage.md)                          | 启动参数、资源分配、保存恢复与旧字段迁移                     |
| [统一语义](semantics.md)                      | single、trajectory 与 token mixture 的来源语义               |
| [支持与验收](support.md)                      | 当前支持模型、后端与已验收范围                               |
| [重复检测与提前停止](repetition-detection.md) | 重复检测配置及误停风险（离线 token 节省不直接等同 GPU 加速） |
| [性能与并发](../performance/README.md)        | 8×H800 实测吞吐、TP 拓扑与历史归档                           |
| [数值实现](../numerics/README.md)             | 目标算子、梯度与优化器精度                                   |

> 分版本融合草案与早期候选保留在[历史设计](../../archive/engineering/rollout-fusion/fusion/archive/README.md)，当前行为一律以源码实现为准。
