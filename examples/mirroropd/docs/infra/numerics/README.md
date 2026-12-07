# 目标算子、精度与优化器

本目录维护 distillation 目标算子实现、数值边界与优化器精度参考。完整数学定义归[theory](../../theory/README.md)，工程算子性能见[算子性能](../performance/full-vocab/operators.md)。

| 任务                                            | 正文                                               |
| :---------------------------------------------- | :------------------------------------------------- |
| **查询 MDPO/BPO、Full-RKL、RProx 的配置与接口** | [当前实现参考](mirror-objectives/reference.md)     |
| **理解 Full-vocab 数据通路与数值 backend**      | [Full-vocab 数值入口](full-vocab/README.md)        |
| **核对模型、梯度、分布式及 EOS 测试矩阵**       | [验证矩阵](full-vocab/validation.md)               |
| **诊断低 ESS、训练/推理失配与历史 TII 证据**    | [TIM 与 REINFORCE-Zero](train-inference/README.md) |

> 早期的数值链路审计、误差实验、优化器/精度归因笔记已统一归档至[archive/engineering/numerics/](../../archive/engineering/numerics/)与[archive/engineering/numerics-optimization/](../../archive/engineering/numerics-optimization/)。
