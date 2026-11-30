# 用训练侧信号预测未来收益回吐

这些分析仅使用决定时已可见的训练信息，固定 bank RKL 只作未来标签。先读[ESS 与未来回升](ess-rebound.md)理解概率口径，再读[训练侧预测指标](training-predictors.md)比较 loss、norm、KL 及时间外推。

| 产物                 | 对应内容                                       |
| -------------------- | ---------------------------------------------- |
| `ess-analysis/`      | 原三批和 TIM 分支的 ESS—未来回升配对           |
| `ess-alignment/`     | 单 token／prefix 与 RL 论文曲线的 ESS 口径核对 |
| `signal-validation/` | 多特征预测、冻结日志快照与逐特征 CSV           |
| `data/`              | 廉价训练信号审计与开发信号回放                 |

复杂复算入口继续在 studies 中维护，各报告链接其源码。这里尚无已验证的通用停止阈值；真正执行动态停止的实验设计见[rollout 刷新](../rollout-refresh/README.md)。
