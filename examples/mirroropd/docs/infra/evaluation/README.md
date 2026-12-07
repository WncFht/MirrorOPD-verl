# 原生评估、判分与产物

本目录说明 MirrorOPD 的离线评测、判分器集成与产物规范。准确率与配置合同以评估包源码文档 [verl/trainer/evaluation/README.md](../../../../../verl/trainer/evaluation/README.md) 为唯一事实源，本目录不重复维护一套参数手册。

- **离线评测与判分性能**：见 [checkpoint 评测与 CPU 判分](../performance/checkpoint-evaluation/README.md#2026-12-07h800-离线评测与-387-cpu-判分优化)（8 卡 FP8 KV 生成 **21.25 min**，CPU 判分 **30.3×–38.7×**；正式主表仍以 BF16 复核）。
- **LCB 代码隔离判分**：见 [判分器与依赖](判分器与依赖.md)、[LCB 隔离说明](lcb/README.md) 与 [LCB 隔离使用与验收](lcb/2026-10-22-隔离判分器使用与验收.md)。

| 任务                                         | 入口                                                                                                                                                    |
| :------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **配置 suite、bootstrap 与 model-only 导出** | [评估包合同](../../../../../verl/trainer/evaluation/README.md)                                                                                          |
| **选择科学题集、轨迹与读出预算**             | [四域协议](../../experiments/teacher-transfer/protocols/online-four-domain.md) / [阶段对照](../../experiments/teacher-transfer/post-training-stages.md) |
| **词表、动作空间与 EOS 合并边界**            | [动作空间](../model-compatibility/action-space.md)                                                                                                      |
| **数学 / 代码 / IF 判分依赖**                | [判分器与依赖](判分器与依赖.md) / [LCB 隔离](lcb/README.md)                                                                                             |
| **训练、评分与资源衔接**                     | [总体架构](../architecture/README.md) / [教师生命周期](../architecture/teacher.md)                                                                      |

## 运行原则与历史归档

- 评估始终针对纯 `current learner`，即使训练时使用 teacher 或 fusion 也不以混合分布替代任务成绩；旧银行不通过补字段自动升级。
- 早期接入设计与分阶段验收快照已归档至 `archive/engineering/evaluation/`（[分阶段验收](../../archive/engineering/evaluation/2026-11-01-分阶段代码走读与验收.md)、[版本快照](../../archive/engineering/evaluation/2026-11-01-原生评估版本快照.md)、[四域接入设计](../../archive/engineering/evaluation/2026-10-31-四域接入设计.md)、[配置草案](../../archive/engineering/evaluation/2026-10-31-配置与调度草案.md)、[存储依据](../../archive/engineering/evaluation/2026-11-01-执行与存储设计依据.md)），不作为当前缺陷清单或接口手册。
