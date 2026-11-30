# 原生训练与资源测量

本目录测量已有训练/评分路径的时间、显存、通信和 GPU 活动。结果按[工程性能](../../docs/infra/performance/README.md)归属维护；固定输入的 `pipeline.py` 不等于完整 Ray/TQ/vLLM outer。

| 入口组                                                                            | 用途                                                                  |
| --------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `pipeline.py`、`benchmark_actor_settings.py`、`benchmark_termination_training.py` | 真实 TrainingWorker 的有界固定输入验收；共用 `common.training` 构造器 |
| `opd_bubbles.py`、`analyze_opd_bubbles.py`                                        | 原生共享八卡阶段与生成长尾                                            |
| `benchmark.py`、`benchmark_mirror.py`、`benchmark_forward_kl.py`                  | 明确配置下的算子/训练成本                                             |
| `audit_*.py`、`validate_pipeline.py`                                              | 数值、预算、forward 和已有 sweep 的核验                               |
| `run_plan.py`、`run_study.py`、`hourly_monitor.py`                                | 显式计划的执行或观察；是否启动 GPU 以各 CLI 为准                      |
| `analyze_*.py`、`plot_*.py`、`report.py`、`semantic_trace.py`                     | 消费落盘结果，按匹配条件汇总；不补造缺失数据                          |
| `e2e_4gpu/`                                                                       | 特定四卡端到端测量及其复算工具                                        |

跨实验共享 worker 构造与 loss 从 `common.training` 导入，其他专题不再依赖 `profile.pipeline` 的 CLI。独立小脚本按其实际合同维护，不强制改成统一 scheduler。Nsight instrumentation、热计时、冷初始化和时间模型投影分别报告。
