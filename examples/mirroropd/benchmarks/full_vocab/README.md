# Full-vocab 数值与执行探针

固定 token、hidden 或 logits，验证主线词表计算、统计及传输接口。使用边界和正式结果见[统计接口](../../docs/infra/architecture/prefix-statistics.md)、[算子性能](../../docs/infra/performance/full-vocab/operators.md)与[执行实验导航](../../docs/infra/performance/prefix-execution.md)。

| 入口组                                                                | 用途                                                         |
| --------------------------------------------------------------------- | ------------------------------------------------------------ |
| `probe_full_kl.py`、`benchmark_full_kl.py`、`benchmark_trajectory.py` | 数值参考、backend、容量与完整轨迹归约                        |
| `benchmark_prefix_budget.py`                                          | 配对统计 GPU/参考误差、workspace、loss/VJP 隔离及 chunk 状态 |
| `verify_teacher_hidden.py`                                            | teacher hidden/head 与原模型输出对应关系                     |
| `probe_chunk_session.py`、`probe_chunk_lifecycle.py`                  | 本机 vLLM 续写、末 token、暂停与释放合同                     |
| `probe_decode_hidden.py`、`probe_hidden_transport.py`                 | 生成 hidden 的动作坐标与同卡/跨卡传输                        |
| `probe_pooling_cache.py`、`probe_captured_score.py`                   | 独立 pooling/cache 候选及配对信号验收                        |
| `*_report.py`、`analyze_optimizer_drift.py`、`hidden_plan.py`         | 读已保存数据，生成计划、图表和差异报告                       |

GPU probe 通过自己的 CLI 显式指定模型、输入、输出与资源，不在导入时执行。参考与优化实现保持独立；固定输入通过不等于 behavior 全分布、停止点或完整训练已经一致。只有调用者验证数值/位置合同后，才在主线使用候选能力。
