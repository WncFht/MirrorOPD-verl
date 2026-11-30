# 评测隔离与生命周期探针

本目录验证评测进程与主训练的资源边界，不维护另一套数学评分器。正式 checkpoint 评测使用 `examples/mirroropd/launchers/checkpoint_accuracy.py` 和 `verl/trainer/evaluation/`，性能结果归[离线评测专题](../../docs/infra/performance/checkpoint-evaluation/README.md)。

- `benchmark_isolation.py` / `replay_isolated.py`：固定输入的独立进程与恢复对照。
- `benchmark_transport.py`：评测数据通路与传输成本。
- `lifecycle_probe.py`：已指定工作流中的资源恢复与退出边界。

结果保留实际输入、阶段计时和异常。进程退出、评分完成与 GPU 回收各自验收；不要通过探针重启、替换正在运行的评测队列。
