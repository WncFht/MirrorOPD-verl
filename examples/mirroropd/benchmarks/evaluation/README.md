# 评测隔离与生命周期探针

本目录验证评测进程与主训练的资源边界，不维护另一套数学评分器。正式 checkpoint 评测使用 `examples/mirroropd/launchers/checkpoint_accuracy.py` 和 `verl/trainer/evaluation/`，接口与产物合同见[主线评测包](../../../../verl/trainer/evaluation/README.md)。

- `benchmark_isolation.py` / `replay_isolated.py`：固定输入的独立进程与恢复对照。
- `benchmark_transport.py`：评测数据通路与传输成本。
- `lifecycle_probe.py`：已指定工作流中的资源恢复与退出边界。

结果保留实际输入、阶段计时和异常。进程退出、评分完成与 GPU 回收各自验收；不要通过探针重启、替换正在运行的评测队列。

## 评测池的 CPU 回放

以一份已经完整评分的八任务目录作为输入。以下命令从仓库根目录执行，环境变量 `SOURCE` 指向含 `responses.jsonl`、`scores.jsonl` 与模型身份的评测目录，`OUTPUT` 为新 JSON 文件路径。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m examples.mirroropd.benchmarks.evaluation.replay_pool \
  --source "$SOURCE" --output "$OUTPUT" --workers 8
```

比较通信、写盘和发布的独立计时，同时检查样本覆盖率与汇总指标。回放不加载 GPU 模型。实测及适用范围见[八卡评测池与写盘回放](../../docs/infra/performance/checkpoint-evaluation/README.md#八卡评测池与写盘回放2026-12-15)。
