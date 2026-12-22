# MirrorOPD 执行与数值性能基准

本目录维护九个活跃文件，覆盖有界 CUDA 算子验收、八卡共享池外环训练计时、离线评测 GPU/CPU 流水线基准以及纯 CPU 回放工具。正式训练与通用评测由 `examples/mirroropd/launchers/` 和 `verl/` 承担；长程科学比较归 [research/](../research/README.md)。当前有效性能基线、实测结论与归档边界见[性能总览](../docs/infra/performance/README.md)，运行产物不写回源码目录。

## 活跃文件清单

| 文件                                               | 运行环境 | 主要用途与边界                                                                                              | 关联文档                                                                  |
| -------------------------------------------------- | -------- | ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| [`__init__.py`](__init__.py)                       | CPU      | 包初始化声明                                                                                                | —                                                                         |
| [`_common.py`](_common.py)                         | CPU      | 基准公共输出路径安全校验（`safe_output`）、`LD_LIBRARY_PATH` 组装与评测附加指标（`extra_metrics`）          | —                                                                         |
| [`_cuda.py`](_cuda.py)                             | CUDA     | 公共 CUDA event 同步与计时辅助（`sync_time_ms`、`benchmark_cuda_fn`）                                       | —                                                                         |
| [`operators_cuda.py`](operators_cuda.py)           | CUDA     | 统一 CUDA 算子基准：`robust-prox`、`vllm-aligned`、`prefix-budget` 三个子命令                               | [算子性能](../docs/infra/performance/full-vocab/operators.md)             |
| [`outer_training_8gpu.py`](outer_training_8gpu.py) | 8×GPU    | 独立共享池 8 卡 outer 循环计时基准，覆盖 `sampled`/`full_vocab`/`rprox` profile；`--dry-run` 不启动 trainer | [训练性能](../docs/infra/performance/full-vocab/training.md)              |
| [`offline_eval_gpu.py`](offline_eval_gpu.py)       | GPU+CPU  | 离线 checkpoint 评测的解耦 GPU 生成与多进程 CPU 判分基准                                                    | [离线评测性能](../docs/infra/performance/checkpoint-evaluation/README.md) |
| [`replay_eval_pool.py`](replay_eval_pool.py)       | CPU      | 复用已保存回答回放 `launchers.eval_pool` 长连接 TCP 与写盘发布路径，不执行生成与判分                        | [离线评测性能](../docs/infra/performance/checkpoint-evaluation/README.md) |
| [`replay_packing.py`](replay_packing.py)           | CPU      | 审计已保存训练 rollout 并回放 DP/microbatch 划分器；不预测 GPU 速度或峰值显存                               | [性能总览](../docs/infra/performance/README.md)                           |
| [`README.md`](README.md)                           | —        | 本索引与使用说明                                                                                            | —                                                                         |

已退役的旧基准目录（`gpu_scheduling/`、`full_vocab/`、`profile/`、`fusion/`、`evaluation/`、`model_compatibility/`、`vllm_sweep/`、`common/`）与旧根目录 `benchmark_*.py` / `probe_rollout_capacity.py` 永久锚定在基线提交 `ff7b2ecd0`，不再保留转发壳。

## 常用命令

从仓库根目录运行；`--help` 与 `--dry-run` 不申请 GPU：

```bash
# 查看 CUDA 算子基准子命令（纯标准库解析 --help）
python3 -S -m examples.mirroropd.benchmarks.operators_cuda --help

# 八卡外环基准配置预览（不启动训练或申请 GPU）
python3 -S -m examples.mirroropd.benchmarks.outer_training_8gpu \
  --profile rkl_opt_native_fast --output /tmp/bench-dry --dry-run

# CPU 回放 DP/microbatch packing
python3 -S -m examples.mirroropd.benchmarks.replay_packing --help
```

运行真实 GPU 基准（`operators_cuda`、`outer_training_8gpu`、`offline_eval_gpu`）和依赖 `verl` 的 `replay_eval_pool` 时，使用已安装项目依赖的原生解释器（如 `.venv-native/bin/python`）并显式指定 `--output` 到仓外输出目录。所有性能基准仅输出 `console` 与本地 JSON，不上传 SwanLab。

## 依赖边界与验证

`benchmarks/` 位于 Layer 3，只向上调用 `verl/` 主线接口、Layer 0 `paths.py` 与 Layer 1 `assets/`、`launchers/`，不反向被 `verl/` 或 Layer 1 导入。CPU 契约回归集中在 [test_benchmarks_on_cpu.py](../../../tests/examples/benchmarks/test_benchmarks_on_cpu.py)：

```bash
CUDA_VISIBLE_DEVICES='' .venv-native/bin/python -m pytest -q tests/examples/benchmarks/test_benchmarks_on_cpu.py
```

CPU 回归仅校验 CLI、配置组合、dry-run 契约与回放确定性，不替代 GPU 硬件性能与数值容差验收。
