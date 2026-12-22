# MirrorOPD 实验与训练框架

MirrorOPD 在 `verl/` 主线上提供单教师 sampled/full-vocab 蒸馏、weighted teacher 与 MDPO/BPO、可组合 rollout、离线多卡评测池及原生算子研究工具。研究报告与工程文档从[docs](docs/README.md)进入；仓库根 `docs/` 保留上游 verl 文档。

## 四层代码架构

`examples/mirroropd/` 采用严格单向依赖 DAG（低层不反向导入高层），架构边界由 [test_architecture_on_cpu.py](../../tests/examples/test_architecture_on_cpu.py) 在 CPU 上门禁校验：

| 层级             | 活跃目录 / 模块                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 职责与边界                                                                                        |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| Layer 0 路径根   | [paths.py](paths.py)                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | 唯一路径解析源：`REPO_ROOT`、外部存储 `MIRROROPD_STORE`、模型与数据目录、凭据读取                 |
| Layer 1 工程底座 | [assets/registry.py](assets/registry.py)、[assets/manage.py](assets/manage.py)                                                                                                                                                                                                                                                                                                                                                                                                           | 固定 revision 模型注册表（[model_registry.json](assets/model_registry.json)）与资产准备/校验      |
| Layer 1 工程底座 | `launchers/`（[policy.py](launchers/policy.py)、[checkpoints.py](launchers/checkpoints.py)、[callbacks.py](launchers/callbacks.py)、[runtime.py](launchers/runtime.py)、[train.py](launchers/train.py)、[eval.py](launchers/eval.py)、[eval_pool.py](launchers/eval_pool.py)、[eval_pool_protocol.py](launchers/eval_pool_protocol.py)、[eval_pool_coordinator.py](launchers/eval_pool_coordinator.py)、[eval_pool_worker.py](launchers/eval_pool_worker.py)、[hq.py](launchers/hq.py)） | Hydra 配置组合与策略门禁、FSDP/HF checkpoint 生命周期、训练/单卡评测/多卡评测池与 HyperQueue 编排 |
| Layer 1 工程底座 | `tools/maintenance/`（[pipeline.py](tools/maintenance/pipeline.py)、[check_docs.py](tools/maintenance/check_docs.py)）                                                                                                                                                                                                                                                                                                                                                                   | 维护文档格式化、Markdown lint、链接/符号/锚点检查与规则合同门禁                                   |
| Layer 2 研究底座 | `research/{core,runtime,backends}/`                                                                                                                                                                                                                                                                                                                                                                                                                                                      | 原子产物与统计、冻结源码执行与多卡 worker 池、HF/参数/词表 Triton/Qwen3 JVP/vLLM 热更后端         |
| Layer 3 专题层   | [benchmarks/](benchmarks/README.md)、`research/studies/{offline_fkl,coherence_plateau,diagnostics}/`                                                                                                                                                                                                                                                                                                                                                                                     | 有界 CUDA/训练/评测性能基准与三个活跃研究专题（详见 [research/README.md](research/README.md)）    |

历史旧 Bash 启动脚本（`run_*_fsdp2.sh`、`launchers/math_experiment.py` 等）、旧基准子目录与八个已完结历史研究域已统一退役，完整源码永久锚定于基线提交 `ff7b2ecd0`；未入 Git 的历史原始证据已迁移归档并在 [evidence-manifest.json](docs/archive/evidence-manifest.json) 登记。

## 最短使用路径

所有命令从仓库根目录执行。准备和校验资产前先按[资产准备](docs/infra/training/资产准备.md)和[运行环境](docs/infra/training/runtime.md)确认 `MODEL_ROOT`、`DATA_ROOT` 与 Python 环境：

```bash
# 查询注册模型路径与 CPU 资产检查
python3 -S -m examples.mirroropd.assets.registry --alias Qwen3-1.7B
make assets-check ASSET_CHECK_ARGS=--data-only

# 校验训练配置但不启动 GPU（--tmp --smoke-profile 支持 sampled/full_rkl/full_fkl/mirror）
.venv-native/bin/python -m examples.mirroropd.launchers.train run \
  --name smoke-check --tmp --smoke-profile full_rkl --dry-run

# 列出全部研究 CLI（纯标准库，不导入 torch/CUDA）
python3 -S -m examples.mirroropd.research

# 维护文档检查与格式化
make docs-check
```

多卡训练、checkpoint 导出、评测池与 HyperQueue 队列编排见 [HQ 规范](docs/infra/hq-workflow-and-conventions.md) 与 [工作区与代码布局](docs/infra/architecture/workspace-and-codebase-layout.md)。Hope 部署与开发机人工包同步见 [meituan](../../meituan/README.md)。

## 按任务阅读

| 任务                            | 入口                                                                                       |
| ------------------------------- | ------------------------------------------------------------------------------------------ |
| 查研究问题、协议与结果          | [实验研究](docs/experiments/README.md)，五个 RQ；`progress/` 仅保存周报                    |
| 查离线 FKL 预热与原生算子研究   | [离线 FKL 预热](docs/experiments/offline-fkl-warmup/README.md)                             |
| 查数学定义与证明                | [理论](docs/theory/README.md)                                                              |
| 查公共参数、模型、数据与指标    | [设置参考](docs/settings/README.md)                                                        |
| 理解主线实现、架构与外部存储    | [架构](docs/infra/architecture/README.md)、[代码走读](docs/infra/architecture/代码走读.md) |
| 检查数值、optimizer、模型或性能 | [工程实验](docs/infra/README.md)、[性能基准](benchmarks/README.md)                         |
| 复算研究指标与生成图表          | [研究代码](research/README.md)、[实验维护](docs/experiments/维护说明.md)                   |
| 维护文档与提交检查              | [维护流程](docs/infra/maintenance/README.md)                                               |
