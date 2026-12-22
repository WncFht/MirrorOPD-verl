# MirrorOPD 研究代码

从仓库根目录运行。本包按两层组织：Layer 2 底座由 `core/`、`runtime/` 与 `backends/` 构成；Layer 3 研究专题收敛为 `studies/offline_fkl/`、`studies/coherence_plateau/` 与 `studies/diagnostics/` 三个活跃包。研究正文与结论仍维护在 [docs/](../docs/README.md)。

## 零后端 CLI 发现与运行

`research/__main__.py` 仅通过 AST 扫描源码发现可执行研究入口，不导入 `torch`、CUDA 或模型后端，可在纯标准库环境下执行：

```bash
# 默认列出 14 个精选研究入口（并提示额外 15 个 plotting 命令）
python3 -S -m examples.mirroropd.research

# 列出全部 29 个可发现研究命令（14 个精选入口 + 15 个 offline_fkl.plotting.* 脚本）
python3 -S -m examples.mirroropd.research --all

# 查看各专题子命令参数（纯标准库顶层）
python3 -S -m examples.mirroropd.research offline_fkl.run_study --help
python3 -S -m examples.mirroropd.research coherence_plateau.coherence --help
python3 -S -m examples.mirroropd.research diagnostics.tables --help

# 也可直接按完整模块路径调用
python3 -S -m examples.mirroropd.research.studies.offline_fkl.p0_runs --help
```

执行实际 GPU 评分、训练、vLLM 采样或依赖 NumPy/PyTorch 的重算时，切换至具备项目依赖的原生 Python 解释器（如 `.venv-native/bin/python`），分布式离线 FKL 训练使用 `torchrun`。

## Layer 2：公共研究底座

| 目录 / 模块                                                                                                                                                                              | 职责与关键不变量                                                                                                                                                                                                     |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `core/`（[io.py](core/io.py)、[artifacts.py](core/artifacts.py)、[cache.py](core/cache.py)、[statistics.py](core/statistics.py)、[plotting.py](core/plotting.py)）                       | 严格 JSON 与原子写盘、流式哈希与完整回执（`complete.json`）、内容身份绑定的 `HiddenCache`/`BankHiddenCache`、配对 bootstrap 与 `signed_ratio_ci`、显式 `FIGURE_VIZ_MPL` 绘图风格加载                                 |
| `runtime/`（[source.py](runtime/source.py)、[worker_pool.py](runtime/worker_pool.py)）                                                                                                   | 从真实源码快照执行 worker（包含 `verl/` 与 `examples/mirroropd/paths.py`，保持外部数据与模型隔离）；纯标准库顶层多卡 `spawn` 监管、设备绑定与二次 LPT 调度                                                           |
| `backends/`（[hf.py](backends/hf.py)、[params.py](backends/params.py)）                                                                                                                  | 统一 HF FP32/BF16 加载与三条注意力路径（单条因果 FP32、右填充批推理、1D FA2 变长打包），整合 Qwen3 `rotary_base` 与 `mirror_efficient_fp32`；规范 FP32/FSDP2 参数 IO、tied-head 去重与冲突检验、流式 SVD 与 `Metric` |
| `backends/` 词表与 JVP（[vocab.py](backends/vocab.py)、[_vocab_triton.py](backends/_vocab_triton.py)、[qwen3_jvp.py](backends/qwen3_jvp.py)、[_jvp_triton.py](backends/_jvp_triton.py)） | 全词表分布、KL/行为分与分块 FP64 GN Hessian 算子；Qwen3 解析前向切向量引擎（JVP）；CUDA 下按需懒加载 Triton 融合内核加速 `fp32_fast`                                                                                 |
| `backends/` vLLM 热更（[vllm_rollout.py](backends/vllm_rollout.py)、[_vllm_worker.py](backends/_vllm_worker.py)）                                                                        | 常驻 vLLM rollout 后端，锁定 IEEE FP32 算术与有效 FP32 HF 启动目录，支持行分块 GPU FP64 权重热更、采样键校验与 CUDA graph 往返一致性                                                                                 |

## Layer 3：活跃研究专题

| 研究专题                     | 活跃模块与命令                                                                                                                                                                                                                                                                                                                                                                                      | 主要用途                                                                                                             | 文档入口                                                                |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| `studies/offline_fkl/`       | `run_study`、`p0_runs`、`generate_teacher`、`train_fkl`、`tree_coverage_probe`、`opd_scaling_predictor`，以及 `_constants.py`、`_orchestration.py`、`calibration.py`、`chord_analysis.py`、`dataset.py`、`jvp_scoring.py`、`operators.py`、`pair_registry.py`、`raw_rollout_audit.py`、`response_engine.py`、`scoring.py`、`stats.py`、`plotting/`（15 个可执行绘图脚本 + `_powerlaw.py` 辅助模块） | 零验证器离线 Full-FKL 预热、P0 四臂配置与原始 rollout 审计、原生算子标定/交叉评估/响应与弦扫描、泛函缩放律预测与出图 | [离线 FKL 预热](../docs/experiments/offline-fkl-warmup/README.md)       |
| `studies/coherence_plateau/` | `coherence`、`token_analysis`、`optimizer_replay`                                                                                                                                                                                                                                                                                                                                                   | 相干度测量与批加权杠杆、token 级梯度/logit 解剖、单 outer 优化器动量重放探针                                         | [前缀反馈与平台](../docs/experiments/rollout-policy/prefix-feedback.md) |
| `studies/diagnostics/`       | `pipeline_analysis`、`policy`、`tables`、`inventory`、`logs`                                                                                                                                                                                                                                                                                                                                        | 训练步时与 CUDA decode trace 汇总、policy 运行对比与出图、实验清单与本地日志刷新表                                   | [实验维护说明](../docs/experiments/维护说明.md)                         |

八个已完结的 2026-10/11 历史研究域（`teacher_transfer/`、`fixed_transfer/`、`rkl_optimizers/`、`reuse_budget/`、`rollout_sources/`、`learning_signal/`、`feature_learning/`、`weighted_targets/`）以及旧 `checks/`、`state_analysis/` 已在重构终切时退役，完整源码永久锚定于基线提交 `ff7b2ecd0`；未入 Git 的历史原始证据目录已归档并在 [evidence-manifest.json](../docs/archive/evidence-manifest.json) 登记。

## 验证

研究侧 CPU 回归测试集中在 `tests/examples/research/`（全部以 `_on_cpu.py` 命名，覆盖 `core`/`runtime`、`backends`、`vocab`/`jvp` Triton 契约、`offline_fkl`、`coherence_plateau` 与 `diagnostics`）：

```bash
CUDA_VISIBLE_DEVICES='' .venv-native/bin/python -m pytest -q tests/examples/research
```

CPU 单测覆盖零后端 CLI 发现、源码快照隔离、参数 tying 与缓存身份、算子数值等价契约与恢复逻辑；真实模型数值标定与多卡性能验收仍由对应 GPU 入口执行，CPU 通过不替代 GPU 验收。
