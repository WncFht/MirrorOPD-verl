# MirrorOPD 研究代码

从仓库根目录运行。本包按两层组织：Layer 2 底座由 `core/`、`runtime/` 与 `backends/` 构成；Layer 3 研究专题收敛为 `studies/offline_fkl/`、`studies/native_operators/`、`studies/coherence_plateau/` 与 `studies/diagnostics/` 四个独立活跃包（离线轨迹打包、静态池生成、FSDP2 离线蒸馏与声明式实验运行器已升格至 Layer 1 [launchers/](../launchers/)：`offline_data.py`、`offline_pool.py`、`offline_train.py`、`study_runner.py`）。研究正文与结论维护在 [docs/](../docs/README.md)。

## 零后端 CLI 发现与运行

`research/__main__.py` 仅通过 AST 扫描源码发现可执行研究入口，不导入 `torch`、CUDA 或模型后端，可在纯标准库环境下执行：

```bash
# 默认列出 13 个精选研究入口（并提示额外 6 个规范 plotting 模块）
python3 -S -m examples.mirroropd.research

# 列出全部 19 个可发现研究命令（13 个精选入口 + 6 个 offline_fkl.plotting.fig* 模块）
python3 -S -m examples.mirroropd.research --all

# 查看各专题子命令参数（纯标准库顶层）
python3 -S -m examples.mirroropd.research native_operators.run_study --help
python3 -S -m examples.mirroropd.research offline_fkl.p0_base_study --help
python3 -S -m examples.mirroropd.research offline_fkl.thinking_30b_study --help
python3 -S -m examples.mirroropd.research offline_fkl.plotting --help
python3 -S -m examples.mirroropd.research coherence_plateau.coherence --help
python3 -S -m examples.mirroropd.research diagnostics.tables --help
```

执行实际 GPU 评分、训练、vLLM 采样或依赖 NumPy/PyTorch 的重算时，切换至具备项目依赖的原生 Python 解释器（如 `.venv-vllm028/bin/python`），分布式离线蒸馏训练使用 `torchrun -m examples.mirroropd.launchers.offline_train`。

## Layer 2：公共研究底座

| 目录 / 模块                                                                                                                                                                              | 职责与关键不变量                                                                                                                                                                                                                                                                              |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `core/`（[io.py](core/io.py)、[artifacts.py](core/artifacts.py)、[cache.py](core/cache.py)、[statistics.py](core/statistics.py)、[plotting.py](core/plotting.py)）                       | 严格 JSON 与原子写盘、流式哈希与完整回执（`complete.json`）、内容身份绑定的 `HiddenCache`/`BankHiddenCache`、配对 bootstrap 与 fail-closed `signed_ratio_ci` / `signed_ratio_from_arrays`、全仓统一 `PaperTheme` / `apply_paper_style` / `save_figure` + `fv.audit(fig)` 门禁（纯标准库顶层） |
| `runtime/`（[source.py](runtime/source.py)、[worker_pool.py](runtime/worker_pool.py)）                                                                                                   | 从真实源码快照执行 worker（包含 `verl/` 与 `examples/mirroropd/paths.py`，保持外部数据与模型隔离）；纯标准库顶层多卡 `spawn` 监管、设备绑定、`exclusive_lock` 与二次 LPT 调度                                                                                                                 |
| `backends/`（[hf.py](backends/hf.py)、[params.py](backends/params.py)）                                                                                                                  | 统一 HF FP32/BF16 加载与三条注意力路径（单条因果 FP32、右填充批推理、1D FA2 变长打包），整合 Qwen3 `rotary_base` 与 `mirror_efficient_fp32`；规范 FP32/FSDP2 参数 IO、tied-head 去重与冲突检验、`inspect_fsdp_adamw_preconditioner`、流式 SVD 与 `Metric`                                     |
| `backends/` 词表与 JVP（[vocab.py](backends/vocab.py)、[_vocab_triton.py](backends/_vocab_triton.py)、[qwen3_jvp.py](backends/qwen3_jvp.py)、[_jvp_triton.py](backends/_jvp_triton.py)） | 全词表分布、KL/行为分与分块 FP64 GN Hessian 算子；Qwen3 解析前向切向量引擎（JVP）；CUDA 下按需懒加载 Triton 融合内核加速 `fp32_fast`                                                                                                                                                          |
| `backends/` vLLM 热更（[vllm_rollout.py](backends/vllm_rollout.py)、[_vllm_worker.py](backends/_vllm_worker.py)）                                                                        | 常驻 vLLM rollout 后端，锁定 IEEE FP32 算术与有效 FP32 HF 启动目录，支持行分块 GPU FP64 权重热更、采样键校验与 CUDA graph 往返一致性                                                                                                                                                          |

## Layer 3：活跃研究专题

| 研究专题                     | 活跃模块与命令                                                                                                                                                                                                  | 主要用途                                                                                                                                 | 文档入口                                                                     |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `studies/offline_fkl/`       | `p0_base_study`、`thinking_30b_study`、`plotting`（`__main__` + `_data` + `fig1`–`fig6` 六张规范主图）                                                                                                          | 声明式 P0 Base 与 Thinking-30B 离线预热/来源切换规格（复用 `launchers/study_runner.py`）、统一累计学习率时间 $\tau$ 加载器与一键规范出图 | [离线预热实验总览](../docs/experiments/offline-fkl-warmup/README.md)         |
| `studies/native_operators/`  | `run_study`、`stage_{calibrate,operators,cross_eval,response,chord}`、`operators`、`chord_analysis`、`stats`（严格纯 NumPy）、`jvp_scoring`、`response_engine`、`pair_registry`、`_constants`、`_orchestration` | 与 `offline_fkl` 完全解耦的原生闭环算子标定、多卡交叉评分、响应测量与弦扫描研究引擎                                                      | [Paper 1 理论总览](../docs/paper/paper1-offline-warmup-opd/theory/README.md) |
| `studies/coherence_plateau/` | `coherence`、`token_analysis`、`optimizer_replay`                                                                                                                                                               | 相干度测量与批加权杠杆、token 级梯度/logit 解剖、单 outer 优化器动量重放探针                                                             | [前缀反馈与平台](../docs/experiments/rollout-policy/prefix-feedback.md)      |
| `studies/diagnostics/`       | `pipeline_analysis`、`policy`、`tables`、`inventory`、`logs`、`raw_rollouts`                                                                                                                                    | 训练步时与 CUDA decode trace 汇总、policy 运行对比、实验清单、本地日志刷新表与通用 rollout UID 审计                                      | [实验维护说明](../docs/experiments/维护说明.md)                              |

八个已完结的 2026-10/11 历史研究域及已退役脚本永久锚定于 Git 历史（基线提交 `ff7b2ecd0` 与本次重构提交前），代码树下零 `legacy/` 目录、零兼容转发壳。

## 验证

研究侧与主线发射器 CPU 回归测试集中在 `tests/examples/`（全部以 `_on_cpu.py` 命名，覆盖架构守卫、`launchers/`、`core`/`runtime`/`backends`、`offline_fkl`、`native_operators`、`coherence_plateau` 与 `diagnostics`）：

```bash
CUDA_VISIBLE_DEVICES='' .venv-vllm028/bin/pytest -q tests/examples/test_architecture_on_cpu.py tests/examples/launchers tests/examples/research
```

CPU 单测覆盖零后端 CLI 发现、源码快照隔离、纯 NumPy 传递隔离、参数 tying 与缓存身份、算子数值等价契约与恢复逻辑；真实模型数值标定与多卡性能验收仍由对应 GPU 入口执行。
