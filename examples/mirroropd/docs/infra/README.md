# Infra 工程总览

本目录维护 MirrorOPD 的训练运行、推理与对齐边界、算子与端到端性能、离线评测与判分、模型接入及维护规范。科学实验结论由[研究正文](../experiments/README.md)维护，具体参数与评测协议见[设置参考](../settings/README.md)。

## 当前推荐栈与实测基线（2026-12-07）

新训练与消融默认采用 **原生执行（无 TII）+ `precompute_fused` + `least_inflight` 路由**，具体为：
- **Actor / Teacher**：`forward_implementation=native`，full-vocab 默认 `backend=precompute_fused`（`robust_prox` 系列使用 Triton FP32、词表块 `B=4096`），`ppo_max_token_len_per_gpu=65536`、`token_chunk_size=512`。
- **Rollout**：`FLASH_ATTN`、`routing_policy=least_inflight`；仅在明确需要严格训练/推理逐位一致时开启 TII（`vllm_aligned` + `TRITON_ATTN` + `head_dtype=float32`）。
- **离线评测与判分**：8×H800 DP 生成可开 FP8 KV 提速（正式报告主表仍按 BF16 复核），CPU 判分默认 32 进程复用进程池与多进程验证。

| 核心主题 | 唯一主入口 | 核心实测参考 |
| :--- | :--- | :--- |
| **训练运行与环境** | [training/README.md](training/README.md) / [运行指南](training/runtime.md) | 8×H800 `shared_sync` 配置、环境变量与启动/恢复合同 |
| **Full-vocab 算子** | [operators.md](performance/full-vocab/operators.md#2026-12-07h800-robust_prox-与-vllm_aligned-实测) | `robust_prox` Triton FP32+B=4096 提速 **4.86×–6.55×**；`native FA2` vs `vllm_aligned` **1.95×** |
| **8×H800 训练外环** | [training.md](performance/full-vocab/training.md#paired-outer-20261207) | 5 组 2-outer 对照：`rprox_opt_native_fast` Outer 2 **326.06s**（较 legacy TII **2.33×**） |
| **离线评测与判分** | [checkpoint-evaluation/README.md](performance/checkpoint-evaluation/README.md#2026-12-07h800-离线评测与-387-cpu-判分优化) | 8 卡 FP8 评测 **21.25 min**（**8.16×**）；CPU 判分 **30.3×–38.7×** |
| **Sampled vs Full-vocab** | [sampled-full/README.md](performance/sampled-full/README.md) | 原生最优（含 `use_fused_kernels` / `anchor` / `behavior_logprob`）公平对照方案 |

## 按模块导航

| 模块 | 职责与主文档 |
| :--- | :--- |
| **训练启动与调度** | [training/README.md](training/README.md)（入口索引、[runtime.md](training/runtime.md)、[launch.md](training/launch.md)、[optimizers.md](training/optimizers.md)、[资产准备](training/资产准备.md)） |
| **性能与资源** | [performance/README.md](performance/README.md)（全栈基线、有效/历史/待重测清单、专项与历史归档） |
| **Rollout 与模型来源** | [rollout/README.md](rollout/README.md)（[使用说明](rollout/usage.md)、[统一语义](rollout/semantics.md)、[支持范围](rollout/support.md)、[重复检测](rollout/repetition-detection.md)） |
| **离线评测与判分** | [evaluation/README.md](evaluation/README.md)（[评估包合同](../../../../verl/trainer/evaluation/README.md)、[判分器与依赖](evaluation/判分器与依赖.md)、[LCB 隔离验收](evaluation/lcb/2026-10-22-隔离判分器使用与验收.md)） |
| **数值、算子与 TII** | [numerics/README.md](numerics/README.md)（[优化对照](numerics/optimization/README.md)、[Train-Inference 一致性](numerics/train-inference/README.md)） |
| **架构与模型兼容** | [architecture/README.md](architecture/README.md)（[代码走读](architecture/代码走读.md)、[接口迁移](architecture/runtime-migration.md)）、[model-compatibility/README.md](model-compatibility/README.md) |
| **仓库维护** | [maintenance/README.md](maintenance/README.md)（[工作区规范](maintenance/workspaces.md)、[工程历史](maintenance/history.md)） |

## 证据口径

- **分层验证**：CPU oracle、CUDA 误差、8 卡短测与正式长程训练各自提供不同层面的证据，不互相替代。
- **环境入口**：vLLM 0.28 部署与 CUDA 13 forward-compat 见[部署说明](../../../../meituan/README.md#python-与-vllm-028-环境)（本机验证环境 `.venv-vllm028`）。
- **基准隔离**：所有 Infra 基准与微基准仅输出 `console` 与本地 JSON，不上传 SwanLab。
