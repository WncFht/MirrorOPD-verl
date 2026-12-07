# Infra 工程总览

本目录维护 MirrorOPD 的**当前有效工程规范、运行配置、实测性能基线与模块契约**。科学实验结论由[研究正文](../experiments/README.md)维护，公共参数与评测口径见[设置参考](../settings/README.md)；已过时的阶段性诊断、10/11 月旧栈测量与一次性接入流水账已统一归档至[工程历史归档](../archive/engineering/README.md)。

## 当前默认栈（单一事实源约定）

- **配置唯一事实源**：[运行指南](training/runtime.md)（标准训练默认采用 **`native FLASH_ATTN` + `least_inflight` 路由 + `precompute_fused`**，`robust_prox` 使用 Triton FP32、词表块 `B=4096`；TII 仅作严格逐位对齐诊断选项）。
- **基准隔离约定**：所有 Infra 基准与微基准仅输出 `console` 与本地 JSON，禁止上传 SwanLab。

## 一次 Outer 的执行全景（`shared_sync` 8×H800）

1. **Rollout 生成**：8 个 TP=1 vLLM 副本（`least_inflight` 负载均衡 + `FLASH_ATTN`）生成整批回答，完成后释放推理显存。
2. **Teacher 评分**：同一 8 卡池加载冻结 teacher 做 FSDP2 前向并卸载——`full_vocab` 仅传 BF16 hidden states；`sampled` 传标量 log-prob。
3. **Actor 更新**：FSDP2 actor 恢复参数/优化器，按 `reuse` 次数（典型为 1 或 16）循环更新 student；`reuse=16` 下此阶段占总耗时 **~64%**，是当前第一大热点。
4. **权重同步与评测**：将更新后的 student 权重同步回 8 个 vLLM 副本；离线 checkpoint 评测与 CPU 判分独立运行，不阻塞主训练环。

## 核心文档导航

| 主题                | 唯一主入口                                                                                                                | 当前核心基线                                                                                                                   |
| :------------------ | :------------------------------------------------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------- |
| **训练启动与环境**  | [training/README.md](training/README.md) / [运行指南](training/runtime.md)                                                | 8×H800 `shared_sync` 参数、`RUN_DIR`/`CHECKPOINT_DIR` 与恢复合同                                                               |
| **Full-vocab 算子** | [operators.md](performance/full-vocab/operators.md#2026-12-07h800-robust_prox-与-vllm_aligned-实测)                       | `robust_prox` Triton FP32+B=4096 提速 **4.86×–6.55×**；`native FA2` vs `vllm_aligned` **1.95×**                                |
| **8×H800 训练外环** | [training.md](performance/full-vocab/training.md#paired-outer-20261207)                                                   | `rprox_opt_native_fast` Outer 2 **326.06s**（较 legacy TII **2.33×**）                                                         |
| **Sampled vs Full** | [sampled-full/README.md](performance/sampled-full/README.md)                                                              | `sampled_opt_fused_triton` actor **105.2 s/Mtok**（较 `full_fast` 快 **1.51×**；整轮 Outer 2 同处 `316–326s`）                 |
| **离线评测与判分**  | [checkpoint-evaluation/README.md](performance/checkpoint-evaluation/README.md#2026-12-07h800-离线评测与-387-cpu-判分优化) | 8 卡 FP8 KV **21.25 min**（**8.16×**）；CPU 判分 **30.3×–38.7×**                                                               |
| **Rollout 与语义**  | [rollout/README.md](rollout/README.md)                                                                                    | 来源语义、支持边界、重复检测                                                                                                   |
| **评测与 LCB 隔离** | [evaluation/README.md](evaluation/README.md)                                                                              | [评估包合同](../../../../verl/trainer/evaluation/README.md)、[LCB 隔离验收](evaluation/lcb/2026-10-22-隔离判分器使用与验收.md) |
| **数值与一致性**    | [numerics/README.md](numerics/README.md)                                                                                  | 算子数值边界、优化器精度、[TIM 与 TII 历史证据](numerics/train-inference/README.md)                                            |
| **架构与模型兼容**  | [architecture/README.md](architecture/README.md)、[model-compatibility/README.md](model-compatibility/README.md)          | 代码走读、动作空间与模型支持边界                                                                                               |
| **维护与历史归档**  | [maintenance/README.md](maintenance/README.md)、[工程历史归档](../archive/engineering/README.md)                          | 工作区规范、已封存的 10/11 月诊断与旧栈实测                                                                                    |

> 环境部署（vLLM 0.28 + CUDA 13 forward-compat）统一见[部署说明](../../../../meituan/README.md#python-与-vllm-028-环境)（本机验证环境 `.venv-vllm028`）。
