# 训练准备、启动与恢复

本目录维护训练资产准备、实验启动入口、8×H800 运行配置与优化器调度。

- **当前默认执行栈**：原生 `FLASH_ATTN`（`forward_implementation=native`）+ `routing_policy=least_inflight` + full-vocab `precompute_fused`（`robust_prox` Triton FP32+B=4096）。TII 仅在明确要求训练/推理逐位一致时作为诊断或历史复现选项启用（见[运行指南](runtime.md#学生与-vllm-的执行对齐)）。
- **端到端性能与算子依据**：见[算子性能](../performance/full-vocab/operators.md)与 [8×H800 训练外环基线](../performance/full-vocab/training.md#paired-outer-20261207)；离线评测见[checkpoint 评测](../performance/checkpoint-evaluation/README.md)。

| 使用场景                  | 入口文档                              | 说明                                                                  |
| :------------------------ | :------------------------------------ | :-------------------------------------------------------------------- |
| **模型与数据准备**        | [资产准备](资产准备.md)               | 模型权重、数学/代码/IF 数据集路径与完整性检查                         |
| **选择预设与启动命令**    | [实验入口](launch.md)                 | 实验编号、方法预设与覆盖参数（以 launcher 实际代码为准）              |
| **8×H800 运行环境与恢复** | [运行指南](runtime.md)                | `shared_sync` 资源分配、环境变量、`RUN_DIR` / `CHECKPOINT_DIR` 与恢复 |
| **优化器与独立 LR 校准**  | [优化器与调度](optimizers.md)         | AdamW / SGD / Muon 配置、LR 校准与队列约定                            |
| **底层执行架构**          | [架构总览](../architecture/README.md) | 跨模块数据流与模块边界                                                |
| **公共参数与评测口径**    | [设置参考](../../settings/README.md)  | 领域默认配方与评测指标说明                                            |

> 早期调度备选与资产迁移背景保留在[工程历史](../maintenance/history.md)；历史迁移命令不作为当前新运行的前置步骤，已有冻结实验继续按其原始源码与配置解释。
