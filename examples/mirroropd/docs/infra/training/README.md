# 准备、启动与恢复

标准训练推荐原生 `FLASH_ATTN`（`forward_implementation=native`）、`routing_policy=least_inflight` 和 `precompute_fused`；`robust_prox` 使用 Triton FP32、词表块 `B=4096`。TII 仅在明确需要训练／推理逐位对齐时使用，适用范围见[运行指南](runtime.md#学生与-vllm-的执行对齐)。性能依据见[算子测量](../performance/full-vocab/operators.md)与[完整 outer 配对](../performance/full-vocab/training.md#paired-outer-20261207)，离线评测见[checkpoint 评测](../performance/checkpoint-evaluation/README.md)。

| 使用任务                               | 入口                                             |
| -------------------------------------- | ------------------------------------------------ |
| 准备和检查模型、数学数据               | [资产准备](资产准备.md)                          |
| 选择预设、方法、领域与覆盖参数         | [实验入口](launch.md)，编号和默认值来自 launcher |
| 配置环境、共享池、日志、保存与恢复     | [运行指南](runtime.md)                           |
| 配置 SGD／Muon、独立 LR 校准与完整队列 | [优化器与调度](optimizers.md)                    |
| 理解跨模块执行                         | [当前架构](../architecture/README.md)            |
| 查询公共参数与评测含义                 | [设置参考](../../settings/README.md)             |

旧调度备选、资产迁移和固定状态引擎接入的理由与验收通过[工程历史](../maintenance/history.md)读取。已有冻结实验继续使用其实际源码、资产与协议；历史迁移命令不作为新运行的额外前置步骤。
