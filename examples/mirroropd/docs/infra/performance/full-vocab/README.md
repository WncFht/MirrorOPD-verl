# Full-vocab 性能

本专题维护 full-vocab KL、MDPO/BPO 与 `robust_prox` 的算子及端到端训练性能。运行配置见[运行指南](../../training/runtime.md)，科学预算见[训练配方](../../../settings/训练设置.md)，数学与实现见[代码走读](../../architecture/代码走读.md)。

## 当前基线与默认选型（2026-12-07）

- **默认执行**：原生 `FLASH_ATTN`（`forward_implementation=native`）+ `routing_policy=least_inflight` + `precompute_fused`（`robust_prox` 系列使用 Triton FP32、词表块 `B=4096`）+ `token_chunk_size=512` + `ppo_max_token_len_per_gpu=65536`。TII 仅作为明确要求逐位一致时的诊断选项。
- **核心依据**：
    - [算子性能](operators.md#2026-12-07h800-robust_prox-与-vllm_aligned-实测)：H800 上 `robust_prox` Triton FP32+B=4096 提速 **4.86×–6.55×**；`native FA2` vs `vllm_aligned` **1.95×**。
    - [8×H800 训练外环](training.md#paired-outer-20261207)：`rprox_opt_native_fast` Outer 2 **326.06s**（较 legacy TII **2.33×**）；`fkl_opt_native` **401.27s**（token 归一化 **2.34×**）。

## 文档分工

| 文档                       | 内容范围                                                                     |
| :------------------------- | :--------------------------------------------------------------------------- |
| [算子性能](operators.md)   | 2026-12-07 H800 head-loss / attention 微基准，以及早期 backend 与容量预算    |
| [训练性能](training.md)    | 2026-12-07 五组 8×H800 outer 配对基线，以及早期 bubble、调度与 IO/reuse 分析 |
| [测量方法](methodology.md) | 固定前缀、自然生成与端到端计时、显存与可比性口径                             |

## 历史结论边界（10/11 月旧栈）

> 以下早期结论基于当时实现（pre-Triton / TII / 4 卡口径），仅供对照边界与历史归因，不替代 2026-12-07 基线：

- **显存容量边界**（[容量预算](operators.md#容量预算)）：`64×7168`、`V=151936` 下完整 FP32 target 约 `259.66 GiB`，因此现有方案只保留 frozen hidden/head 并分块计算。
- **Reuse 与瓶颈转移**：`reuse=1` 时 rollout 占主导（11-29 `opd-bubbles` 中低活跃长尾占 gen ~35.3%）；`reuse=16` 时 `update_actor` 成为第一热点（2026-12-07 `rprox_opt_native_fast` Outer 2 中 `update_actor` 占 **64.0%**，`rollout_batch` 占 **23.8%**）。
- **EOS 与长程诊断**：早期 E55–E57、EOS 候选与融合验收保留在[历史归档](../../../archive/engineering/README.md)。
- **指标与数值口径**：GPU busy / MFU 口径见[利用率口径](../../../archive/engineering/performance/2026-10-22-MFU与利用率口径.md)，日志字段见[指标系统](../../architecture/metrics.md)，数值验证见[验证矩阵](../../numerics/full-vocab/validation.md)。
