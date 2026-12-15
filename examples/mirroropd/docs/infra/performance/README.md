# 工程性能与资源测量

本页汇总当前有效性能基线、数据有效性判断与专项入口。所有 Infra 基准均仅输出 `console` 与本地 JSON，禁止上传 SwanLab；历史 10/11 月旧栈测量已集中移至[工程历史归档](../../archive/engineering/README.md)，本页不再展开旧表。

## 当前有效基线（2026-12-07）

| 模块                | 主入口                                                                                                        | 当前实测基线                                                                                                                   | 边界与说明                                                           |
| :------------------ | :------------------------------------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------- |
| **Full-vocab 算子** | [operators.md](full-vocab/operators.md#2026-12-07h800-robust_prox-与-vllm_aligned-实测)                       | `robust_prox` Triton FP32+B=4096 提速 **4.86×–6.55×**；`native FA2` vs `vllm_aligned` **1.95×**                                | 单算子口径，不直接等比外推为整轮 outer 提速                          |
| **8×H800 训练外环** | [training.md](full-vocab/training.md#paired-outer-20261207)                                                   | `rprox_opt_native_fast` Outer 2 **326.06s**（较 legacy TII **2.33×**）；`fkl_opt_native` **401.27s**（token 归一化 **2.34×**） | 含真实 `response_tokens` 差异；`reuse=16` 下 `update_actor` 占 64.0% |
| **离线评测与判分**  | [checkpoint-evaluation/README.md](checkpoint-evaluation/README.md#2026-12-07h800-离线评测与-387-cpu-判分优化) | 8×H800 FP8 KV 评测 **21.25 min**（**8.16×**）；CPU 判分 **30.3×–38.7×**                                                        | FP8 KV 用于开发期快速筛选，正式主表以 BF16 为准                      |

## 数据有效性与待补测清单

| 状态                 | 范围与入口                                                                                                                                                               | 结论与后续动作                                                                                                                                         |
| :------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------- |
| **有效（当前基线）** | [operators.md](full-vocab/operators.md)、[training.md](full-vocab/training.md#paired-outer-20261207)、[checkpoint-evaluation/README.md](checkpoint-evaluation/README.md) | 2026-12-07 实测，直接作为当前默认配置与工程参考                                                                                                        |
| **实测中 / 待补齐**  | [sampled-full/README.md](sampled-full/README.md)                                                                                                                         | 2026-12-08 8×H800 实测完成：`sampled_opt_fused_triton` actor **105.2 s/Mtok**（较 `rprox_opt_native_fast` 快 **1.51×**，整轮 Outer 2 同处 `316–326s`） |
| **按需补测**         | `sym_kl` / `deadzone_smooth`（[directional.py](../../../../../verl/trainer/distillation/directional.py)）；大尺度模型 / Actor 子阶段 profile / rollout 落盘 I/O          | 仅当后续采用对应目标、切换更大模型或深挖 `update_actor`（64%）内部瓶颈时再按需补测                                                                     |
| **已归档（历史）**   | [archive/engineering/performance/](../../archive/engineering/performance/)                                                                                               | 10/11 月旧栈记录（pre-Triton / TII / 4 卡口径），仅供因果追溯，不代表当前性能                                                                          |

## 专项参考

- [Full-vocab 导航](full-vocab/README.md)与[测量方法](full-vocab/methodology.md)：固定前缀、自然生成与端到端计时、显存与可比性口径。
- [Prefix 与 GPU 执行](prefix-execution.md)：长尾 bubble 拆解、放置策略、hidden/IPC 传输与池化交接。
- [Token budget](token-budget.md)：16K / 64K / 96K 微批预算、`reuse` 与生成长尾关系。
- [验证资源](validation-resources.md)：推理并发估计与显存边界。
- [固定谱优化器加速](spectral-optimizer.md)：谱优化器专项成本（不可外推为常规训练吞吐）。
