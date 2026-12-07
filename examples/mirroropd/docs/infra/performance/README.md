# 工程性能与资源测量

本页汇总当前有效性能基线、历史数据有效性判断与专项入口。所有 Infra 基准与微基准均仅输出 `console` 与本地 JSON，不上传 SwanLab。

## 当前有效基线（2026-12-07）

标准训练采用 **原生执行（无 TII）+ `precompute_fused` + `least_inflight` 路由**（`robust_prox` 系列使用 Triton FP32、词表块 `B=4096`）。TII 仅作为明确要求严格逐位对齐时的诊断/历史复现选项。

| 模块 | 主入口 | 当前实测基线 | 边界与说明 |
| :--- | :--- | :--- | :--- |
| **Full-vocab 算子** | [operators.md](full-vocab/operators.md#2026-12-07h800-robust_prox-与-vllm_aligned-实测) | `robust_prox` Triton FP32+B=4096 提速 **4.86×–6.55×**；`native FA2` vs `vllm_aligned` **1.95×** | 单算子口径，不能直接等比外推为整轮 outer 提速 |
| **8×H800 训练外环** | [training.md](full-vocab/training.md#paired-outer-20261207) | `rprox_opt_native_fast` Outer 2 **326.06s**（较 legacy TII **2.33×**）；`fkl_opt_native` **401.27s**（token 归一化 **2.34×**） | 含真实 `response_tokens` 差异；`reuse=16` 下 `update_actor` 占 64.0% |
| **离线评测与判分** | [checkpoint-evaluation/README.md](checkpoint-evaluation/README.md#2026-12-07h800-离线评测与-387-cpu-判分优化) | 8×H800 FP8 KV 评测 **21.25 min**（**8.16×**）；CPU 判分 **30.3×–38.7×** | FP8 KV 用于开发期快速筛选，正式主表以 BF16 为准 |
| **训练运行配置** | [runtime.md](../training/runtime.md) | 8×H800 `shared_sync` 推荐 YAML、显存预算与恢复合同 | 历史冻结 run 保持原 resolved config，不回写 |

## 历史数据有效性与待重测清单

| 状态 | 范围与入口 | 结论与后续动作 |
| :--- | :--- | :--- |
| **有效（当前基线）** | [operators.md](full-vocab/operators.md)、[training.md](full-vocab/training.md#paired-outer-20261207)、[checkpoint-evaluation/README.md](checkpoint-evaluation/README.md) | 2026-12-07 实测，直接作为当前默认配置与工程参考 |
| **待重测** | [sampled-full/README.md](sampled-full/README.md) | 需在原生非 TII 下分别把 `sampled`（`use_fused_kernels` + `torch.compile` + 更大 `budget`）与 `full_vocab` 优化到各自上限，并显式计入 `anchor` 与 `behavior_logprob` 成本 |
| **按需重测** | `sym_kl` / `deadzone_smooth`（[directional.py](../../../../../verl/trainer/distillation/directional.py)） | 暂未实现 Triton `precompute_fused` 内核；若后续大规模采用，再补齐内核并实测 |
| **历史快照（已过时）** | 下方“历史归档”中的 10/11 月笔记 | 保留原始负例、推导与版本上下文；吞吐、容量与旧默认值已不再代表当前栈，不可直接用于新实验 |

## 专项参考

- [Prefix 与 GPU 执行](prefix-execution.md)：长尾 bubble 拆解、放置策略、hidden/IPC 传输与池化交接。
- [Token budget](token-budget/README.md)：16K / 64K / 96K 微批预算、`reuse` 与生成长尾关系。
- [验证资源](inference/validation-resources.md)：推理并发估计、显存边界与早期调度基线。
- [固定谱优化器加速](spectral/固定谱优化器加速.md) / [全层谱计算调研](spectral/2026-11-12-全层谱计算加速调研.md)：谱优化器专项成本（不可外推为常规训练吞吐）。
- [Full-vocab 测量方法](full-vocab/methodology.md) / [Full-vocab 导航](full-vocab/README.md)：固定前缀、自然生成与端到端计时口径规范。

<a id="历史测量与调研"></a>

## 历史归档（10/11 月旧栈记录）

> 以下旧日期文档因保留了早期负例、推导或被研究正文引用而留存原路径，顶部均已标注替代入口；**新实验请勿从此处抄录默认参数**。

| 专题 | 归档笔记 | 保留价值 |
| :--- | :--- | :--- |
| **训练与资源** | [训练／验证实测（10-22）](2026-10-22-训练与验证性能实测.md)、[batch 调优（10-22）](2026-10-22-批量大小与GPU利用率调优.md)、[MFU 口径（10-22）](2026-10-22-MFU与利用率口径.md)、[E15 资源分析（10-23）](2026-10-23-E15训练Rollout资源分析.md) | 早期四卡对照、batch/FLOPs 推导与设备采样基点 |
| **单模型推理** | [参数选择实测（10-27）](2026-10-27-学生模型推理性能与参数选择.md) | 早期模型与推理引擎参数筛查 |
| **Rollout 专项** | [Token 融合热点（11-01）](inference/2026-11-01-Token融合热点与并发测量.md)、[重复误停回放（10-30）](inference/2026-10-30-重复停止参数回放与误停分析.md)、[提前停止调研（10-30）](inference/2026-10-30-验证提前停止方案与实现调研.md) | 融合热点、TP 拓扑与误停负例（未实现方案不作已验证收益） |
| **Full-vocab / EOS** | [MDPO 长程诊断（10-31）](full-vocab/2026-10-31-MDPO长程训练与验证耗时诊断.md)、[EOS 权衡（11-01）](full-vocab/2026-11-01-EOS精度与速度权衡.md)、[EOS 融合验收（11-01）](full-vocab/2026-11-01-EOS融合实现与训练验收.md) | 融合前慢路径定位、EOS 数值边界与配对验收 |
