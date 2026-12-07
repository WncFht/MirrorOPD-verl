# Sampled token 与 Full-vocab 的公平性能对照

本页维护 `sampled` 与 `full_vocab` 两条蒸馏链路在 **原生非 TII（`native FLASH_ATTN` + `least_inflight`）** 下的公平对照方案与实测状态。科学结论见[研究正文](../../../experiments/learning-signal/sampled-full.md)，统一测量口径见[测量方法](../full-vocab/methodology.md)。

> **当前状态（2026-12-08）**：`sampled` 链路（`use_fused_kernels`、`use_torch_compile`、更大 `budget` 及 `behavior`/`anchor` 开关）已完成代码打通与基准接入，**待在 8×H800 上完成与 `full_vocab` 的配对实测**。历史 E14/E15（8×A100 `precompute` vs legacy `sampled`）仅作早期参照，不代表当前优化栈。

## 为什么直接拿默认配置比不公平？

1. **入口必须对齐（排除 legacy PPO 开销）**：若 `sampled` 走 legacy `vanilla` / `token_is`（`objective=None`），训练循环会额外执行 `_compute_old_log_prob` 与 `_compute_advantage`；公平对照须统一走 `_uses_mirror()` 入口（如 `mdpo --estimator sampled/full_vocab`）。
2. **各自吃到最优工程上限**：
    - **`full_vocab` 最优**：因 `head callback` / FSDP hook 限制，`use_fused_kernels` 与 `use_torch_compile` 保持 `False`，靠 **`precompute_fused` + `token_chunk_size=512` + `ppo_max_token_len_per_gpu=65536`** 提速（已实测 `rprox_opt_native_fast` Outer 2 `326.06s`）。
    - **`sampled` 最优**：`enable_full_vocab=False`，不受 full-vocab hook 限制，可开启 **`use_fused_kernels=True`、`use_torch_compile=True` 及更大的 `ppo_max_token_len_per_gpu`**（省去 teacher hidden 缓存与全词表 head 激活）。
3. **必须显式拆分 `behavior_logprob` 与 `anchor` 成本**：

| 维度                                                    | `full_vocab`                                      | `sampled`                                                         |
| :------------------------------------------------------ | :------------------------------------------------ | :---------------------------------------------------------------- |
| **`behavior_logprob`**（rollout `calculate_log_probs`） | loss 不依赖，可关闭                               | sampled MDPO / `token_is` 必需，需在 vLLM 开启并回传              |
| **`anchor`**（近端约束）                                | head-loss 内联合计算（H800 `N=8192` 仅多 ~40 ms） | 若需独立 `ref_log_prob` / `old_log_probs`，会多一次全序列 forward |

## 8×H800 对照矩阵（原生非 TII，`batch=256, reuse=16`）

统一使用 [benchmark_training_outer_8gpu.py](../../../../benchmarks/full_vocab/benchmark_training_outer_8gpu.py)（仅 `console` 与本地 JSON，不上传 SwanLab），Qwen3-1.7B student + Qwen3-4B teacher、`max_response_length=16384`：

| 组别                                       | 链路与配置重点                                                                                 | 状态                                        |
| :----------------------------------------- | :--------------------------------------------------------------------------------------------- | :------------------------------------------ |
| `rprox_opt_native_fast` / `fkl_opt_native` | `full_vocab` 最优（`precompute_fused`/512、`budget=65536`）                                    | **已完成**（Outer 2 `326.06s` / `401.27s`） |
| `sampled_opt_native`                       | `sampled` 原生最优（`use_fused_kernels` / `torch.compile` / 大 `budget` + `behavior_logprob`） | 待实测                                      |
| `sampled_opt_anchor`                       | `sampled` 原生最优 + `anchor`（对照额外 forward 成本）                                         | 待实测                                      |

## 验收与记录口径

- **工作量对照**：必须同步记录 `rollout/response_tokens`、`micro_batch` 数、`use_fused_kernels` / `use_torch_compile` 开关、是否执行 `old_log_prob` / `ref_log_prob` / `calculate_log_probs`。
- **分阶段计时**：分别对比 `rollout_batch`、`teacher`、`update_actor`（含子阶段拆解）与 `outer_step`，不以“参数 delta 逐元素一致”作为不同估计器的验收条件。
