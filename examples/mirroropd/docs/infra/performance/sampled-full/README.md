# Sampled token 与 Full-vocab 的公平性能对照

本页维护 `sampled` 与 `full_vocab` 两条蒸馏链路在 **原生非 TII（`native FLASH_ATTN` + `least_inflight`）** 下的公平对照方案与 8×H800 实测基线。科学结论见[研究正文](../../../experiments/learning-signal/sampled-full.md)，统一测量口径见[测量方法](../full-vocab/methodology.md)。

![2026-12-08 8×H800 Sampled vs Full-vocab 实测对比](../full-vocab/figures/h800-sampled-vs-full-20261208.png)

## 公平比较的三项前提

1. **入口对齐（排除 legacy PPO 开销）**：若 `sampled` 走 legacy `vanilla` / `token_is`（`objective=None`），训练循环会额外执行 `_compute_old_log_prob` 与 `_compute_advantage`；公平对照统一走 `_uses_mirror()` 入口（`mdpo --estimator sampled/full_vocab`）。
2. **各自优化到工程上限**：
    - **`full_vocab` 最优**：因 `head callback` / FSDP hook 限制，`use_fused_kernels` 与 `use_torch_compile` 保持 `False`，靠 **`precompute_fused` + `token_chunk_size=512` + `ppo_max_token_len_per_gpu=65536`** 提速。
    - **`sampled` 最优**：`enable_full_vocab=False`，不受 full-vocab hook 限制，可开启 **`use_fused_kernels=True`（`--fused-backend triton`）+ `--use-liger` + `budget=65536`**（避免物化 `[N, V]` logits，也不受 `stable_logprobs_triton` 原先 `>14K` token `int32` 偏移溢出限制）。
3. **显式核算 `behavior_logprob` 与 `anchor` 成本**：
    - `behavior_logprob`：sampled MDPO / `token_is` 必需在 rollout 开启 `calculate_log_probs=True`；`full_vocab` 可关闭。
    - `anchor`：在 `_uses_mirror()` 下，sampled 通过 `eta<1` 在 inner 更新前捕获标量 `anchor_scope`；`full_vocab` 在 head-loss 内联合计算（`N=8192` 下有 anchor 仅多 ~40 ms）。

## 8×H800 实测对比（`batch=256, reuse=16, lr=1e-6`）

统一入口为 [benchmark_training_outer_8gpu.py](../../../../benchmarks/full_vocab/benchmark_training_outer_8gpu.py)（`console` + 本地 JSON，不上传 SwanLab），证据位于 `runs/infra-bench-20261207/training-8gpu/<profile>/`：

| Profile                    | 链路与配置                                           | Outer | Response tokens | `rollout_batch` | `update_actor` | `outer_step` | Actor 归一化（`s/Mtok`） |
| :------------------------- | :--------------------------------------------------- | ----: | --------------: | --------------: | -------------: | -----------: | -----------------------: |
| `rprox_opt_native_fast`    | `full_vocab`、`precompute_fused`/512、`budget=65536` |     1 |         430,492 |         150.61s |         79.72s |      237.75s |                    185.2 |
| `rprox_opt_native_fast`    | 同上                                                 |     2 |       1,308,992 |          77.55s |        208.58s |  **326.06s** |                **159.3** |
| `fkl_opt_native`           | `full_forward_kl`、`precompute_fused`/512            |     1 |         461,220 |         176.79s |         83.31s |      291.44s |                    180.6 |
| `fkl_opt_native`           | 同上                                                 |     2 |       1,757,290 |         112.80s |        245.21s |      401.27s |                    139.5 |
| `sampled_opt_native`       | `sampled` unfused、`budget=65536`、`behavior`        |     1 |         460,382 |         151.16s |         56.09s |      236.55s |                    121.8 |
| `sampled_opt_native`       | 同上                                                 |     2 |       1,583,177 |          91.95s |        192.22s |      324.40s |                    121.4 |
| `sampled_opt_fused_triton` | `sampled` + **`triton fused` + `use_liger`**         |     1 |         451,231 |         151.99s |         56.31s |      226.77s |                    124.8 |
| `sampled_opt_fused_triton` | 同上                                                 |     2 |       1,620,512 |         105.46s |    **170.42s** |  **316.56s** |                **105.2** |
| `sampled_opt_anchor`       | `sampled` unfused + **`anchor`（`eta<1`）**          |     1 |         459,692 |         153.91s |         61.61s |      226.84s |                    134.0 |
| `sampled_opt_anchor`       | 同上                                                 |     2 |       1,034,481 |          67.23s |        121.88s |      218.26s |                    117.8 |

## 核心结论

1. **Actor 更新确实更快，但端到端差距远小于“词表大小比”**：
    - 在 Outer 2 上，`sampled_opt_fused_triton` 的 actor 归一化成本为 **`105.2 s/Mtok`**，比 `sampled_opt_native`（unfused，`121.4 s/Mtok`）快 **`1.15×`**，比 `rprox_opt_native_fast`（`159.3 s/Mtok`）快 **`1.51×`**。
    - 但因为两者都要跑完相同的 rollout 与 16 次 Transformer backbone 前反向/FSDP2 offload，在 1.3M–1.6M token 规模下，整轮 Outer 2 总耗时仍同处 **`316s–326s`** 区间（`full_vocab` 并没有因为算全词表而慢出数量级）。
2. **`use_fused_kernels` + `use_liger` 在 `sampled` 下稳定收益**：修复 `monkey_patch.py` 类级别覆盖污染共置 Teacher 的 bug（改为 `types.MethodType` 实例级绑定）后，Triton fused 在 Outer 2 比 unfused `sampled` 实测省下 ~13% 的 per-token actor 时间（且省掉 `[N, V]` logits 峰值）。
3. **`anchor` 成本可控**：在 `_uses_mirror()` 标量 anchor 机制下，`sampled_opt_anchor` 的 Outer 2 归一化 actor 成本为 `117.8 s/Mtok`，与无 anchor 的 `121.4 s/Mtok` 基本持平（Outer 1 因捕获准备多约 `5.5s`）。
