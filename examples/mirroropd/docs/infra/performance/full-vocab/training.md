# Full-vocab 训练性能

本页维护 MirrorOPD 端到端训练外环的当前性能基线、阶段瓶颈拆解（`reuse=1` vs `reuse=16`）与早期跨模型参照；计时与显存口径见[测量方法](methodology.md)，算子微基准见[算子性能](operators.md)。

<a id="paired-outer-20261207"></a>

## 当前基线：五组 8×H800 配对 outer（2026-12-07）

![2026-12-07 8×H800 Outer-2 阶段对比](figures/h800-outer-comparison-20261207.png)

五组均在 8×H800（`shared_sync`）完成 2 outer，`batch_size=256`、`reuse=16`、`lr=1e-6`（共 32 次更新），入口为 [benchmark_training_outer_8gpu.py](../../../../benchmarks/full_vocab/benchmark_training_outer_8gpu.py)（`console` + 本地 JSON，不上传 SwanLab），证据位于 `runs/infra-bench-20261207/training-8gpu/<profile>/`。

| Profile                 | 目标              | Backend / chunk          | 执行                | Budget | Routing          |
| :---------------------- | :---------------- | :----------------------- | :------------------ | -----: | :--------------- |
| `rprox_legacy_tii`      | `rprox_renyi`     | `streaming` / 256        | TII                 |  32768 | `auto`           |
| `rprox_opt_tii`         | `rprox_renyi`     | `precompute` / 256       | TII                 |  32768 | `least_inflight` |
| `rprox_opt_native`      | `rprox_renyi`     | `precompute` / 256       | native `FLASH_ATTN` |  65536 | `least_inflight` |
| `rprox_opt_native_fast` | `rprox_renyi`     | `precompute_fused` / 512 | native `FLASH_ATTN` |  65536 | `least_inflight` |
| `fkl_opt_native`        | `full_forward_kl` | `precompute_fused` / 512 | native `FLASH_ATTN` |  65536 | `least_inflight` |

### Outer 1 / Outer 2 实测（单位：秒）

| Profile                 | Outer | Response tokens | `rollout_batch` | `update_actor` | `outer_step` |
| :---------------------- | ----: | --------------: | --------------: | -------------: | -----------: |
| `rprox_legacy_tii`      |     1 |         438,175 |          246.34 |         131.76 |       386.97 |
| `rprox_legacy_tii`      |     2 |       1,336,189 |          282.17 |         436.02 |       758.18 |
| `rprox_opt_tii`         |     1 |         460,394 |          242.85 |         106.75 |       358.71 |
| `rprox_opt_tii`         |     2 |       1,429,709 |          278.93 |         343.64 |       663.83 |
| `rprox_opt_native`      |     1 |         437,090 |          143.76 |          83.54 |       236.31 |
| `rprox_opt_native`      |     2 |       1,390,848 |           78.51 |         229.13 |       348.88 |
| `rprox_opt_native_fast` |     1 |         430,492 |          150.61 |          79.72 |       237.75 |
| `rprox_opt_native_fast` |     2 |       1,308,992 |       **77.55** |     **208.58** |   **326.06** |
| `fkl_opt_native`        |     1 |         461,220 |          176.79 |          83.31 |       291.44 |
| `fkl_opt_native`        |     2 |       1,757,290 |          112.80 |         245.21 |       401.27 |

### 核心结论与热点拆解

1. **关掉 TII + 原生优化总提速 `2.33×`**：
    - `rprox_opt_tii`（仅去 `streaming` + 加 `least_inflight`）把 Outer 2 `update_actor` 降到 `343.64s`（`1.27×`），但 rollout 仍被 TII 卡在 `278.93s`。
    - `rprox_opt_native` 关掉 TII、切 `native FLASH_ATTN` + `budget=65536` 后，Outer 2 `rollout_batch` 暴降至 `78.51s`（**3.59×**），`outer_step` 降至 `348.88s`（**2.17×**）。
    - `rprox_opt_native_fast` 再叠加 `precompute_fused` + `token_chunk_size=512`，Outer 2 `update_actor` 降至 **`208.58s`**（`2.09×`）、`outer_step` 降至 **`326.06s`**（**2.33×**）。
2. **不同 loss 的端到端耗时主要由回答长度主导**：`fkl_opt_native` Outer 2 的 `response_tokens` 达 `1,757,290`（比 `rprox_legacy_tii` 多 **31.5%**），但 `update_actor` 仍快 **1.78×**（按 token 归一化约 **2.34×**）。
3. **当前热点分布（`rprox_opt_native_fast` Outer 2）**：`update_actor` 占 **64.0%**（16 次重复前反向 + FSDP2 offload/通信）、`rollout_batch` 占 **23.8%**、`teacher`（transfer `1.13s` + forward `6.66s`）占 **2.4%**、`update_weights` 占 **0.3%**。
4. **FSDP2 full-vocab 兼容性**：`use_fused_kernels` 与 `use_torch_compile` 在 full-vocab 路径保持 `False`（前者被 FSDP2 full-vocab / `vllm_aligned` 显式拒绝，后者仅编译未融合 entropy helper）。

## 共享八卡的阶段与生成长尾（`reuse=1`，2026-11-29）

在 `bsud-quicksilver-glrm-7` 8×H800 上以 `batch=64, reuse=1, cap=16384` 运行两轮（[opd_bubbles.py](../../../../benchmarks/profile/opd_bubbles.py)、[时间线图](data/opd-bubbles/gpu-timeline-warm.png)、[汇总](data/opd-bubbles/summary.json)）：

| 阶段/观察                         | Outer 1（含冷启动） |            Outer 2（已预热） |
| :-------------------------------- | ------------------: | ---------------------------: |
| `gen` 等待（含取样与释放）        |             102.68s |                   **62.62s** |
| teacher 上下卡 + hidden forward   |               3.86s |       **2.25s**（仅占 3.2%） |
| actor 更新                        |              14.78s |                    **3.95s** |
| outer 总时间                      |             233.01s |                   **70.16s** |
| `gen` 低活跃气泡（NVML util≤10%） |        503.11 GPU·s | **176.80 GPU·s（占 35.3%）** |

**关键规律**：当 `reuse=1` 时，rollout 的末尾长尾气泡（活跃卡从 8 降到 2 再到 1）是绝对瓶颈（占 gen 35.3%）；当 `reuse=16` 时，`update_actor` 放大为第一热点（64.0%），而 teacher 仅占 2–3%，不应永久拆卡专门留给 teacher。

## 八卡放置与调度结论摘要（2026-11-29）

同机 8×H800 NV8 上比较分阶段 8 卡、共享 8 卡、7+1、6+2、4+4 与完整 teacher 副本（详见[调度实验正文](../../../experiments/rollout-policy/gpu-scheduling.md)）：

- 永久拆分 rollout 卡在 `reuse=16` 更新期间会导致闲置；共享 8 卡时分复用仍是当前默认平衡点。
- 无动态停止时只需生成后一次 teacher hidden forward；在线停止需联合计算双分布与 cohort KV。

<a id="固定输入管线"></a>
<a id="单次更新的完整训练"></a>
<a id="多次复用的完整训练"></a>
<a id="full-kl-与-sampled"></a>
<a id="四卡验证评分串行与固定-22-的完整对照"></a>
<a id="mimo-stage-cost"></a>
<a id="olmo3-stage-cost"></a>

## 早期与跨模型训练成本归档索引（10/11 月旧栈）

> 以下条目保留早期 4 卡 / A100 / 旧栈以及 MiMo 7B、Olmo3 的阶段性实测入口与核心数字；其绝对耗时不可替代上方 2026-12-07 8×H800 基线：

| 专题                                      | 核心观测与结论                                                                                                                                         | 详细来源                                                                                                                                                                            |
| :---------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Actor 固定输入配对（11-04）**           | 短/长/混合长度下 `precompute` → `precompute_fused` 将 actor 耗时降至 `3.48s`（-6.4%）；`benchmark_actor_settings.py` 保留配对复算入口                  | [benchmark_actor_settings.py](../../../../benchmarks/profile/benchmark_actor_settings.py)、[aggregate-future](data/aggregate-future-20261104/validation.json)                       |
| **Reuse 成本对比（`reuse=1` vs `16`）**   | 4 卡 graph 基线 `reuse=1` 下 rollout 占 69.1%；`reuse=16` 下 actor 占 outer 的 74%–80%                                                                 | [budgets 数据](../../../experiments/learning-signal/sampled-full.md)                                                                                                                |
| **Full-KL vs sampled（早期 E14/E15）**    | 8×A100 旧栈中 full actor 略慢但省去 old-log-prob/advantage 阶段后普通 outer 更短；当前原生最优 S vs F 对照见 [sampled-full](../sampled-full/README.md) | [五组 Math 实验对比](../../../experiments/learning-signal/sampled-full.md#five-7-时间成本显存和资源活动)                                                                            |
| **无 teacher 缓存即时 RKL 评分（10-31）** | 单张 H800（128 条 × 2048 token）：Qwen3-1.7B/4B/8B teacher 下整批 16.10s / 24.4s / 37.9s                                                               | [runtime.md](../../training/runtime.md)                                                                                                                                             |
| **MiMo 7B 阶段对照成本（11-04）**         | 4×H800 `batch=128, reuse=16` 下普通轮 `9.72–11.94 min`（actor 占 75%–78%，约 `6000 token passes/s/GPU`）                                               | [stage-cost.png](figures/mimo-stage-20261104-final/stage-cost.png)、[mimo-stage-20261104-final](../../../experiments/teacher-transfer/data/mimo-stage-20261104-final/manifest.json) |
| **Olmo3 E74 训练成本（11-04）**           | 4×H800 `batch=128, reuse=32` 普通轮均值 `1125.83s`（actor `849.90s`，占 75.5%）；全量公共评测耗时远超普通训练轮                                        | [olmo3-e74-20261104](figures/olmo3-e74-20261104-outer24/mimo-stage-cost.png)、[summary.json](../../../experiments/teacher-transfer/data/olmo3-e74-20261104-outer24/summary.json)    |
