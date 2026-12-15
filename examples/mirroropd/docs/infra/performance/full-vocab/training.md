# Full-vocab 训练性能

本页维护 MirrorOPD 端到端训练外环的当前性能基线、阶段瓶颈拆解（`reuse=1` vs `reuse=16`）与早期跨模型参照；计时与显存口径见[测量方法](methodology.md)，算子微基准见[算子性能](operators.md)。

## 学习率扫描的 30 轮实测与原始序列回放（2026-12-15）

Qwen3-1.7B ← Qwen3-4B-Instruct-2507，8×H800。使用全词表 FKL、每轮 256 题、每轮 16 次优化器更新，共 240 次更新。训练生成上限为 16,384 token。两组都使用 `vllm_aligned`、`TRITON_ATTN` 和 `precompute_fused`。每卡动态组批上限为 32,768 token，词表分块为 256 token。每轮保留原始 rollout，保存模型和恢复状态，下一份完整检查点提交后才清理旧优化器。

| 学习率                                        | 回答 token | 外环合计 s | 学生更新 s | 生成流水线 s | 教师前向与传输 s | 保存 s | 固定前缀评测 s | 更新 s/百万回答 token |
| --------------------------------------------- | ---------: | ---------: | ---------: | -----------: | ---------------: | -----: | -------------: | --------------------: |
| [1e-5](data/packing-20261215/packing-1e5.csv) | 27,433,770 |     10,336 |      5,756 |        4,145 |              140 |    150 |            125 |                 209.8 |
| [1e-4](data/packing-20261215/packing-1e4.csv) | 31,030,619 |     11,516 |      6,723 |        4,326 |              169 |    151 |            125 |                 216.7 |

学生更新占外环 55.7%–58.4%，生成占 37.6%–40.1%。`rollout_batch` 计时包含在生成流水线内。每百万 token 用原始回答总数作分母，包含全部 16 次复用的更新耗时。1e-4 的回答总量多 13.1%，外环时间多 11.4%。仅依据两条训练轨迹的总时间比较实现速度会混入输出长度差异。

1e-5 的第十轮，[八卡功耗与利用率采样](data/packing-20261215/gpu-sample.csv)与训练日志显示，生成剩余数在 00:42:22、00:43:22、00:44:23、00:45:23 依次为 171、85、19、5。00:41:25 至 00:42:25 八卡平均利用率 100%，单卡功耗均值 353 W。00:45:10 至 00:46:10 八卡平均利用率降至 47.4%，功耗均值降至 154 W。00:46:30 至 00:52:25 更新阶段的平均利用率为 98.5%，功耗均值 645 W。生成末尾存在长回答拖尾，更新阶段持续占满 GPU。利用率不能直接换算成计算效率。

<a id="更新-token-数与-actor-耗时"></a>

### 动态组批上限的 CPU 回放

回放器（`../../../../benchmarks/profile/replay_packing.py`）逐条验证 7,680 份压缩记录的内容摘要、回答长度、mask 和行为概率长度、提交轮次与模型版本，再按实际训练 UID 取回每轮序列。使用训练时相同的长度工作量函数、等数 DP 划分和同步微批数约束。30 轮的每卡最小及最大总 token 均与训练日志一致。下表为每卡累计微批数，包含每轮 16 次复用。

| 学习率 | 上限 32,768 | 上限 49,152 | 上限 65,536 |
| ------ | ----------: | ----------: | ----------: |
| 1e-5   |       2,000 |       1,296 |         960 |
| 1e-4   |       2,416 |       1,536 |       1,120 |

较大的组批上限能减少前向、反向与梯度同步调用次数。理论调用次数下降 35%–54%，参与计算的 token 总量不变。实际收益受激活显存、通信、词表分块和算子效率影响。优先在相同的长批次比较 49,152 与 32,768，再评估 65,536。保留行为概率与原始回答，核对峰值显存、梯度、实际更新和每百万 token 耗时。生成与训练共用显存，较大的 KV 缓存和更大的词表分块叠加时已有显存溢出的记录。

### 指定更新点保存与进度

`trainer.update_budget.save_at` 可指定累计优化器更新列表，例如 `[32, 80, 160, 240]`。显式列表替代 `save_every` 周期，终点始终触发保存。默认仍按原周期保存。复用轮数在每个边界前截断，上述四点均为 16 的整数倍，沿用原有外环划分。选择这些点可将 15 次提交降为 4 次。按本次平均每次约 10 秒计算，两组各可减少约 110 秒直接保存开销。只保留最新恢复状态时，早停应把选定的停止点设为本次训练终点。继续训练使用已有完整优化器和恢复状态。

预算模式的进度条按已完成的优化器更新计数。旧运行显示的 15/240 来自把外环数与更新预算放在一起，实际进度按 `trainer_state.json`、`snapshot.json` 和训练日志共同核对。模型目录 `global_step_2` 可对应 u32，不能直接把后缀当作更新数。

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

<a id="八卡放置与-chunk-调度消融2026-11-29"></a>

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

<a id="规模与六卡检查"></a>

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
