# Full-vocab 算子性能与容量

本页维护 full-vocab head-loss（投影、目标、归约与一阶 VJP）及 attention/block 级算子性能与显存容量边界；端到端训练外环见[训练性能](training.md)，计时与显存口径见[测量方法](methodology.md)，数值实现见[算子走读](../../architecture/full-kl-kernel-walkthrough.md)。

<a id="2026-12-07h800-robust_prox-与-vllm_aligned-实测"></a>

## 2026-12-07：H800 `robust_prox` 与 `vllm_aligned` 实测

![2026-12-07 H800 robust_prox 与 vllm_aligned 实测](figures/h800-operators-20261207.png)

证据目录：`runs/infra-bench-20261207/operators/`（`robust_prox_4096.json`、`robust_prox_8192.json`、`vllm_aligned.json`、`vllm_aligned_op_breakdown.json`）。复算入口：[benchmark_robust_prox_cuda.py](../../../../benchmarks/full_vocab/benchmark_robust_prox_cuda.py) 与 [benchmark_vllm_aligned_cuda.py](../../../../benchmarks/full_vocab/benchmark_vllm_aligned_cuda.py)。

### `robust_prox`：Streaming vs Triton 融合（FP32 + `B=4096`）

输入 hidden/head 为 BF16，logits 与归约为 FP32，词表 `V=151,936`，student/teacher hidden 为 `2048/2560`；下表比较相同输入的 `streaming` 与 `fused512`（`token_chunk_size=512`，Triton 词表块 `B=4096`，CUDA event 中位数）：

| Token 行数 | Objective     | Anchor | Streaming（ms） | Triton fused512（ms） |       加速 |
| ---------: | :------------ | :----- | --------------: | --------------------: | ---------: |
|       4096 | `rprox_renyi` | 有     |          254.15 |                 52.31 | **4.859×** |
|       4096 | `rprox_renyi` | 无     |          177.26 |                 32.29 | **5.490×** |
|       4096 | `rprox_fkl`   | 有     |          231.63 |                 47.60 | **4.866×** |
|       4096 | `full_tv`     | 无     |          184.12 |                 29.90 | **6.158×** |
|       4096 | `full_eopd`   | 有     |          263.44 |                 49.51 | **5.321×** |
|       8192 | `rprox_renyi` | 有     |          534.32 |                101.95 | **5.241×** |
|       8192 | `rprox_renyi` | 无     |          355.13 |                 62.32 | **5.698×** |
|       8192 | `rprox_fkl`   | 有     |          491.04 |                 92.66 | **5.299×** |
|       8192 | `full_tv`     | 无     |          376.89 |                 57.55 | **6.548×** |
|       8192 | `full_eopd`   | 有     |          552.92 |                 96.54 | **5.728×** |

- **精度范围**：相对 streaming，loss 绝对误差 `3.58e-7`–`2.80e-6`，hidden 梯度相对 L2 `4.10e-4`–`5.63e-4`，head 梯度相对 L2 `3.24e-4`–`7.31e-4`。
- **与 `reverse_kl` 对比**：同文件另记有 `reverse_kl precompute_fused`（`N=4096/8192` 为 `45.15 / 87.76 ms`）；无 anchor 的 `rprox_renyi` 与 `full_tv` 已更轻量，各目标 head-loss 在 `N=8192` 下仅差 ~10–40 ms。

### `vllm_aligned` vs `native FA2`（单层前反向）

测试序列 `[16384, 1024×7]`（共 23,552 tokens）。`Optimized aligned` 相对 `Legacy aligned` **前向 0-bit-diff**（梯度 `dx_rel_l2=4.06e-4`）；`Native FA2` 为非 TII 默认路径：

| 路径              | 耗时（ms） | 相对 Legacy | Allocated 峰值（MiB） |
| :---------------- | ---------: | ----------: | --------------------: |
| Legacy aligned    |      54.18 |      1.000× |                6416.3 |
| Optimized aligned |      48.05 |      1.128× |                6692.3 |
| **Native FA2**    |  **27.77** |  **1.951×** |            **3658.1** |

分算子拆解中，**Attention 前反向（`24.35 ms` vs `12.40 ms`）** 与 **SiLU（`5.39 ms` vs `2.38 ms`）** 是 `aligned` 慢于 `native FA2` 的主要来源（Norm `3.46 vs 2.84 ms`、QKV `1.86 vs 1.61 ms`、Gate/up `5.72 vs 5.14 ms`）。

<a id="容量预算"></a>

## 全词表容量预算

设全局有效预测行数为 $N$、词表大小为 $V$、师生 hidden 宽度为 $d_T, d_s$、head token chunk 为 $C$、元素字节数为 $b$：

$$
M_{H_T}=Nd_Tb,\qquad M_{W_T}=Vd_Tb,\qquad
M_{\mathrm{dense}}=NVb,\qquad M_{\mathrm{tile,FP32}}=4CV.
$$

以 64 条满长回答（$7168$ 有效位置，$V=151,936, d_T=d_s=1536$）为例：

| 对象                            |                    容量 | 说明                                        |
| :------------------------------ | ----------------------: | :------------------------------------------ |
| BF16 teacher hidden             |                1.31 GiB | 全局 payload（按样本存 CPU/TQ，不常驻 GPU） |
| BF16 teacher head               |                0.43 GiB | 每个持有完整 head 的 actor rank             |
| BF16 完整 logits / FP32 target  | 129.83 / **259.66 GiB** | 因此不能物化完整 $N \times V$ 中间图        |
| 单份 FP32 token tile（$C=512$） |                0.29 GiB | `precompute_fused` 将词表工作区限制在单块内 |
| FP32 student head 梯度累计      |                0.87 GiB | 完整 head 工作缓冲                          |

> 一般 `benchmark_full_kl.py` 仍可作为异构 teacher 词表（如 Polaris `hidden=3584, vocab=152064`）与各 backend 的单卡复测入口。

<a id="legal-vocab-layout"></a>
<a id="precompute-20261026"></a>
<a id="聚合与未来信用复测2026-11-04"></a>
<a id="opd-endpoint-融合"></a>
<a id="mdpo-bpo-target-与诊断融合"></a>

## 历史算子里程碑与证据索引（10/11 月旧栈）

> 以下早期结论基于当时实现与模型尺寸（多数为 `d=1536`），保留原始数据索引供因果溯源，不再展开长篇过程描述：

| 里程碑（日期）                           | 核心结论与约束                                                                                                                                                                | 原始证据                                                                                                                                                                       |
| :--------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **合法词表裁剪 GEMM 退化（2026-11-24）** | 将词表裁剪至紧凑 `151,669` 行会破坏 GEMM 对齐导致耗时增 ~36%；补齐至 128 倍数（`151,680`）可恢复 `nvjet` 高效内核，value-only 评估应走 `score_rkl_rows`                       | [kl-layout-20261124.json](data/kl-layout-20261124.json)、[kl_layout_probe.py](../../../../research/studies/off_policy/kl_layout_probe.py)                                      |
| **公共执行与连续分块（2026-11-04）**     | 消除短回答边界小 GEMM，64-token 短回答启用 future 时融合 finish 将 head 耗时从 `41.04 → 12.88 ms`；4096 token 下 `precompute_fused` 为 `26.72 ms`（`precompute` `165.59 ms`） | [kl-execution-20261104](data/kl-execution-20261104/manifest.json)、[aggregate-future-20261104](data/aggregate-future-20261104/validation.json)                                 |
| **R1 / OPD endpoint 融合（2026-10-30）** | `N=32768, chunk=512` 下 `precompute` → `fused`：`287.79 → 162.68 ms`（`1.77×`）；主要省去逐元素归一化与 logits 梯度 kernel                                                    | [head-chunk-n32768.png](figures/review-004/head-chunk-n32768.png)、[review-004](data/review-004/kernel/benchmark.json)                                                         |
| **Precompute 四 backend（2026-10-26）**  | 相对 `dense` 显存降 ~76%（`12.55 → 3.01 GiB`），`precompute_fused` 进一步降到 `30.74 ms / 2.57 GiB`                                                                           | [precompute-20261026](data/precompute-20261026/benchmark.json)                                                                                                                 |
| **MDPO/BPO target 融合（2026-10-25）**   | Weighted target + 诊断复用优化前→后 `18.78 → 5.90 ms`（早于 10-26 近目标梯度修正）                                                                                            | [full-vocab-performance.json](../../../experiments/teacher-transfer/optimizer-precision/mechanism/data/full-vocab-performance.json)                                            |
| **EOS 候选与融合验收（2026-11-01）**     | 保留 EOS 小信号局部高精度；两卡固定输入 actor 中位耗时 `34.45 → 11.52 s`                                                                                                      | [EOS 权衡](../../../archive/engineering/performance/2026-11-01-EOS精度与速度权衡.md)、[EOS 验收](../../../archive/engineering/performance/2026-11-01-EOS融合实现与训练验收.md) |
