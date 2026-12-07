# Full-vocab 算子性能与容量

当前选择先读 [2026-12-07 H800 实测](#2026-12-07h800-robust_prox-与-vllm_aligned-实测)；完整 outer 成本见[五组八卡 profile](training.md#paired-outer-20261207)。下方 10／11 月表保留原版本的形状、数值边界与失败，不代表当前栈吞吐；有效性规则见[性能入口](../README.md#哪些旧数据有效-vs-哪些需要重测)。

本页只比较给定 hidden/head 后的投影、目标、归约与一阶 VJP。真实模型更新与完整训练见[训练性能](training.md)，统计与显存定义见[测量方法](methodology.md)。数值实现及推导由[算子走读](../../architecture/full-kl-kernel-walkthrough.md)维护。

<a id="legal-vocab-layout"></a>

## 合法词表裁剪触发 GEMM 退化（2026-11-24）

[条件 KL 分支实验](../../../experiments/reuse-budget/inner-bank/interventions/README.md)中，`behavior_kl1` 的训练区间比 `anchor_kl1` 多约 36%。两者使用同一个冻结起点、两个独立 `precompute_fused` KL 和一次共享主干反传；差异在参考 KL 的支持集：前者通过 `index_select` 裁剪到 151669 个合法 ID，后者保留 151936 个原生输出行。真实 tokenizer 的合法 ID 连续为 0–151668。紧凑裁剪破坏了词表维度和行跨度的对齐，导致投影及梯度 GEMM 选择较慢的 kernel。

测量使用一张 H800、PyTorch 2.13.0+cu130、BF16 操作数、FP32 GEMM 累积、hidden2048、chunk128，保持 aligned 执行的 BLAS 配置并启用 deterministic algorithms。每例预热 3 次，11 轮按固定 seed 随机交替顺序，以 CUDA event 计时；profiler 单独运行。其他七卡保持占用，没有锁频或跨进程置信区间。下表是同一批输入的中位数，补齐乘积在新增坐标上的梯度为零。

| 计算                  | 紧凑 151669 行（ms） | 补齐 151936 行（ms） |
| --------------------- | -------------------: | -------------------: |
| 一次 head 投影        |                0.938 |                0.298 |
| hidden 梯度 FP32 累积 |                6.008 |                0.356 |
| head 梯度 FP32 累积   |                1.384 |                1.225 |
| head 选行             |                0.646 |                0.650 |

hidden 梯度为 $[128,V]\times[V,2048]$，词表宽度直接作为归约维度。Profiler 中紧凑布局选择 `cutlass_75_tensorop_s1688gemm_bf16_64x64_nn_align1`，对齐布局选择 `nvjet_sm90_tss_64x32_64x16_1x2_h_badd_NNT`。只补 3 个零坐标到 151672 行，hidden 梯度已降至 0.417 ms；补 11 个到 151680 行为 0.363 ms。两者 4096 元素 Triton 分块均为 38，head 选行耗时也接近，主要差距来自 GEMM 的形状与布局。

保持合法支持的原型仍使用对齐宽度的投影，在有限 residual 构造后将无效坐标的学生 logits 设为 $-\infty$，其概率与 logits 梯度严格为零。它不会把无效输出行重新纳入 KL。包含 FP32 master 转 BF16、选行、KL、VJP 和 autograd 回传的正则调用，紧凑合法支持为 **16.737 ms**，原生 anchor 为 **9.611 ms**，保持合法支持的对齐原型为 **9.609 ms**。紧凑与对齐合法支持的 loss 分别为 0.524190664 / 0.524191856，hidden/head 梯度相对 L2 差为 0.0952% / 0.0350%，无效 head 行梯度为零。数学目标相同，BF16 执行仍有舍入差异；这组测量对应接入前原型，活动分支的后续修复见下文。

真实日志使用没有 heldout 的 inner 区间，从 `weights.elapsed` 到 `update.seconds`，包含日志、数据传输、反传、clipping 和 Adam。将独立测得的两次投影、KL 行运算及 dH/dW 累积差值，乘各回答按 chunk128 分块的确切数量，得到以下近似预测：

| Rollout | 分块数 | Behavior 比 anchor 实测多（s/更新） | 算子差值预测（s/更新） |
| ------- | -----: | ----------------------------------: | ---------------------: |
| 30      |   2570 |                              18.122 |                 18.318 |
| 31      |   2345 |                              17.012 |                 16.714 |
| 32      |   2560 |                              18.377 |                 18.247 |

预测与实测相差不超过约 2%，支持将主要成本归因于裁剪后的 GEMM 布局；预测不是修复后完整模型的重跑结果。TIM 对齐比较的是相同参数下合法动作概率，不能消除原生支持与合法支持的目标差异，也不保证两个 GEMM 形状有相同成本。

走读还确认，研究脚本的 heldout 虽在 `no_grad` 下运行，仍调用训练用 `full_reverse_kl_result(..., backend="precompute_fused")`。该路径在自定义 forward 内固定预计算 VJP，显式分配 dH/dW 并执行梯度 GEMM；`no_grad` 不会删除这些计算。同一批原生输入下，该评估 head 为 **4.165 ms**，已有 `score_rkl_rows` 的 value-only 路径为 **1.008 ms**，数值核对通过。两组共同承担这项开销，原报告的总时间仍保留历史观测，不能当成纯训练开销。

[测量代码](../../../../research/studies/off_policy/kl_layout_probe.py)保留受控输入、等目标补齐、误差核对与独立 profiler；[长期证据](data/kl-layout-20261124.json)包含所有样本、kernel 名称、源码 SHA256、tokenizer 支持核对及真实区间。原始开发输出位于 `runs/kl-layout-audit-20261124`。评估应使用 [value-only 读出](../../../../../../verl/trainer/distillation/evaluation.py)，训练优化应保留既定支持与归一化，并在接入后重新验证实际吞吐与数值轨迹。

### 活动分支修复与回归

[合法支持入口](../../../../../../verl/trainer/distillation/conditional.py)新增一次性 `ConditionalSupport.compile`，在分支起点校验并缓存 token 索引。连续合法前缀使用 151680 行的原生 head 视图；非连续或重排支持先紧凑选行，再补齐到最近的 128 倍数。合法坐标先决定 residual 的 pivot，再将尾部学生 logits 设为 $-\infty$。尾部至多 127 行，避免出现整个 4096 元素归约块全被屏蔽；尾部概率及 head 梯度为零。FP16 保留 FP32 logits 梯度与 AMP 缩放合同。原生 teacher/anchor/MDPO 的支持集、系数及冻结周期保持原定义。

[活动研究分支](../../../../research/studies/off_policy/branch_probe.py)已接入该入口，heldout 切换到 `score_rkl_rows`。同一测量协议下，包含转型、head 准备、KL、VJP 和 autograd 回传的紧凑合法正则为 **16.726 ms**，新入口为 **8.035 ms**，约快 2.08 倍；原生 anchor 为 9.620 ms。连续前缀视图也省去选行的拷贝及对应反传，故新入口不必与旧原生 anchor 的调用成本相同。Heldout head 从 **4.177 ms** 降至 **1.014 ms**。这些是 head 测量，不作为整步训练倍率。

两种合法支持执行的 loss 为 0.524190664 / 0.524191856，hidden/head 梯度相对 L2 差仍为 0.0952% / 0.0350%，无效行梯度为零。24 项 CPU 回归及 67 项 GPU 检查通过，覆盖编译支持复用、无效输入、空 token、单合法 token、4096 分块边界、前缀与重排支持、支持外极大 logits、BF16/FP16/FP32、加权与 AMP 缩放，以及 value-only 不调用 VJP。更新后的[测量代码](../../../../research/studies/off_policy/kl_layout_probe.py)检查活动入口，新增修复证据原记为 `data/kl-layout-fix-20261124.json`，当前仓库未收录，无法在此核验；不以旧测量替代该证据。

## 公共执行与连续分块复测（2026-11-04）

该批次使用与前述轨迹测试相同的 H800、BF16 输入、FP32 投影/累积、1024 token、V=151936、d=1536、chunk256、预热 2 次与测量 5 次。三版按相同随机输入与生产目标配对；原实现是 `3f4ebd96`，中间版只改变公共执行与连续分块，最终版增加 fused score/local VJP 合成。所有生产配置均通过独立 dense 值与 hidden/head 梯度门控；基线的 measurement-only controls 不参与新旧比较。

| 回答长度 / future          | 原实现 ms | 连续分块 ms | 融合 finish ms | 最终 allocated GiB |
| -------------------------- | --------: | ----------: | -------------: | -----------------: |
| 1024 / none                |     10.37 |       10.43 |          10.43 |              2.322 |
| 1024 / sum                 |     19.67 |       19.03 |          12.50 |              2.395 |
| 1024 / mean                |     19.67 |       19.38 |          12.88 |              2.395 |
| 1024 / discounted_sequence |     19.95 |       19.81 |          13.18 |              2.395 |
| 64 / none                  |     10.37 |       10.55 |          10.44 |              2.322 |
| 64 / sum                   |     40.85 |       19.17 |          12.52 |              2.395 |
| 64 / mean                  |     41.04 |       19.39 |          12.88 |              2.395 |
| 64 / discounted_sequence   |     41.44 |       19.83 |          13.16 |              2.395 |

16 条短回答启用 future 时，投影调用从 32 降至 8，总投影行数均为 2048。连续分块消除回答边界引起的小 GEMM；融合 finish 复用 native 统计并省去完整 score/log-prob 缓冲。没有 future 的调用仍使用原局部行公式，不运行 scan 或 score。EOS 需要独立 native 统计，不能把本表的 native 收益直接套用到 EOS。

[原始基线](data/kl-execution-20261104/baseline.json)、[连续分块](data/kl-execution-20261104/continuous.json)、[最终融合](data/kl-execution-20261104/fused.json)保留全部墙钟、显存、投影计数与误差；[源码哈希和测量合同](data/kl-execution-20261104/manifest.json)记录实现身份。版本间顺序测量，没有跨版本 ABBA、锁频或重复进程，表中差异是该批 head 观测，不能外推为整步训练倍率。完整 actor 对照由[训练性能](training.md)维护。

### Kernel 与 GEMM 计数

同形状 profile 覆盖一条长回答、16 条短回答和 `(1,3,12,64,128,256,560)` 混合回答，总量均为 1024 token。计数来自 CUDA kernel events；H800 的矩阵乘名称同时匹配 `gemm` 与 `nvjet`，不把只匹配前者的中间统计作为结果。

| 布局 | 原版 none / mean kernel | 最终 none / mean kernel | 原版 mean GEMM | 最终 mean GEMM |
| ---- | ----------------------: | ----------------------: | -------------: | -------------: |
| 长   |                65 / 604 |                64 / 478 |             16 |             16 |
| 短   |               65 / 1924 |                64 / 478 |             64 |             16 |
| 混合 |               65 / 1065 |                64 / 478 |             36 |             16 |

GEMM 包含 student/teacher 投影与 dH/dW；每个连续块为四次，四块共 16 次。无 future 的最终实现不分配 future 系数与 score 标量，也省去单位行权重乘法及重复 local 总和；中间版的 71 个 kernel 不代表最终路径。Future 仍有分段 scan 的行级工作，但不再按回答碎片化词表 GEMM。[完整 kernel 名称、trace 路径和哈希](data/kl-execution-20261104/profiles.json)保留原始计数；trace 大文件留在运行目录。最终 profile 的[源码身份](data/kl-execution-20261104/acceptance-source.json)晚于上表墙钟样本，不把两者冒充同一快照的测量。

## EOS 精度与融合候选

[EOS 精度与速度权衡](2026-11-01-EOS精度与速度权衡.md)比较 FP64、纯 FP32、稳定 FP32 和带 EOS 修正的融合候选。已测真实 logits 上的误差很小，EOS 小信号边界仍要求保留局部高精度；512 行、κ=0.5 的 head 测量为 438.01→16.90 ms。该报告保留接入前的算子测量；完整 actor 结果见[后续验收](2026-11-01-EOS融合实现与训练验收.md)，不将 head 倍率外推为 actor 加速。

## EOS 补偿融合与训练验收

[EOS 融合实现与训练验收](2026-11-01-EOS融合实现与训练验收.md)记录共享停止类适配、分层精度、CUDA／FSDP 回归及真实模型 actor 对照。两卡固定输入的 actor 中位耗时为 34.45→11.52 s；该结果不替代八卡长程任务评测。

## 当前算子复测入口

[benchmark_full_kl.py](../../../../benchmarks/full_vocab/benchmark_full_kl.py) 用合成 BF16 hidden/head 比较生产实现，student 固定为 hidden1536、vocab151936。`--teacher-hidden`、`--teacher-vocab` 可分别选择 JustRL 的 1536/151936 或 Polaris 的 3584/152064；后者保留额外 teacher 输出行的归一化贡献。`--backends precompute precompute_fused --reference-backend dense` 比较普通与 fused 归约，`--chunk` 控制 token 分块。

工具在每个 backend 计时前检查 loss 和 hidden/head VJP，沿用绝对 loss 误差小于 1e-4、梯度相对 L2 误差小于 0.02 的随机输入门槛；近目标和小梯度仍由独立 FP64 CUDA 测试覆盖，不能用随机输入检查代替。每个形状预热两次、测量五次，已有输出文件会被拒绝。`--profile` 在计时结束后另做一次 CPU/CUDA trace，输出独立的 `.trace.json.gz`，trace 时间不混入性能样本。扩展的异构形状与 trace 入口已完成下述开发检查；历史性能数字保持原测量身份。

## 聚合与未来信用复测（2026-11-04）

本次在 H800 上使用合成 BF16 hidden/head、FP32 投影与累计，TF32 关闭，词表 151936、hidden 1536。每个配置预热 2 次、测量 5 次，时间包含 hidden/head 反向；保留全部墙钟样本及 allocated/reserved 峰值。GPU 1 由资源 broker 独占交接，同机其他卡仍有训练；没有锁频、随机交替或跨进程重复，不将单次队列中位数视为置信区间。源码身份、命令、失败和数值检查见[验收数据](data/aggregate-future-20261104/validation.json)。

### Backend 与容量

[小规模数据](data/aggregate-future-20261104/head-small.json)中，512 token 的七种 backend 均通过 dense loss/VJP 门控。4096 token 的 dense 参考在 79.10 GiB 卡上 OOM；[大规模数据](data/aggregate-future-20261104/head-large.json)改以 precompute_fused 作为系统一致性参考，其余门槛不变。大规模检查共享实现，独立数学校验仍来自小规模 dense 与[CUDA 数值矩阵](../../numerics/full-vocab/validation.md#聚合与未来信用验收2026-11-04)。

| Backend，4096 token、chunk512 | 中位墙钟（ms） | Allocated 峰值（GiB） |
| ----------------------------- | -------------: | --------------------: |
| recompute                     |        483.671 |                 8.644 |
| cached                        |        567.775 |                 2.370 |
| streaming                     |        578.917 |                 2.370 |
| precompute                    |        165.593 |                 5.762 |
| precompute_fused              |         26.716 |                 2.865 |
| liger                         |        132.079 |                 2.476 |

这组输入下 fused head 比 precompute 快约 6.20 倍，与下方 2026-10-30 的同形状结果接近。这里只测 teacher-only reverse KL 的 head 前反向；不外推为 MDPO、完整 actor 或整轮训练倍率。

### 遍历顺序、回答边界与 future

[benchmark_trajectory.py](../../../../benchmarks/full_vocab/benchmark_trajectory.py)固定总 token 数 1024、chunk256，对比一条 1024-token 回答和 16 条 64-token 回答，以及 token-mean、seq-mean-token-mean。两种 backend、六种 future 模式和零信用控制共 72 组通过 dense 门控；[完整数据](data/aggregate-future-20261104/trajectory-final.json)记录每组投影调用数和总投影行数。长 sum surrogate 的绝对量可达数千，标量门槛为 `atol=1e-4, rtol=2e-6`；hidden/head 相对 L2 门槛仍为 0.03。观测到的最大标量绝对误差为 0.00048828125，hidden/head 最大相对 L2 分别为 0.000604/0.001265。最初仅用绝对标量门槛的失败保留在验收记录中，不计为原门槛通过。

下表只取 precompute_fused、token-mean。零信用控制直接使用 trajectory 骨架，仍计算 suffix/score，但将 future 系数置零；它用于隔离调度，不是新的生产 backend。

| 路径                     | 一条长回答（ms） | 16 条短回答（ms） | 投影调用数：长／短 |
| ------------------------ | ---------------: | ----------------: | -----------------: |
| 生产 none，连续分块      |           10.363 |            10.348 |               8／8 |
| 零信用，连续块顺序       |           19.529 |            19.495 |               8／8 |
| 零信用，连续块逆序       |           19.503 |            19.495 |               8／8 |
| 零信用，回答内逆序       |           19.660 |            40.779 |              8／32 |
| 生产 sum                 |           19.582 |            40.712 |              8／32 |
| 生产 mean                |           19.668 |            41.019 |              8／32 |
| 生产 discounted_sequence |           19.875 |            41.410 |              8／32 |

连续块顺序与逆序的差异接近本次计时波动；当前路径的主要额外成本来自 trajectory 通用计算和回答边界导致的小块 GEMM。所有这些路径的总投影行数均为 2048，即 student/teacher 各 1024 行；future 没有重新运行后续 token 的 backbone 或 head。短回答的更多调用源于不能跨回答延续 suffix carry。`seq-mean-token-mean` 仍复用相同投影，完整结果中另外记录其权重与耗时；不据单次观测认定 aggregate 在任何形状下都没有性能影响。

本次没有修改生产遍历、kernel、默认 aggregate 或默认 future。另有[完整 actor 固定输入配对](training.md)，覆盖短／长／混合长度；上述 72 组只提供 head 层的成本分解，不能直接换算整步加速。

## R1 配对的算子开发测量

2026-10-30，在物理 GPU 6 的独占开发队列中复测当前 precompute 与 fused 实现。Learner head 为 vocab151936、hidden1536，BF16 输入与 FP32 归约；先通过 79 项 CUDA 数值测试，覆盖近目标、小梯度、BF16、非整齐词表和额外 teacher 输出行等案例。运行证据位于工作区 `examples/mirroropd/research-evidence/vllm-fusion-20261029/r1-fused-operator-checks-01/` 与 `r1-fused-shapes-02/`。

4096 位置的一次性 dense autograd 参考在 80GB H800 上 OOM，原始失败保留。后续用 512 位置的 dense autograd 检查 loss/VJP，大规模以普通 precompute 检查系统一致性；后者共享部分实现，不能单独充当独立数学 oracle。原误差门槛保持不变。

| JustRL head 形状，4096 位置 | 中位墙钟（ms） | Allocated 峰值（GiB） |
| --------------------------- | -------------: | --------------------: |
| precompute，chunk512        |        165.861 |                 5.731 |
| fused，chunk512             |         26.491 |                 2.834 |
| precompute，chunk1024       |        159.188 |                 9.649 |
| fused，chunk1024            |         23.234 |                 3.850 |

每个 backend 预热两次、测量五次，保留全部样本。单独的 chunk512 trace 中，GPU kernel 数为 1299/115，kernel duration 总和为 157.774/26.070 ms；这是 head-only trace，不是完整 outer 时间。512 位置的独立 dense 对照及 4096 位置的一致性检查均通过。Polaris 的 hidden3584/vocab152064 异构 head 也完成全部对照：4096 位置、chunk512 的普通/fused 中位数为 185.635/46.651 ms，chunk1024 为 176.078/40.662 ms；fused allocated 峰值分别为 3.429/4.447 GiB。两组 × 两种 chunk × 512/4096 位置共八组均通过所声明范围的检查。J 的 fused/chunk1024 两轮完整训练 profile 已完成，更新计数和版本审计通过；端到端观测与差异范围见[融合验收记录](../../rollout/fusion/archive/2026-10-28-Rollout双融合实现与验收记录.md#qwen2-实验配对)。最终参数仍需结合其他来源检查、正式重复及剩余候选验收确定。

## 2026-12-07：H800 robust_prox 与 vllm_aligned 实测

本节只引用已有 H800 测量：仓库工作区 `runs/infra-bench-20261207/operators/` 下的 `robust_prox_4096.json`、`robust_prox_8192.json`、`vllm_aligned.json` 和 `vllm_aligned_op_breakdown.json`。复算入口分别为 [benchmark_robust_prox_cuda.py](../../../../benchmarks/full_vocab/benchmark_robust_prox_cuda.py) 与 [benchmark_vllm_aligned_cuda.py](../../../../benchmarks/full_vocab/benchmark_vllm_aligned_cuda.py)。这是算子／模型块测量，不包含训练 outer-loop 或多卡评测吞吐。

### Robust_prox：streaming 与 Triton 融合

输入 hidden/head 为 BF16，logits 与累计为 FP32，词表 151936，student/teacher hidden 宽度 2048/2560；下表比较相同输入的 streaming 与 `fused512`（token chunk 512，Triton 词表块 `B=4096`）。4096/8192 指有效 token 行数，不是词表块大小。计时为 CUDA event 样本中位数，误差对照 streaming。

| Token 行数 | Objective     | Anchor | Streaming（ms） | Triton fused512（ms） |   加速 |
| ---------- | ------------- | ------ | --------------: | --------------------: | -----: |
| 4096       | `rprox_renyi` | 有     |          254.15 |                 52.31 | 4.859× |
| 4096       | `rprox_renyi` | 无     |          177.26 |                 32.29 | 5.490× |
| 4096       | `rprox_fkl`   | 有     |          231.63 |                 47.60 | 4.866× |
| 4096       | `full_tv`     | 无     |          184.12 |                 29.90 | 6.158× |
| 4096       | `full_eopd`   | 有     |          263.44 |                 49.51 | 5.321× |
| 8192       | `rprox_renyi` | 有     |          534.32 |                101.95 | 5.241× |
| 8192       | `rprox_renyi` | 无     |          355.13 |                 62.32 | 5.698× |
| 8192       | `rprox_fkl`   | 有     |          491.04 |                 92.66 | 5.299× |
| 8192       | `full_tv`     | 无     |          376.89 |                 57.55 | 6.548× |
| 8192       | `full_eopd`   | 有     |          552.92 |                 96.54 | 5.728× |

该组速度为 **4.86×–6.55×**。Loss 绝对误差处于 `1e-6` 量级或以下，实际范围 `3.5762786865234375e-7`–`2.8014183044433594e-6`；hidden 梯度相对 L2 约 `4e-4`，范围 `4.0985413944245645e-4`–`5.632868518204659e-4`，head 梯度范围 `3.238616461686433e-4`–`7.306287050039316e-4`。这些是实际观测范围，`1e-6` 和 `4e-4` 不是所有 case 的误差上界。JSON 另保留 fused256、峰值 allocated 显存及 reverse-KL `precompute_fused` 基线，不能把不同目标的基线拼成融合加速比。

### Vllm_aligned：前向逐 bit 一致与 attention 成本

测量序列长度为 `[16384, 1024, 1024, 1024, 1024, 1024, 1024, 1024]`，共 23,552 token。优化 aligned 相对 legacy 的 **forward 为 0-bit-diff**；梯度不声明逐 bit 一致，`dx_rel_l2=0.0004056629819481389`、`dqkv_rel_l2=0.0009513839114031232`、`dgu_rel_l2=0`。

| 路径              | 时间（ms） |        相对 legacy | Allocated 峰值（MiB） |
| ----------------- | ---------: | -----------------: | --------------------: |
| Legacy aligned    |      54.18 |             1.000× |                6416.3 |
| Optimized aligned |      48.05 | 1.128×（约 1.13×） |                6692.3 |
| Native FA2        |      27.77 | 1.951×（约 1.95×） |                3658.1 |

独立 per-op 测量如下；attention 的 aligned 路径为 `unified_attention` Triton forward + FA2 backward，native 路径为原生 FA2。各项来自独立计时，不能相加替代整块计时。

| 算子                         | Aligned（ms） | Native（ms） |
| ---------------------------- | ------------: | -----------: |
| Norm                         |         3.455 |        2.840 |
| QKV linear                   |         1.857 |        1.608 |
| Gate/up linear               |         5.717 |        5.137 |
| Attention forward            |        12.465 |        3.128 |
| Attention forward + backward |        24.348 |       12.399 |
| SiLU                         |         5.390 |        2.380 |

Attention 前反向即 **24.35 ms 对 12.40 ms**，是本组 aligned 与 native 差距的重要来源。Native FA2 的速度比较不附带 aligned 的逐 bit 前向一致保证；本节也不据这些微基准预测完整训练收益。

## 证据范围

| 测量                       | 输入与实现身份                                                                        | 原始证据                                                                                                                                                                            |
| -------------------------- | ------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Endpoint backend 比较      | 2026-10-22 的生产实现快照；H800 单卡，synthetic BF16，V=151936、d=1536                | [kernel-final.json](../../numerics/full-vocab/data/implementation-20261022/kernel-final.json)、[32K 容量](../../numerics/full-vocab/data/implementation-20261022/capacity-32k.json) |
| Precompute 四 backend 复测 | 2026-10-26 工作区模块快照；共享 H800，N=4096、V=151936、d=1536、chunk=512；探索性测量 | [原始样本](data/precompute-20261026/benchmark.json)、[协议与源码身份](data/precompute-20261026/README.md)                                                                           |
| Endpoint 融合              | `39d8be84a` 冻结源码，H800、N=32768；相同 chunk 对比 precompute 与融合候选            | [benchmark.json](data/review-004/kernel/benchmark.json)、[kernel 归因](data/review-004/reviews/004-semantic-traces.json)                                                            |
| MDPO/BPO target 与诊断融合 | 2026-10-25 优化前工作区模块快照，imports 隔离；四张 H800 各运行一个独立组合           | [完整对照](../../../experiments/teacher-transfer/optimizer-precision/mechanism/data/full-vocab-performance.json)                                                                    |
| 原型与 value-only 数值接口 | 2026-10-22 prototype，H800 单卡，N=512/4096，含自有原型和本机 Liger                   | [CPU 审计](../../numerics/full-vocab/data/probe-20261022/cpu.json)、[GPU 样本](../../numerics/full-vocab/data/probe-20261022/h800.json)                                             |

这些是不同实现阶段的测量，不能把同名 backend 的不同结果当成独立重复样本。它们都不包含 backbone、FSDP 通信、TQ、optimizer 或 rollout。2026-10-26 复测对应明确保存的工作区模块；其他批次仍按各自的历史源码解释，后续代码变化不自动刷新这些结论。

## Endpoint backend 比较

4096 个位置、token chunk=512、vocab chunk=8192 的 head-loss 前反向中位数如下。显存为包含常驻输入的 allocated 峰值。

| Backend    | 时间（ms） | Allocated 峰值（GiB） |
| ---------- | ---------: | --------------------: |
| dense      |      37.40 |                 12.55 |
| recompute  |      61.87 |                  3.30 |
| cached     |      71.59 |                  2.30 |
| streaming  |      70.93 |                  2.30 |
| precompute |      37.40 |                  3.15 |
| liger      |     130.58 |                  2.47 |

该形状下 precompute 达到接近 dense 的耗时，allocated 峰值低约 75%。Cached/streaming 的峰值接近，是因为梯度累计与返回缓冲仍占固定容量。Liger 数字对应本机特定入口、chunk 与 FP32 累积设置，不能推广为库整体的速度排名。

在 N=32768 的容量测量中，dense 未作为性能参照，以 streaming 检查大形状的一致性，小规模独立 dense/FP64 仍负责数学验证：

| Backend    | 时间（ms） | Allocated 峰值（GiB） |
| ---------- | ---------: | --------------------: |
| cached     |     567.36 |                  2.71 |
| streaming  |     562.79 |                  2.71 |
| precompute |     288.00 |                  3.48 |

更低的 head 工作区不保证更短的模型更新；选择时还需加入实际 backbone、冻结 head 与 optimizer 状态。

<a id="precompute-20261026"></a>

## Precompute 四 backend 复测

2026-10-26 对普通 teacher-only Full-KL 比较 dense、recompute、precompute、precompute_fused。Precompute 在本次 forward 内按 token 块计算解析 logits 梯度 G，并累计 $dH=GW$、$dW=G^\top H$；backward 只施加上游缩放并继续 backbone 反传。缓存不跨 optimizer 更新复用。它相对 dense 减少全词表中间图，相对 recompute 避免 backward 再次投影师生 logits；fused 在这个框架上进一步优化词表归约。

输入为 synthetic BF16 hidden/head，N=4096、V=151936、d=1536，token chunk=512、vocab chunk=8192；PyTorch 2.11.0+cu128、单张 H800，TF32 关闭。源码基点为 `141f26f81a1310dd8e89e67cd721bdf993bd1ca8` 加未提交修改；实际使用的 [full_vocab.py 快照](data/precompute-20261026/full_vocab.py) 和[测量脚本](data/precompute-20261026/benchmark.py)均已保留，不能仅用该 commit 的纯净 checkout 代替。

每个 backend 预热 2 次，然后执行 9 轮交替正序/逆序测量，wall time 前后显式 CUDA synchronize；报告全部样本的中位数和范围，不裁剪异常值。显存另做一次调用前 reset，报告本进程包含常驻输入的 allocated 峰值，不是 NVML 整卡显存。完整数据见 [benchmark.json](data/precompute-20261026/benchmark.json)。

| Backend          | Wall time 中位数（ms） | 最小—最大（ms） | Allocated 峰值（GiB） |
| ---------------- | ---------------------: | --------------: | --------------------: |
| dense            |                  53.81 |     51.40—60.21 |                 12.55 |
| recompute        |                  86.92 |    83.98—132.78 |                  3.30 |
| precompute       |                  54.61 |     51.49—86.19 |                  3.01 |
| precompute_fused |                  30.74 |     29.05—47.23 |                  2.57 |

在这组观测中，precompute 与 dense 耗时接近，allocated 峰值减少约 76.0%；相对 recompute，precompute 耗时减少约 37.2%。Fused 相对普通 precompute 的中位数速度为 1.78×，耗时减少约 43.7%，allocated 峰值再减少约 0.434 GiB。这些比值只使用同一批测量，不能与 2026-10-22 的读数拼接成版本加速。

该测量使用已有进程驻留的共享 GPU 7，未按本专题当前要求的 GPU 0–3 独占锁、持续空闲 120 秒门槛执行，也没有持续记录外部进程、锁频或跨进程重复。因此作为探索性算子数据保留，不作为正式性能验收；范围内的波动不能忽略。首次计时与最终计时之间核对到临时量释放变更，最终表只使用重新冻结源文件后的复测，未合并首次样本。详细身份与复算命令见[测量记录](data/precompute-20261026/README.md)。

同次[数值审计](../../../../../../outputs/full-kl-softmax-audit-20261026/README.md)中，已有 118 项 CPU、41 项 CUDA 测试通过，但新增近目标检查仍复现了 endpoint fused 与 BPO 的梯度问题。Benchmark 自身没有在计时前内置逐例独立 VJP 门控；它记录的随机输入 loss 接近，不能覆盖上述反例。性能表不是数值正确性验收，待稳定化补丁完成后需同时复核 VJP 和性能。

真实更新的历史收益仍引用[固定输入管线](training.md#固定输入管线)：precompute → fused 的 actor 更新中位数 3.719 → 3.480 秒，耗时减少约 6.4%。1.78×描述 head-loss 微基准；完整 actor 及训练成本使用对应层级的测量。

## OPD endpoint 融合

H800、BF16 hidden/head、FP32 logits/梯度累计，V=151936、d=1536、N=32768；每个配置先核对 loss/VJP，再计时 7 次，报告中位数。`fused_candidate` 是数据中的实现标签，对应后来接入的 `precompute_fused` endpoint。

| Backend    | Chunk | 时间（ms） | Allocated 峰值（GiB） |
| ---------- | ----: | ---------: | --------------------: |
| precompute |   512 |    287.785 |                 3.917 |
| fused      |   512 |    162.675 |                 3.482 |
| precompute |  1024 |    260.098 |                 5.223 |
| fused      |  1024 |    137.127 |                 4.353 |

同 chunk=512 时耗时减少 43.5%，速度约 1.77×，allocated 峰值减少 0.434 GiB。Chunk=1024 的耗时减少 47.3%，同时使用更多显存。不能把改变 chunk 的收益合并进同 chunk 融合收益。

![Head chunk 的耗时与显存](figures/review-004/head-chunk-n32768.png)

在独立 trace 中，chunk=512 的归一化与 logits 梯度 kernel 工作量由 157.231 ms 降至 29.879 ms；student/teacher 投影为 44.439→45.180 ms，hidden 梯度矩阵乘为 19.702→20.130 ms，head 梯度矩阵乘为 61.009→61.081 ms。收益主要来自减少逐元素/归约及中间张量读写；投影和梯度 GEMM 没有相应加速。这些是 kernel duration 求和，不能与无 profiler wall time 混用。

从该算子优化到真实 actor 的收益，见[固定输入管线](training.md#固定输入管线)。

## MDPO BPO target 与诊断融合

2026-10-25 的 A/B 使用相同 BF16 hidden/head、seed=71、N=512、V=151936、d=1536、kappa=0.5、eta=0.3，前后都为 `precompute_fused`。每个版本预热 2 次，交替执行 9 组 AB/BA；每组 objective/diagnostics 在同一张 H800 上比较，四组分别占用 GPU 0–3。GPU 4–7 当时有其他任务，没有做锁频或多次独立进程的置信区间研究。

优化范围是 weighted target、行归约、诊断复用与临时张量生命周期，不包括模型或调度。下表时间包含三组 head 投影、target、objective 与 hidden/head VJP；显存为扣除 live input 后的额外 allocated 峰值。

| 目标 | 诊断 | Chunk | 优化前→后（ms） | 速度倍率 | 额外峰值前→后（MiB） |
| ---- | ---- | ----: | --------------: | -------: | -------------------: |
| MDPO | 关   |   512 |      12.65→5.66 |    2.24× |        3829.6→1783.5 |
| MDPO | 开   |   512 |      18.78→5.90 |    3.18× |        4009.1→2229.2 |
| BPO  | 关   |   512 |      12.17→5.88 |    2.07× |        3829.6→1932.0 |
| BPO  | 开   |   512 |      18.43→6.16 |    2.99× |        4602.6→2229.2 |

Chunk=128 的四种组合速度倍率为 1.66–2.34×，优化后额外峰值约 1340.8 MiB；chunk=32 为 1.31–1.62×，峰值受固定 head 梯度缓冲限制，前后未下降。12 个比较中，BF16 hidden/head VJP 相对 L2 差异最大约 $3.75\times10^{-5}$。完整样本见[测量 JSON](../../../experiments/teacher-transfer/optimizer-precision/mechanism/data/full-vocab-performance.json)。

普通 Full-KL eta=1 使用独立 endpoint kernel，不能将此表的 2–3 倍套给它。2026-10-26 的[近目标审计](../../numerics/optimization/2026-10-26-数值链路审计.md)又修正了 MDPO 大公共常数下的梯度消减误差；上表测量早于该修正，当前代码需要重新配对计时，旧 A/B 误差也不替代近目标验证。

复测入口为 [benchmark_mirror.py](../../../../benchmarks/profile/benchmark_mirror.py)。基线位于 `outputs/mirror-performance/baseline/mirror_perf_baseline`，包含隔离 imports 的数值模块；保留该基线，新的代码比较使用独立快照和输出目录，不能让 baseline 导入 candidate。

## 容量预算

令 N 为全局有效预测行数，V 为输出词表大小，$d_T,d_s$ 为师生 hidden 宽度，C 为 head token chunk，$b$ 为元素字节数。运输、常驻 head 与单块工作区分别计算：

$$
M_{H_T}=Nd_Tb,\qquad M_{W_T}=Vd_Tb,\qquad
M_{\mathrm{dense}}=NVb,\qquad M_{\mathrm{tile,FP32}}=4CV.
$$

Teacher hidden 按样本分布在 CPU/TQ，actor 按 micro-batch 读取；冻结 teacher head 的副本按 actor rank 持有。需要 q 时增加 anchor hidden/head。DP 分摊样本不意味着完整 frozen head 自动按 DP 大小分片。

以 64 条满长回答、每条 7168 个有效位置、V=151936、$d_T=d_s=1536$ 为例：

| 对象                             |         容量 | 范围                                                     |
| -------------------------------- | -----------: | -------------------------------------------------------- |
| Sampled FP32 log-prob            |     1.75 MiB | 全局有效位置；复用已有 response ID                       |
| Sampled INT32 ID + FP32 log-prob |     3.50 MiB | 全局有效位置；实际 sampled 序列布局还可能含 prompt/dummy |
| BF16 teacher hidden              |   1.3125 GiB | 全局 payload；不代表同时全量驻留 GPU                     |
| BF16 teacher head                |   0.4347 GiB | 每个持有完整 head 的 actor rank                          |
| BF16 完整 logits                 | 129.8281 GiB | 全局有效位置                                             |
| FP32 完整 target                 | 259.6563 GiB | 全局有效位置                                             |
| 一份 FP32 token tile，C=512      |   0.2898 GiB | 当前块，仍覆盖完整词表                                   |
| FP32 student head 梯度累计       |   0.8694 GiB | 完整 head 工作缓冲                                       |

若保存 top-k 反馈，INT32 ID 与 FP32 log-prob 的容量为 $8NK$ bytes；额外 sampled 项是否可以复用取决于反馈协议。这只描述监督 payload，不减少 student softmax 对全词表的依赖，也不能用 V/K 推导整个训练加速。

对 N=32768，一份 BF16 logits 为 9.2734 GiB，一份 FP32 logits/log-prob 为 18.5469 GiB。若朴素表达式同时保留两份 BF16 logits 与三份 FP32 数组，这五份共 74.1875 GiB，尚未计入模型与激活；它是明确生命周期假设下的例子，不是所有 full 实现的最低需求。

Precompute 将词表数组限制到当前 token chunk，但仍保留完整 dW 累积与当前 micro-batch 的 dH。减小 C 不会消除固定 head 缓冲；`vocab_chunk_size` 也不会把一般 MDPO/BPO 的 precompute 变成二维 streaming。具体分配和反传见[算子实现](../../architecture/full-kl-kernel-walkthrough.md#4-precompute-的前向与反向分工)。

容量表适用于这里声明的模型与长度。其他 teacher hidden size、额外词表行、长回答和 dtype 按公式重算，不从模型名称猜测容量。

## Value-only 与近似方案的边界

原型的 value-only KL 在 4096 位置时，token 分块为 31.35 ms、额外 allocated 2.029 GiB；在线词表分块为 34.83 ms、额外 allocated 0.109 GiB。该实验只计算双方 head 投影和 KL 数值，不含 sampled student backward，不能用它与完整 loss 前反向相减来估计 baseline 训练速度。原始输入及样本见[原型 GPU 数据](../../numerics/full-vocab/data/probe-20261022/h800.json)，实现探针为 [probe_full_kl.py](../../../../benchmarks/full_vocab/probe_full_kl.py)。

完整 sampled+full-KL baseline 仍需自己的训练接入和测量，设计见[baseline 扩展](../../numerics/full-vocab/baseline.md)。SVD、量化、top-k 截断改变数值目标，应作为独立方法比较；不能与 exact full-vocab 的透明优化混在同一速度排名中。
