# 训练／推理一致性：历史验证、TIM 与修正边界

> 本页是严格 TII 与 TIM 诊断的规范证据页，性能默认选择已由[运行指南](../../training/runtime.md#标准训练执行配置)取代。旧 TII 的概率、梯度、失配和负对照在记录条件下仍有效；旧吞吐若用于当前 `native + precompute_fused + least_inflight` 选型必须重测。后续默认 heldout 在初始状态和每个 outer 后读取 RKL/FKL，inner 诊断仅按显式实验要求启用；以下历史协议保持原样。

标准训练推荐原生 `FLASH_ATTN`（`forward_implementation=native`）、`routing_policy=least_inflight` 和 `precompute_fused`；`robust_prox` 使用 Triton FP32、词表块 `B=4096`。TII（`vllm_aligned` / `TRITON_ATTN` / `head_dtype=float32`）仅在明确要求严格逐位执行对齐时使用。最新成本见[算子测量](../../performance/full-vocab/operators.md)，完整 outer 参考见[五组八卡 profile](../../performance/full-vocab/training.md#paired-outer-20261207)，checkpoint 生成与判分见[评测性能](../../performance/checkpoint-evaluation/README.md)。

本页保存 TII 的历史实测、失配诊断与数学解释；下文“生产”“当前”均指相应验收时点，不表示 TII 仍是标准训练推荐。运行配置统一见[运行指南](../../training/runtime.md#标准训练执行配置)。

**CPU 初始化路径的 RoPE 缓存缺陷已修复，并通过两卡 FSDP2 长响应评分回放。** 普通分片和 CPUOffloadPolicy 两组各评分同一批 30,816 个动作，与真实 behavior logprob 逐位一致，实际 Power25 prefix 权重全部为 1；CPU-cache 负对照逐位重现历史错误评分，见[缓存生命周期排查](#cpu-初始化与-rope-缓存生命周期)。此前独立 GPU adapter 在 checkpoint 29–31 的三批真实 rollout 上也验证了 950,622 个动作零失配；16 次真实更新后的 4096-prefix ESS 为 2.44% / 5.07%，但单步 token 权重 ESS 仍约 94.5%。历史回放保持原条件解释，新修复尚未完成 optimizer/refit 长序列闭环。

历史对齐证据先看[生产验证](#vllm-028-生产验证)与[lag 两层指标](#对齐以后weight-lag-可以准确计算但长-prefix-修正仍会退化)；概念见[REINFORCE-Zero](#1-reinforce-zero-在做什么)，代码和下一步见[当前接入](#当前生产接入与剩余工作)。后半保留 0.18 阶段的算子定位、成本和共置实验，按当时条件解释。[50 outer 训练与 heldout](training-heldout.md)解释训练收益；[研究代码](../../../../research/studies/execution_consistency/README.md)提供复算入口。

## CPU 初始化与 RoPE 缓存生命周期

`power25-prefix-distribution-bsud-quicksilver-glrm-7` 的两个起点均开启了 aligned adapter、BI、FP32 head、TRITON_ATTN 和约定的 BLAS 环境，但 inner 0 仍有失配。按 prompt 加 response 的绝对 token 位置统计，两组在目标位置 460 之前的全部已记录动作逐位一致，首次失配均在目标位置 460；对应的预测 hidden 位于位置 459，位置从 0 开始。

FSDP 的模型初始化上下文是 CPU，`install()` 首次调用 `rebuild_cache()` 时会在 CPU 上生成 vLLM RoPE。vLLM 0.28 的 `get_rope()` 全局缓存键包含模型参数和 dtype，却不包含 device。FSDP 完成 GPU materialization 后，旧 `rebuild_cache()` 再次调用 `get_rope()`，会命中同一个 CPU 对象，然后仅把已经舍入的 BF16 cos/sin 搬到 GPU。它没有在 GPU 上重新计算三角函数。

采用同一 Qwen3-1.7B 的 head_dim=128、theta=1000000，在 CPU 复算 cache，与已有真实 vLLM GPU cache 对照：首个 BF16 差异恰为位置 459、列 82，CPU 值为 -0.000904083251953125，GPU 值为 -0.0009002685546875。40960 个位置中共 2076 行、2078 个元素不同。位置 459 的旋转差异经网络传播到目标 token 460，与两个起点的实际评分失配起点一致。下面的受控回放进一步验证：只替换 cache 即可复现或消除所测响应的失配。

旧长轨迹回放先将模型移到 GPU，再安装 adapter，所以没有经过先构建 CPU cache 的初始化顺序；旧短批 FSDP 闭环覆盖的实际长度也不足以暴露本次位置边界。因而旧验收结果与此次问题可以同时成立，旧报告的“生产对齐”适用范围需要收窄。

当前修复在目标设备上下文内重新计算 cos/sin，避免复制全局对象中预先舍入的值，也不修改全局缓存。FSDP 完成 materialization 后显式传入当前 accelerator device；不能从首个参数推断执行设备，因为 CPUOffloadPolicy 可能把参数分片留在 CPU。CPU 生命周期回归测试注入错误的已有 cache，验证重建忽略旧值、不污染共享对象，且执行设备可以独立于参数存储设备；实际 GPU 评分验收见下表。运行中的进程不会因此重建缓存，已完成训练的实际 prefix 权重也不会被追溯修正。

相关 CPU 回归共 56 项通过，覆盖 aligned forward 的梯度桥接、prefix exclusive scan、全 optimizer batch 的归一化、trace、词表支持集与 padding。走读确认 prefix action readout 使用相同支持集和 V2 scorer，head 在关闭 autocast 后产生 FP32 logits，非持久 RoPE buffer 不从模型 checkpoint 恢复旧值。检查未发现这些路径上的第二个已确认缺陷；尚未做新旧完整训练的效果比较。

长序列 GPU 验证入口为 [`prefix_alignment_probe.py`](../../../../research/studies/execution_consistency/prefix_alignment_probe.py)。它固定使用 origin0 已采集的八条最长真实响应，实际长度为 3181–4632 token，共 30,816 个动作；两卡调用正式注册的 `FSDPEngineWithLMHead`，保留 CPU 初始化、FSDP2 materialization、root/head hooks 与 prefix callback。普通分片和 CPUOffloadPolicy 各在独立进程中执行以下对照（[逐组结果](data/rope-cache-replay.json)）：

| Cache 条件       | 每组动作数 | 与 behavior 不同的动作数 | 最大 logprob 绝对差 | 与历史 trainer 不同的动作数 | Power25 权重全为 1 |
| ---------------- | ---------: | -----------------------: | ------------------: | --------------------------: | ------------------ |
| CPU-cache 负对照 |     30,816 |                   21,003 |          0.29802942 |                           0 | 否                 |
| GPU 重算         |     30,816 |                        0 |                   0 |                      21,003 | 是                 |

两种 offload 条件得到相同结果；GPU 重算组保存的所有 `log_omega` 也严格为 0，重复 cache 重建不改变结果。首次验证因脚本误用缺少 prefix 方法的基础 `FSDPEngine` 而在评分前退出，改用正式 LM-head 引擎后通过；这次入口错误不涉及训练端的 RoPE 修复。原始失败记录和修正后的 rank 报告分别保存在运行目录 `runs/prefix-tim-rope-audit-20261128-bsud-quicksilver-glrm-7` 与其 `gpu-replay-v2/` 子目录。

这些结果验证了所测 origin0 长响应在两种 FSDP2 条件下的前向评分，以及 CPU cache 对历史失配的因果作用。该回放不更新参数，尚未验证 checkpoint160、新采样、optimizer 恢复或更新后的 refit；这些由新的 prefix 采集运行继续检查。

CPU 证据可复算，不启动 GPU：

```bash
OMP_NUM_THREADS=2 .venv-tim/bin/python -m examples.mirroropd.research.studies.execution_consistency.rope_cache_audit \
  --capture runs/power25-prefix-distribution-bsud-quicksilver-glrm-7 \
  --engine-cache runs/tim-posttrain-20261121/kernel-investigation/vllm-rope-cache.pt \
  --output runs/prefix-tim-rope-audit-20261128-bsud-quicksilver-glrm-7/audit.json
```

原始采集保留其实际失配；减去同条响应 inner 0 的 logweight 仅用于分离训练端参数变化，不能作为修复训练执行的替代。

## vLLM 0.28 生产验证

生产接入保留原 FSDP2、full-vocab KL 和 optimizer，新增实例级学生 forward。真实 V2 引擎生成两条各 256-token 轨迹，learner 通过生产 root/head callback 评分，结果如下（[精选数据](data/vllm028-production.json)）：

| 检查                              | 结果                                            |
| --------------------------------- | ----------------------------------------------- |
| 两卡 FSDP2 更新前动作评分         | 每 rank 512 token，差异 0，最大误差 0，ESS 100% |
| Full-vocab KL + AC + AdamW        | 梯度有限，310 组 optimizer 状态，FP32 master    |
| 同拓扑 model + optimizer 保存恢复 | 评分差异 0，optimizer step=1                    |
| 更新后 sleep/wake/refit           | 512 token，差异 0，最大误差 0                   |

升级时发现了额外的融合 norm 边界：`VLLM_BATCH_INVARIANT` 不仅控制 Python 算子，也被 C++ 融合 residual/RMSNorm 缓存。训练侧未设置该标志时，第 3 层 attention 输出仍相同，但其后 norm 已有两个元素不同；最终 512 个 token 中 295 个概率不同。两侧在进程初始化前统一标志后，差异归零。学生进程只启用这一 kernel launch 合同，不初始化全局 ATen override，教师继续使用原生 HF 运算。

真实 trainer 小实验使用原始 tied-embedding Qwen3-1.7B、原教师、两卡 FSDP2、offload 和 AC，每批两条、每条 256 response token，每 outer 一次更新。两次 training RKL 为 **0.58020836、0.45978725**，梯度范数为 23.31194、17.68328；optimizer 到第 2 步，两次完整 checkpoint 均保存成功。[SwanLab](https://swanlab.cn/@wnc/MirrorOPD-verl/runs/cgw25wlr)记录实际训练。这里使用不同训练批，两个 RKL 数值说明训练链路正常，不构成固定数据上的下降比较。

原始 tied 模型另做 FULL CUDA Graph 闭环：更新前 512 个 logprob 逐位相同、ESS 100%，反向有限、恢复评分差异 0，更新后 refit 的 512 个评分也全部相同。配置固定为 `mode=0`、`cudagraph_mode=FULL`、`custom_ops=[all]`，保留 Graph 捕获并关闭 Inductor 算子替换。默认 Inductor 与仅加 custom ops 的两组对照分别有 324、320 个评分不同，ESS 为 79.24%、99.81%；因此不能仅凭高 ESS 放行。各组从相同两条 prompt 独立生成，逐位比较的是各自轨迹与对应 behavior 分数，不是固定历史上的单因素消融。

短轨迹闭环验证了 FSDP、反向、恢复与 refit；下面的正式训练回放验证长历史评分。生产配置及执行边界见[运行时说明](../../training/runtime.md#学生与-vllm-的执行对齐)。

### 正式 50-outer 回放：inner 0 的 TIM 已消除

比较原 run `tim-full-vocab-50outer-20261121` 与新 run `tim-aligned-full-vocab-50outer-20261122`。新 run 从相同初始学生重新训练，保留原科学设置：每批 64 条、每 outer 16 次 AdamW 更新、50 outer、学习率 $10^{-6}$、full-vocab reverse KL，不启用 IS/TIS。执行环境改为 vLLM 0.28 的生产对齐路径，保留 FULL CUDA Graph；两次训练各自生成轨迹，不是同一批 token 的训练效果配对比较。

checkpoint $k$ 是 outer $k$ 更新后的权重，生成 rollout $k+1$；用它评分该 rollout 就是下一批的 inner 0。回放完整 64 条保存历史，包括最长 7168-token response，以生产 adapter、BF16 参数、FP32 head、tokenizer 支持集和真实 V2 action readout 评分。CPU 合并 8-rank checkpoint，GPU 使用单卡副本，不改变参数；这里测 forward 一致性，不重放 FSDP optimizer 更新。

| 权重 / rollout             | 旧 run 的 4096-prefix ESS | 新 run 的 4096-prefix ESS | 新 run 的有效动作数 / 位差异数 |
| -------------------------- | ------------------------: | ------------------------: | -----------------------------: |
| checkpoint 29 / rollout 30 |           11.18%（50 条） |         **100%（41 条）** |                327,174 / **0** |
| checkpoint 30 / rollout 31 |            5.17%（31 条） |         **100%（37 条）** |                298,181 / **0** |
| checkpoint 31 / rollout 32 |           14.56%（40 条） |         **100%（42 条）** |                325,267 / **0** |

三批共 **950,622 个动作**，最大 logprob 误差为 **0**；已测所有 prefix 长度的 ESS 均为 100%。表中括号是仍有当前位置的历史数，ESS 定义为 $\mathrm{ESS}/N$，只在这个存活子集计算，不能把它当成完整变长目标的无偏性证明。

另外固定**新 run 的 checkpoint 30 和 rollout 31**，只将 backbone 换回原生 packed HF/FA2，保留相同 BF16 参数、FP32 head、支持集和 V2 readout，4096-prefix ESS 降到 **13.71%**。这是同参数、同历史的对照，支持改善来自执行对齐。它没有复原旧 vLLM 的全部环境，不要求重现旧 run 的 5.17%。

### 对齐以后，weight lag 可以准确计算，但长 prefix 修正仍会退化

令 $\mu$ 为保存的真实生成概率，$p_0$ 为生成时参数的训练端评分，$p_k$ 为更新后的训练端评分。三个量在相同历史上满足：

$$
\underbrace{\log \frac{p_k}{\mu}}_{\text{行为分母的总差异}}
=\underbrace{\log \frac{p_k}{p_0}}_{\text{真实 weight lag}}
+\underbrace{\log \frac{p_0}{\mu}}_{\text{TIM}}.
$$

新 run 上 $p_0=\mu$ 逐位成立，所以下面两种分母得到的 token ratio 和累计 prefix ratio 相同，三组最大累计 logweight 差均为 **0**。这回答了“能否干净分离”：**能，当前测到的 lag 已经不混入 TIM；但准确的权重不意味着低方差的校正。**

严格历史权重在动作 $t$ **之前**结束：$W_t=\exp\{\sum_{j<t}(\log p_k(a_j\mid h_j)-\log\mu(a_j\mid h_j))\}$，因此 $W_0=1$。固定真实旧轨迹，只换已保存的参数，得到：

| 固定 rollout / 权重变化 | 实际更新数 | 128-prefix ESS | 512-prefix ESS |    4096-prefix ESS | 4096-prefix 最大归一化权重 |
| ----------------------- | ---------: | -------------: | -------------: | -----------------: | -------------------------: |
| rollout 30，29→30       |         16 |         23.64% |          5.38% | **2.44%（41 条）** |                 **99.97%** |
| rollout 30，29→31       |         32 |         15.11% |          4.39% | **2.45%（41 条）** |                 **99.72%** |
| rollout 31，30→31       |         16 |          8.93% |          3.21% | **5.07%（37 条）** |                 **62.84%** |

同一批概率的单步指标如下；这里使用 $r_t=p_k(a_t\mid h_t)/\mu(a_t\mid h_t)$，没有沿历史连乘：

| 固定 rollout / 权重变化   | pooled token ESS/N | 平均 $r-1-\log r$（D3） |
| ------------------------- | -----------------: | ----------------------: |
| rollout30，29→30，16 更新 |             94.53% |                 0.02013 |
| rollout30，29→31，32 更新 |             87.76% |                 0.03758 |
| rollout31，30→31，16 更新 |             94.44% |                 0.02179 |

**低至 2%–5% 的是 4096 步 prefix 乘积，不是 REINFORCE-Zero 使用的 token 权重。** pooled token ESS 将同轨迹相关 token 合并，只描述权重集中度；prefix ESS 在仍存活的轨迹子集上计算。两者都不能单独给出真实训练梯度的方差或收益，也不能用长 prefix 退化否定条件动作 IS 恒等式。

第一行的有效样本数只有约 **1.00 条**，第三行约 **1.88 条**。原 run 的对应 16-update ESS 为 2.00% / 5.32%；新旧轨迹不同，不能据此判断 lag 严格变好或变坏，但两次训练都说明长 prefix 下的漂移很大。32-update 对照跨过了另一个训练批；本次没有保存、重建 inner 1/2/4/8，不能据此选择精确的 reuse 阈值。

![对齐消除 inner 0 TIM，但实际更新仍使 prefix ESS 下降](figures/aligned-lag.png)

离线再对这些**真实 prefix 权重**做截断检查，结果如下。这些操作未接入训练，没有声称能改善 RKL 或梯度。

- **仅做上界截断** $\min(W_t,c)$，$c=2,5,10$：三组 4096-prefix 的截断比例都为 **0**，ESS 完全不变。旧轨迹在新参数下的概率已普遍很低；例如 29→30 的 logweight 范围是 $[-256.14,-29.15]$，全部权重远小于 1，不存在可供上界截断的大权重。
- **样本内归一化** $W_t/\sum_i W_t$：能调节尺度，ESS 和单样本集中度不变；它不能补出缺失的高权重历史。
- **双边限制到 $[0.5,2]$**：三组 4096-prefix 的权重全部变成 0.5，ESS 显示为 **100%**。这是抹掉 lag 差异后的高 ESS，不是正确换分布的证据。

因此当前实现继续使用未加权的旧历史局部 KL，不把通用 token TIS 接到 full-vocab loss。若要改变目标历史分布，需要把 detached、严格 prefix 权重与 full-vocab 的每个 hidden row 对齐，在 loss 聚合前应用，并处理 EOS、存活、截断与 token-mean 归一化；仅有公式和高 ESS 不构成训练验收。下一项有判别力的实验是从相同 optimizer 状态测 inner 1/2/4/8，比较更短 reuse 的 RKL、真实 lag 和吞吐，而不是先给长连乘加一个上界。

精选结果见 [aligned TIM / lag 数据](data/aligned-lag.json)和 [SwanLab](https://swanlab.cn/@wnc/MirrorOPD-verl/runs/ez6uvgmn)，完整分数位于 `runs/tim-aligned-lag-20261122`；复算入口为 [`lag_probe.py`](../../../../research/studies/execution_consistency/lag_probe.py)。新 50-outer 已完成 800 次有效更新，51 次固定库 heldout 覆盖均完整，未出现非有限更新或跳过；最终按题 RKL 为 initial **0.2489**、teacher **0.2744**。这些训练指标说明链路稳定，TIM 的判断来自上面的同权重概率比较。

### 在真实 reuse=16 轨迹上回放 CTPO、MinPRO、GSPO、VESPO

使用上面的 TIM 对齐 run，不重新生成或更新模型。分母固定为生成该批轨迹时的 aligned learner，分子取更新后的 checkpoint，因此只测 weight lag。复算包含三个 inner 0 对照、两个 16-update 端点及一个跨批 32-update 端点；不是这些算法各自训练后的结果。没有保存对应 RL advantage，下面将整批分别设为 $A=+1$、$A=-1$，观察两种分支的系数。

下表在零基 action index 4096 上计算，分别有 41、37 条历史存活；严格 prefix 使用此前 4096 个动作。ESS 除以该列的存活历史数。Sequence 方法使用各条**完整保存回答**的 ratio，再在同一存活子集上比较。它们不具有相同的测度或梯度目标。

| 系数 / 分支                              | rollout 30，29→30，16 更新 | rollout 31，30→31，16 更新 |
| ---------------------------------------- | -------------------------: | -------------------------: |
| 当前 token ratio                         |                     98.74% |                     98.40% |
| 严格 prefix IS                           |                      2.44% |                      5.07% |
| 完整 sequence IS                         |                      3.69% |                      2.70% |
| CTPO 正分支：局部累计 ratio              |                      2.44% |                      5.07% |
| CTPO 正分支：反传到当前 score 的累计系数 |                      2.44% |                      2.90% |
| CTPO 负分支：当前 score 系数             |                       全零 |                       全零 |
| MinPRO，系数截到 $[0,5]$                 |                     10.58% |                     17.20% |
| GSPO，几何平均 ratio，尚未 clip          |                    99.991% |                    99.989% |
| GSPO 正分支 score 系数，$\epsilon=0.002$ |                     98.43% |                     98.37% |
| GSPO 负分支 score 系数，$\epsilon=0.002$ |                       全零 |                       全零 |
| VESPO 正分支                             |                      2.68% |                      2.70% |
| VESPO 负分支                             |                      2.49% |                      2.70% |

**CTPO 在这批长历史上没有解除连乘退化。** 使用论文设置 $\epsilon_{\rm low}=0.025$、$\epsilon_{\rm high}=0.05$、$\nu=1/2$。在 4096 附近，负分支的下界约为 $e^{-1.6}=0.202$，实际累计 ratio 远低于它，当前及以后位置的负分支梯度全部被截掉。正分支对小 ratio 仍保留原始值，集中度没有因此改善。原 loss 对累计 ratio 求导，表中的 score 系数是 $H_i^{-1}\sum_{u\ge t}W_{i,\le u}$，只累加未被 clip 屏蔽的位置；这与 detached 当前 prefix 权重不同。

**MinPRO 缓解了集中，但仍明显抑制长历史。** 使用 v2 论文主要设置 $[1-1,1+4]=[0,5]$，在这个位置的平均系数分别约为 0.00642、0.00660。它用历史最小 token ratio 代替连乘，所以 ESS 高于严格 prefix，但不是恢复当前 prefix 分布。作为敏感性对照，改为 $[0.8,1.2]$ 时两批所有系数都变成 0.8，ESS 为 100%；这个数只是下界抹平了差异。

**GSPO 保留可用尺度，代价是主动弱化换分布。** 几何平均 ratio 的均值约为 0.980、0.977，所以接近等权。score 行包含真实求导的 $1/H_i$，这也解释了它比 ratio 行稍低的 ESS；即使 inner 0，此处变长回答的 GSPO score 系数 ESS 也不是 100%。当 clip 半宽为 0.002，负分支在该存活子集全部关闭；放宽到 0.2 时两种分支均保留，ESS 分别为 98.43%、98.37%。不能把 clip 之前的高 ESS 当作负分支仍在学习。

**VESPO 在这里不是提高 ESS 的方案。** 使用官方实现执行默认参数：正分支 $(a,c)=(2,3)$，负分支 $(3,2)$。这些回答的完整 sequence ratio 极小，$\Phi(W)\simeq e^cW^a$，相当于继续锐化已有权重。两批正分支平均系数的自然对数为 −102.54、−95.48；负分支为 −154.51、−143.92。ESS 描述的是这种极小权重之间的相对集中度，不能忽略绝对训练信号已很弱。

三个 inner 0 的原始 ratio 均为 1。跨批 32-update 对照在 4096 位置的 prefix ESS 为 2.45%、MinPRO 为 15.60%、GSPO ratio 为 99.97%、VESPO 两种分支均约 2.44%，没有改变上述判断。现有轨迹支持优先补 inner 1/2/4/8 的实际更新测量，再选择 reuse 预算；不能从端点判断第一次更新在哪里开始退化。Full-vocab OPD 已经对当前动作精确求和，接入这些 RL loss 也不能替代对 prefix 测度的明确选择。

算法公式与原文引用见[统一算法参考](../../../literature/learning-signal/TIM与离策略校正算法参考.md#52-ctpo累计-token-ratio-加位置自适应-clipping)。[精选实测数据](data/off-policy-replay.json)包含 ESS、零支持比例、log mean 和最大归一化权重。CPU 复算入口：

```bash
OMP_NUM_THREADS=2 .venv-tim/bin/python \
  -m examples.mirroropd.research.studies.off_policy.replay_weights \
  --scores runs/tim-aligned-lag-20261122 \
  --output runs/off-policy-replay-20261123/weights.json
```

## 1. REINFORCE-Zero 在做什么

语言模型强化学习通常分成两个系统：**rollout 引擎负责生成答案，learner 负责根据这些答案更新参数**。生成一次长答案很慢，所以异步系统会让两者并行：learner 更新时，rollout 可能还在使用之前的参数。

这会产生两种不同的差异。

| 差异                     | 通俗解释                                 | 即使参数一样也会有吗 | 对应办法                           |
| ------------------------ | ---------------------------------------- | -------------------: | ---------------------------------- |
| 权重版本漂移，weight lag | 答案由旧模型生成，现在用新模型学习       |                   否 | 重要性采样、控制版本滞后、刷新数据 |
| 训练/推理失配，TIM       | 同一模型交给两套浮点程序，算出的概率不同 |               **会** | 两侧执行一致性，TII                |

令 $k$ 是当前 learner 版本，$v$ 是生成数据时的版本，$\mu_v$ 是实际生成引擎的条件动作分布。在固定历史和动作上：

$$
\log\frac{\pi_{\theta_k}}{\mu_v}
=
\underbrace{\log\frac{\pi_{\theta_k}}{\pi_{\theta_v}}}_{\text{权重版本漂移}}
+
\underbrace{\log\frac{\pi_{\theta_v}}{\mu_v}}_{\text{同权重执行失配}}.
$$

REINFORCE-Zero 的核心配方是：**先用 TII 消除第二项，再用未截断 token IS 优化固定 rollout 历史上的局部 surrogate。** 它没有 prefix IS；论文§4.1 明确保留旧历史分布，§4.2 的无偏恒等式只对固定历史的动作取期望。终局 reward 来自旧 suffix 时，也不自动等于当前策略未来值。论文、Molt 实现及 PPO/TRPO 依据见[文献核对](../../../literature/learning-signal/2026-11-16-prefix与sequence-IS调研.md#reinforce-zero为什么没有-prefix-is)。Zero 指的是同权重执行失配为零，不是学习率为零或没有策略更新。

TII 有两个组成部分：引擎内部使用 batch-invariant 算子，让一个请求的数值不随邻居和执行形状改变；训练侧再匹配这些算子的 forward。只让程序每次重复运行得到相同结果，还不够：两个程序可以分别稳定，却稳定地产生不同的概率。

### 为什么同一套参数会算出不同的数

浮点数运算有舍入。先加再舍入、分段求和后再合并、将多个运算融合后只舍入一次，结果可能不同。BF16 下这些差异更明显。矩阵乘、RMSNorm、attention 和 RoPE 都可能参与；差异经过多层网络，最后体现为 token 概率不同。

因此，TII 需要匹配实际执行算子、精度和舍入位置，而不只是数学公式一致。REINFORCE-Zero 提供的一致性流程来自 Molt；早期消融在 vLLM 0.18 上完成，下面单独记录升级到 0.28 的生产验证。

### IS、TIS、PPO clipping 各是什么

重要性采样 IS 是“按新旧分布的概率比重加权”。在某个固定历史上，令旧行为分布为 $q$、目标分布为 $p$：

$$
\mathbb E_{a\sim q}\left[\frac{p(a)}{q(a)}g(a)\right]
=\mathbb E_{a\sim p}[g(a)].
$$

例如某动作在旧分布概率为 0.1、在目标分布为 0.2，它在旧样本中出现得偏少，权重应为 2。这个恒等式要求支持集适当覆盖；概率比很大时，有限样本的方差也可能很大。

- **IS**：使用原始概率比。
- **TIS**：截断重要性权重，例如 $\min(w,c)$，以引入偏差换取较低方差。
- **PPO clipping**：按 advantage 符号构造 clipped surrogate；与简单截断权重并非完全同一件事。
- **Score centering**：修正 score 的均值漂移；一般不能恢复完整的目标协方差，也不等于 IS。

REINFORCE-Zero 用同一道题多条答案的组内平均 reward 作 baseline：$A_i=R_i-\bar R$，优化

$$
\widehat{\mathcal L}
=-\frac{1}{B}\sum_i\frac{1}{T_i}\sum_t
A_i\frac{\pi_\theta(a_{it}\mid h_{it})}{\mu_i(a_{it}\mid h_{it})}.
$$

advantage 和行为概率固定，对 learner 分子求导。其主配方不使用 ratio clipping 或样本拒绝。论文强调：**IS 的条件动作均值校正成立，不代表更新方差就能控制住；先对齐 kernel 能减少执行失配造成的权重尖峰。** 这也不是“token IS 已完整校正所有历史访问分布”的声明。

来源：[算法说明](https://github.com/hijkzzz/REINFORCE-Zero/blob/main/ALGORITHM.md)、[项目说明](https://github.com/hijkzzz/REINFORCE-Zero)。

## 2. 我们的 5% ESS 说明了什么

我们在 checkpoint 30 生成的 rollout 31 上、没有执行本批更新之前，复现了 **4096-prefix ESS = 5.17%**。与此同时，逐 token ESS 仍有 **99.873%**。

令

$$
d_{i,t}=\log p_\theta(a_{i,t}\mid h_{i,t})-\log\mu_\theta(a_{i,t}\mid h_{i,t}),
\qquad w_{i,H}=\exp\left(\sum_{t=0}^{H-1}d_{i,t}\right).
$$

我们计算的相对 ESS 为

$$
\frac{\mathrm{ESS}_H}{N_H}
=\frac{(\sum_iw_{i,H})^2}{N_H\sum_iw_{i,H}^2}.
$$

每个位置只有小差异，但几千个 log-ratio 相加后，轨迹权重会高度集中。此次 31 条长轨迹的绝对 ESS 约 **1.60**，最大一条占归一化权重 **78.36%**。**5% 不是 token 正确率，也不是 RKL；它描述这批历史的重要性权重集中程度。**

代码和实验已经确认了两个执行差异来源：

1. 相同真实 hidden 输入第一层 RMSNorm，HF eager 与实际 vLLM compiled 算子有 **26.92% 的 BF16 元素不同**。因此差异可以在 attention 之前产生。
2. 默认 vLLM 的 decode 自身随 batch 组成改变结果；单请求和原 batch 对照的 128 个 token 中，**39.84% 的 logprob 位模式不同**。只关闭 compile 没有解决。

我们随后对齐了 norm、packed QKV/gate-up、activation、RoPE、paged attention、head 和 scorer：

| checkpoint 30，同一批保存历史         | logprob 不同的 token 比例 | 4096-prefix ESS |
| ------------------------------------- | ------------------------: | --------------: |
| 原 learner vs 历史 rollout            |                  存在差异 |       **5.17%** |
| 原 learner vs 新 compiled prefill     |                    69.40% |       **6.09%** |
| 原 learner vs 新 BI prefill，仅改引擎 |                    69.33% |       **7.75%** |
| 共同算子 learner vs 新 BI prefill     |                    **0%** |        **100%** |

最后一行覆盖 **64 条历史、278,042 个 token**；另外 **3,968 个实际强制 decode token** 也与共同算子 learner 逐位相同。BI 引擎的重复、反序和已测单请求对照均通过。

这些结果说明，**两侧共同对齐是已经得到实验支持的修复方向**。100% 比较的是新的共同执行路径，不能理解为旧行为 logprob 已被追溯修好。新引擎加载后的参数已逐项核对；旧 rollout 当时没有逐项 dump refit 权重，因此历史 5.17% 的每一部分不能全部追溯分摊到某个 kernel。

另一个问题仍在：固定历史上，checkpoint 29→30 的 16 次更新已有 4096-prefix ESS **2.00%**，30→31 为 **5.32%**。这是权重更新本身的漂移，TII 不会将它消除。

### 实验条件与其他对照

checkpoint 29、30、31 对应更新后的权重，分别配对 rollout 30、31、32；每批 64 条历史，4096-prefix 的存活样本数分别为 50、31、40。同权重 prefix ESS 分别为 11.18%、5.17%、14.56%。原 learner 的重复评分逐位一致，反序且改变 packed token budget 16384→8192 的对照也未解释低 ESS。

原生 full-vocab 支持集与 tokenizer 合法 ID 支持集的差异很小；旧 probe 的 FP32 operands 与原生投影的 prefix ESS 约为 99.99998%。单独将 head 输出舍入 BF16，rollout 31 的 ESS 也只有约 10.29%。只替换 compiled norm 得到 21.99%，只替换 RoPE cache 为 9.13%，两者合用为 14.29%，均未完整对齐。

BI 引擎中，prefill/decode、decode 重复和单请求对照的位差异均为零；默认 compiled 分别为 1.285%、1.361%、39.844%，eager 为 27.041%、4.032%、32.813%。decode 采用 31 条长历史，在 offset 0/128/1024/4096 各强制续写 32 token；单请求对照包含其中一条历史的四个窗口。当前结果覆盖 TP1 forward，未验收 FSDP/backward、完整词表逐项概率或连续 4096 步 decode。

![同权重差异随 prefix 累积](figures/tim-accumulation.png)

精选数据见 [kernel 对照](data/kernel-controls.json)、[norm 对照](data/same-input-norm.json)、[同权重与更新漂移](data/tim-summary.json)和[累积分析](data/tim-deep-analysis.json)。

## 3. 为什么 full-vocab OPD 不能直接照搬 token IS

REINFORCE-Zero 的更新使用采样动作上的 advantage 和 score；我们的当前位置目标已经完整枚举词表：

$$
f_\theta(h_t)
=D_{\mathrm{KL}}\bigl(p_\theta(\cdot\mid h_t)\Vert T(\cdot\mid h_t)\bigr)
=\sum_a p_\theta(a\mid h_t)\log\frac{p_\theta(a\mid h_t)}{T(a\mid h_t)}.
$$

这里要分开两层随机性：**到达哪个历史是采样的；在这个历史上计算所有动作的 KL 是枚举的。** Full-vocab 消除了当前位置动作求和的采样误差，没有消除历史分布差异。

当前 `future.mode=none` 的更新，大意是在 rollout 提供的历史上平均 $\nabla_\theta f_\theta(h_t)$。如果想把历史采样从 $d_\mu$ 改为当前策略的访问分布，对固定位置的局部梯度需要严格 prefix 比：

$$
W_t=\prod_{j<t}\frac{p_\theta(a_j\mid h_j)}{\mu(a_j\mid h_j)},
\qquad
\mathbb E_{h_t\sim d_\mu}
\left[\operatorname{stopgrad}(W_t)\nabla_\theta f_\theta(h_t)\right].
$$

**不能仅乘当前位置 $p_\theta(a_t\mid h_t)/\mu(a_t\mid h_t)$，也不能把整条回答的权重广播给每个位置当作严格 prefix 修正。** prefix 权重应在当前位置动作之前结束；位置 0 的权重为 1。EOS、生存条件、截断以及 token-mean 的归一化也需要明确处理。

低 ESS 正说明这种长 prefix 权重的方差风险。先修复 TIM，再减少旧历史滞后，通常比立刻对 reuse 16 加上长连乘更值得优先验证。若之后仍需要 prefix 修正，可以比较 raw、截断和归一化版本，但要分别报告偏差选择、ESS 与梯度集中程度。

### `future.mode` 又是什么

它处理的是“现在选的动作，会影响未来走到哪些历史，以及未来的 KL”，和 IS 的换分布不是同一件事。

以未归一化的序列 KL 总和为例，若目标是

$$
J(\theta)=\mathbb E_{\tau\sim p_\theta}\left[\sum_t f_\theta(h_t)\right],
$$

其梯度除了局部项，还有未来 credit：

$$
\nabla J
=\mathbb E\left[
\sum_t\nabla f_\theta(h_t)
+\sum_j\nabla\log p_\theta(a_j\mid h_j)
\sum_{t>j}f_\theta(h_t)
\right].
$$

代码的 `future` 分支实现严格后缀 cost 配合 sampled-action score 的机制；`sum`、`mean`、discounted 版本对应不同 credit 约定。上式用于解释机制，不将所有模式及当前 token-mean reduction 都视为同一个序列目标。**`future=none` 是当前局部更新的算法选择；打开 future 不会自动修复 TIM 或完成 off-policy 校正。**

## 4. 顺着实际代码看，改造应该放在哪里

历史接入时的训练链条如下；当前 prefix 执行与实现状态见[Prefix 统计](../../architecture/prefix-statistics.md)和[Prefix 执行](../../architecture/prefix-execution.md)：

```text
FSDP 模型构建：packed HF + 所选 native/aligned 执行 + full-vocab adapter
    → _full_vocab_output：对齐预测位置，取学生 / 教师 hidden
    → _train_full_vocab：构建 PackedReduction，调用被 FSDP 包装的 head
    → full_vocab_objective_result：选择 RKL / mirror / future 执行路径
    → head 投影 + 分块全词表 KL + VJP
    → distillation_loss：做全局 reduction 和 loss scaling
```

| 历史代码入口                                                                                                                                           | 接入时职责                                                                | 当时的后续设计                                                                       |
| ------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| [`execution.py`](../../../../../../verl/workers/config/execution.py) / [`vllm_aligned.py`](../../../../../../verl/models/transformers/vllm_aligned.py) | 已集中派生环境、安装学生实例 adapter 和 V2 动作 readout                   | 保持一份数值实现；优化后复验 TIM/VJP                                                 |
| [`transformer_impl.py`](../../../../../../verl/workers/engine/fsdp/transformer_impl.py)                                                                | 已有 aligned 构建、包装 head、full-vocab 训练/读数与普通 no-grad 动作评分 | 若启用 prefix，补 teacher-free 全历史动作评分请求，不复用需要 teacher 的 RKL readout |
| [`engine_workers.py`](../../../../../../verl/workers/engine_workers.py)                                                                                | 一个 actor-call 内迭代 reuse，管理原驻留和 optimizer                      | 每个逻辑 update 前可选准备 detached 权重，不嵌套 infer context                       |
| [`reduction.py`](../../../../../../verl/trainer/distillation/reduction.py) / [`padding.py`](../../../../../../verl/workers/utils/padding.py)           | 目前 row weights 只实现回答长度聚合，未读取 behavior prefix 字段          | 可选 state weights 按 response 坐标映射到 packed loss rows，与长度权相乘             |
| [`full_vocab.py`](../../../../../../verl/trainer/distillation/full_vocab.py) / [`vjp.py`](../../../../../../verl/trainer/distillation/vjp.py)          | 公共目标与逐行 VJP，future 另有后缀 credit                                | 沿用同一通路验证非均匀权；raw KL 与 weighted objective 分别观测                      |
| [`losses.py`](../../../../../../verl/trainer/distillation/losses.py) / [`config.py`](../../../../../../verl/utils/config.py)                           | 汇总缩放；mirror 拒绝通用 IS/RS/bypass                                    | 保持目标语义与校验，不在 scalar loss 外乘平均 token ratio                            |

`rollout.full_determinism` 提供引擎 BI，不单独替换 learner；TII 诊断由 `forward_implementation=vllm_aligned` 集中选择。上表保留当时的改造边界；Prefix 后续已有实现，当前行为与能力范围以[Prefix 统计](../../architecture/prefix-statistics.md)和[Prefix 执行](../../architecture/prefix-execution.md)为准，不再把原接入提案当作未实现状态。

### 上游实际怎样接线

REINFORCE-Zero 仓库的 [SOURCE](https://github.com/hijkzzz/REINFORCE-Zero/blob/main/skills/train-inference-consistency/SOURCE.md) 将训练实现指向 Molt。公开 `main` 提供 [actor 评分](https://github.com/NVIDIA-NeMo/labs-molt/blob/a0038bb323666ecf9289481f01dfcd0d9e0e8e66/molt/models/actor.py)和 [mismatch_metrics](https://github.com/NVIDIA-NeMo/labs-molt/blob/a0038bb323666ecf9289481f01dfcd0d9e0e8e66/molt/models/utils.py)，后者按 FP32 logprob 的 int32 位模式统计失配。早期核查时指南的 `jianh/batch-invariant` 分支无法拉取；目前可访问的[Molt 主线 loss](https://github.com/NVIDIA-NeMo/labs-molt/blob/647788d19233a69cc6c82e9e0201ffd774e17cc2/molt/models/loss.py)已单独核对，其通用 gate/clip 不能与论文主配方混用。可访问的历史 [PR #132](https://github.com/NVIDIA-NeMo/labs-molt/pull/132) 展示了具体 adapter，不能把该历史版本当作论文完整发布代码。

在这个历史实现的 [`molt/models/base.py`](https://github.com/NVIDIA-NeMo/labs-molt/blob/48c239a8606a3777590352c6dbf1619a0ef05605/molt/models/base.py) 中：

- `_VllmBatchInvariantLinear` 的 forward 调 vLLM BI linear，backward 用 $G W$ 和 $G^T X$。QKV、gate/up 通过图内拼接保留原参数归属，o/down/head 也走共同 linear。
- `_VllmBatchInvariantRMSNorm` 调 vLLM norm，backward 用 FP32 解析公式；residual 分支显式传递 residual 的梯度。
- `_VllmFA2Forward` 的 forward 调 vLLM FlashAttention，backward 重新运行训练版 FlashAttention 后取 VJP，使 O 与 LSE 来自同一次训练计算。
- RoPE、融合 residual/norm 和 head 分别接入，模型加载后按显式开关安装；这些开关本身不构成端到端一致性的证明。

上游指南采用同一原则：**推理 kernel 决定 forward 数值；backward 对同一实数函数求导，BF16 舍入按 identity 处理，不要求梯度逐位相同。** 不需要将推理调度器搬进训练，也不需要为所有算子重新写 CUDA backward。参考版本采用 vLLM 0.28；早期本机 vLLM 0.18 探针的 Hopper BI linear 主要固定 cuBLAS workspace，而非照搬参考版本的 Triton GEMM 路线。

### 早期研究 adapter 与训练证据

以下为 vLLM0.18 阶段的历史测量；当前生产实现使用`verl.models.transformers.vllm_aligned`与 0.28/V2，见本页开头。[`trainable.py`](../../../../research/studies/execution_consistency/trainable.py) 在现有 HF Qwen3 实例上安装共同算子，保留 Parameter 与 state-dict 名称。`VisibleForward` 保存输入，forward 调实际 vLLM 算子，backward 对原生数学实现重算 VJP。norm 和 activation 使用 FP32 公式，RoPE 使用同一 GPU cache，attention forward 用本机 vLLM paged Triton kernel、backward 用训练版 FlashAttention。packed 输入通过 position reset 分隔，QKV/gate-up 不再 detach。当前 attention 按序列循环，适合先验收正确性，后续应改成单次 varlen 调用以减少 launch 和 CPU 同步。

**head 路线现在有了实测依据：保留现有 FP32 full-vocab 投影，让 rollout 的 bias-free head 使用同样的 `torch.mm(..., out_dtype=torch.float32)`。** 学生 backbone 和 operands 仍为 BF16；不会先计算 FP32 后再截成 BF16 来制造一致。另一组 BF16 head 对照也保留，作为不同数值策略单独比较。

实际短批使用 checkpoint 30、原教师 Qwen3-4B-Instruct-2507、rollout 31 前两条历史，各取 128 个响应 token，完整序列为 199／207 token。FP32 master、BF16 compute、AdamW LR1e-6、wd0.01、clip1、两次更新、activation checkpoint 开启，full-vocab `precompute_fused`、原 FP32 head、`future=none`。这两次是新建 optimizer 的训练 smoke，不是恢复原 optimizer 连续训练。

| 核验                                 | 观察                                                                                                                        |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| 独立 FP64 参考的算子 VJP             | norm／SiLU／RoPE／17、129、257 长 GQA attention，相对 L2 误差 0.16%–0.33%                                                   |
| 未分片短批训练                       | 310 个参数张量均有有限梯度；固定教师目标后 RKL 0.45309 → 0.44670；packed 与单条 hidden 逐位相同                             |
| 两卡 FSDP2＋现有 model/head callback | 两 rank forward 与未分片评分逐位相同；两次更新、每 rank 310 组 optimizer state；loss 与未分片逐次相同，跨 rank 的 norm 一致 |
| 更新前与更新后的真实 vLLM            | BF16／FP32 两种 head，各 256 prefill＋256 forced decode token，均为 0 位差异；refit 后每个部署参数逐张量相等                |

首次训练探针捕获到教师 hidden 非有限，因此用独立、BI 关闭进程导出的有限 hidden/head 固定教师目标。两条训练路径的 loss 在两次更新上逐次相同；与独立 FP64 逐行公式的平均差小于 $6\times10^{-8}$。后续共置验证将数值环境与设备上下文分开检查，结果见下一节。

短批指标见 [SwanLab](https://swanlab.cn/@wnc/MirrorOPD-verl/runs/3njg4ebj)。精选结果见[可训练验证数据](data/trainable-validation.json)，命令见[研究代码说明](../../../../research/studies/execution_consistency/README.md#可训练一致性验证)。

### 逐项修改：必要性与成本

修改分为运行环境、学生 backbone、输出概率、反向传播和训练接线。共同原则是保持数学函数与参数含义，统一浮点执行顺序、融合方式和舍入位置。full-vocab RKL、数据、学习率与 `future=none` 不因 TIM 对齐而改变。

| 部分           | 具体修改与原理                                                                                   | 代码影响                                                          |
| -------------- | ------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------- |
| BI 运行环境    | Hopper 上约束 cuBLAS workspace／低精度 reduction，并统一 softmax 等归约；避免 batch 形状改变数值 | 复用 rollout 环境传播；训练端需显式接入，避免全局覆盖影响共置教师 |
| RMSNorm        | 学生使用 vLLM 的 norm 前向，统一平方和、缩放与 BF16 舍入顺序                                     | 实例级替换各层 norm，包括 Q/K norm；Parameter 不变                |
| QKV 与 gate/up | 将权重在计算图中拼接，用一次矩阵乘模拟 vLLM 的融合投影；梯度回到原始参数                         | attention／MLP forward；不是把多条训练样本合成一条序列            |
| SiLU×up        | 使用 vLLM 融合激活，避免中间 BF16 张量带来的额外舍入                                             | MLP 中一个局部算子                                                |
| RoPE           | 使用相同 cos/sin cache 和旋转算子，统一频率生成、cache 精度与乘加舍入                            | 一份非持久 cache，加 Q/K 旋转；不改位置编码公式                   |
| attention      | 前向使用与推理一致的 attention kernel，保持 causal mask 和 packed 序列边界                       | attention forward；当前逐序列调用，后续优化 varlen 与 launch      |
| head／scorer   | 保留训练现有 BF16 operands→FP32 logits，让 rollout head 配合；统一有效词表和归一化               | rollout bias-free head 的投影与评分；不把整个模型改成 FP32        |
| backward       | 推理算子前向配套同一实数函数的原生 VJP；attention 重算训练版 O／LSE 后反传                       | 共用 autograd wrapper；保留 FSDP 参数身份与 optimizer state 格式  |

为测每项必要性，用 checkpoint 30 和 rollout 31 的固定 64 条历史，各保留前 4097 个响应位置；共评分 191,929 token，4096-prefix 有 31 条历史。以完整对齐、FP32 head 的学生为参考，每次撤掉一项修改。这里比较同权重执行，不含 weight lag；这些历史来自原 rollout，属于固定输入诊断。ESS 的方向是被测路径概率除以参考概率。消融代码见 [`ablation.py`](../../../../research/studies/execution_consistency/ablation.py)。

| 路径                   | 4096-prefix ESS | logprob 位差异比例 | 短批 forward＋backward | 较长批 forward＋backward |
| ---------------------- | --------------: | -----------------: | ---------------------: | -----------------------: |
| 完整对齐参考           |            100% |                 0% |               263.9 ms |                 355.3 ms |
| 原生训练路径           |           6.25% |             63.19% |               175.9 ms |                 264.3 ms |
| 撤掉进程级 BI 环境     |      99.999995% |             41.68% |               230.6 ms |                 306.4 ms |
| 撤掉 norm 对齐         |          26.58% |             62.78% |               272.5 ms |                 353.9 ms |
| 撤掉 QKV／gate-up 合并 |            100% |                 0% |               297.3 ms |                 371.5 ms |
| 撤掉 SiLU 融合         |            100% |                 0% |               270.7 ms |                 347.1 ms |
| 撤掉 RoPE 对齐         |           3.23% |             75.08% |               281.2 ms |                 360.7 ms |
| 撤掉 attention 对齐    |          37.73% |             62.35% |               246.2 ms |                 319.3 ms |

计时在新进程、每条路径一张 H800 上进行：短批完整长度 199／207，较长批 1106／1509；BF16 compute、activation checkpoint、同一 full-vocab `precompute_fused` 实现、各路径固定合成目标，2 次 warmup＋7 次计时取中位数。不含教师、optimizer、通信与生成。完整对齐较原路径耗时分别增加 50.0%／34.4%；较长批峰值 allocated memory 为 7.03／7.09 GiB，未出现明显显存增加。毫秒级小差异按波动解释，不能将各项耗时差或 ESS 差相加。

**RoPE、norm、attention 是本批长历史上的主要一致性要求。** 其中 norm／RoPE 的一致性收益没有伴随明显计时损失；撤掉 attention 对齐能节省约 36 ms，但 ESS 降至 37.73%。融合投影在本机 H800 的这批形状上不改变概率，反而降低 launch 成本；SiLU 两条前向也恰好相同，不应声称这两项解释了旧 5% ESS。撤掉运行环境后 ESS 仍很高，却已有位差异，这说明 ESS 不能取代 batch／decode 一致性验收，也不能凭本批结果删除 BI 配置。

head 单独对照保持相同 hidden，仅将 FP32 logits 舍入 BF16，再执行相同评分：4096-prefix ESS 为 **57.55%**。因此必须统一 head 精度。保留 FP32 head 的独立投影＋mask＋log-softmax 测试中，64／256 token 耗时为 0.592／0.908 ms，BF16 输出后转 FP32 则为 0.619／1.003 ms；未观察到速度损失。FP32 原始 logits 缓冲区是 BF16 的两倍，256 token 时约 148.4 MiB 对 74.2 MiB；评分本身还需要 FP32 张量，因此这不是总显存翻倍，也不是 decode 吞吐测量。

随后用真实 BI vLLM＋FP32 head 给这批长历史重评分。诊断初版只保留 tokenizer 的 151,669 个 ID，而 vLLM 按模型的 151,936 项归一化：191,929 token 中有 61 项不同，最大差 $4.77\times10^{-7}$，4096-prefix ESS 为 99.9999999999%。固定相同 hidden，将诊断改成完整模型词表归一化后，**191,929 token 全部逐位一致，4096-prefix ESS 为 100%**；另外 5,984 个实际 forced decode token 也逐位一致。屏蔽词表的重复评分也逐位一致，定位了这 61 项差异的来源。上表消融保留统一的 tokenizer 支持集，不能把参考行的自比较当作引擎验收；真实 vLLM 验收使用完整模型词表，与现有 full-vocab 投影相符。前一次 5.17% 是原历史行为概率对照，本轮 6.25% 是新对齐评分对照，比较对象不同。

现有可训练 adapter 为 188 行，共用 paged attention 辅助为 42 行；这反映当前研究实现规模，不包含验证脚本，也不代表生产接线的最终 diff。生产改造的主体是这个局部 adapter，以及模型构建、rollout head 和配置入口；现有 loss 与 checkpoint 格式可保留。实验数据见[模块消融](data/component-ablation.json)，指标见 [SwanLab](https://swanlab.cn/@wnc/MirrorOPD-verl/runs/8w3u8kvs)。

### 生产边界：共置教师与 FSDP

**学生只调用所需 kernel，训练进程不执行全局 BI 初始化。** 在 vLLM 0.18／Torch 2.10／H800 上，用上述短批在新进程分别测试原生教师、最小 Hopper 设置和完整 BI。教师与学生同进程、分占前两卡；最小设置固定 workspace、禁用低精度 reduction、选用 cuBLASLt 和 IEEE FP32 matmul，学生显式调用共同算子与 scorer。

| 对照                                     |    元素数 |  不同项 | 最大绝对差 |
| ---------------------------------------- | --------: | ------: | ---------: |
| 最小设置：教师 vs 原生教师，安装学生前后 | 1,039,360 |   **0** |      **0** |
| 最小设置：学生 hidden vs 完整 BI         |   524,288 |   **0** |      **0** |
| 最小设置：学生动作 logprob vs 完整 BI    |       256 |   **0** |      **0** |
| 完整 BI：教师 vs 原生教师                | 1,039,360 | 897,894 |      4.125 |

正确设备上下文下三条路径均有限。完整 BI 的首次尝试还暴露了全局 `torch.bmm` 替换在当前设备与输入设备不一致时的 Triton 指针错误，显式进入教师设备上下文后消失。因此，早先教师非有限不能单凭相关性归因于某个 BI 算子；本次能够确定的是，全局 BI 会明显改变教师前向，而最小设置在这个短批上同时保持学生对齐和教师原生数值。

FSDP 探针也改用生产的 `apply_fsdp2`，覆盖 decoder、独立 embedding/head 和 root 包装，不再只手动包装 decoder/root。两 rank 的 FP32／BF16 head 动作评分均与未分片参考逐位相同；两次更新 RKL 为 **0.45308587 → 0.44670099**，grad norm 为 30.68268／30.42071，每 rank 310 组 optimizer state，梯度均有限。

这些结果支持保留共置教师和原 FSDP 链。条件仍是固定短批、从 BF16 导出建立的 FP32 参数及新建 optimizer；原 FP32 master 的 meta 加载、offload／resume、长序列和新版完整服务由生产闭环验收。精选数据见[生产边界验证](data/production-boundaries.json)，指标已上传 [SwanLab](https://swanlab.cn/@wnc/MirrorOPD-verl/runs/svl55f29)。

### 当前生产接入与剩余工作

完整走读、代码归属与验收见 [TIM 执行一致性生产接入记录](../../../../.agents/notes/proposed/architecture/2026-11-22-TIM执行一致性生产接入.md)。生产代码固定 vLLM 0.28 V2、原生 FP32 head 与学生实例 adapter；保留 full-vocab 目标、FP32 master 和同步链。当前配置见[运行时说明](../../training/runtime.md#学生与-vllm-的执行对齐)，新版短闭环证据见[本页开头](#vllm-028-生产验证)，复建环境见[部署说明](../../../../../../meituan/README.md#python-与-vllm-028-环境)。

生产生成与 learner 评分使用相同 tokenizer 支持集。公共 sampler 已接入 V2 的 `sampler.sample`，动作 readout 使用 V2 的 `compute_token_logprobs`，并在上述真实服务探针中逐位对照。独立裸词表探针的历史结果不包含这层支持集规则。

真实 rollout→update→refit 和 800 次正式更新已完成，长历史动作回放也已通过。后续性能改动需继续验证概率和梯度，再做相同数据长度下的完整 outer 吞吐对照。此前 2 次 warmup＋5 次计时的独立 benchmark 保留在[可训练验证数据](data/trainable-validation.json)，逐项成本以上一节 7 次计时的消融为准。

## 5. 现在到底开不开“修正”

以下建议描述原 TII 实验阶段；新运行的执行配置和读数频率以本页顶部及运行指南为准。

| 机制                                                       | 当前建议                  | 理由                                                       |
| ---------------------------------------------------------- | ------------------------- | ---------------------------------------------------------- |
| 引擎 batch invariance + learner 共同 forward               | **已接入并验证**          | 已有真实历史上位差异为零的证据                             |
| 通用 `algorithm.rollout_correction.rollout_is=token` / TIS | **当前不开**              | 现代码拒绝，且它校正采样动作，不等于 full-vocab 的历史修正 |
| 通用 `rollout_is=sequence`                                 | **当前不开**              | 整条序列权重与每个位置的严格 prefix 权重不同               |
| full-vocab 专用 prefix correction                          | **第二阶段做独立消融**    | 需要真实行为概率、正确的行映射、权重/梯度实现和方差控制    |
| `future.mode`                                              | **TIM 验证阶段保持 none** | 它改变梯度目标；之后单独研究 future credit                 |
| 更频繁生成新 rollout，减少 reuse                           | **对齐后优先比较**        | 直接减少旧历史滞后，不引入长 prefix 连乘                   |

原运行的配置是 `rollout_is=null`、`rollout_rs=null`、`bypass_mode=false`、`score_centering=false`。当前 mirror 的配置校验明确不支持这些通用修正；full-vocab loss hidden 分支也没有读取 `rollout_is_weights`。

建议按以下顺序推进，保持每个实验能解释：

1. **保持已验证的 TII。** 当前 full-vocab RKL、future=none 已跑完 50outer；后续优化继续复验同权重概率和 VJP。
2. **补测 reuse 中间轨迹。** 已有 inner0 和 16-update 端点，下一步从同一 model/optimizer 补 inner1/2/4/8 的 token 与 prefix 指标，稀疏 held-out 读数，比较较短 reuse 的收益/吞吐。
3. **再研究校正。** 固定已对齐实现，分别比较局部更新、prefix 加权局部更新和 future credit；不要一次同时更改三项。

实验指标见 [SwanLab](https://swanlab.cn/@wnc/MirrorOPD-verl/runs/228plrrw)。原始评分、恢复 checkpoint 与冻结训练源码保留在运行资产中；本目录只维护正文、绘图表和精选结果。
