### 前 10% 是否仍难对齐：绝对误差与密度

以下仍为完整 320 条固定历史的正式 population 加权统计。段内 KL 是该段贡献除以 token 权重；它与全回答均值的比值等于 loss 份额除以 token 份额，能区分‘占了约十分之一’与‘密度特别高’。

| 目标／bank | 前10%贡献：u0→u160→u960 | u960 loss份额／相对全回答密度 | 初始→终态绝对降低 |
| --- | --- | --- | ---: |
| RKL／public_initial | 0.04445→0.03121→0.02460 | 10.76%／1.08倍 | 44.65% |
| RKL／public_teacher | 0.05204→0.03551→0.02640 | 10.56%／1.06倍 | 49.27% |
| FKL／public_initial | 0.02960→0.01958→0.01583 | 10.10%／1.01倍 | 46.54% |
| FKL／public_teacher | 0.03081→0.02327→0.01799 | 11.59%／1.16倍 | 41.62% |

前 10% 仍未完全对齐，但终态密度约为全回答的 1.01–1.16 倍，不能说大部分平台集中在那里。最高密度仍在 10%–20%。另外，teacher 库 FKL 前10%的份额接近不变，绝对误差仍明显下降，说明组成比例不能替代学习进度。

### 按自身 loss 与梯度交叉分类：成员变化和固定组变化

本节复用前述 CPU 全跨度小样本，不增加模型前向或正式评分。每个目标独立按自身 KL 和自身 logit 梯度L1 分组：aligned 为 KL<.01；其余按梯度 <.01、.01–.1、≥.1 分为 weak／medium／strong。这些是便于复算的绝对描述阈值，不是收敛定理或跨目标等价尺度。完整 4×4 网格和多阈值敏感性表一并保留。

![逐阶段 loss 与梯度组成](../../../figures/prefix-alignment/qwen-b256-loss-gradient-components.png)

| 目标／bank／当前组 | loss份额：u0→u160→u960 | u960位置权重／梯度L1份额 |
| --- | --- | --- |
| RKL／public_initial／aligned | 0.05%→0.12%→0.12% | 53.75%／0.51% |
| RKL／public_initial／residual_weak | 1.19%→4.76%→0.59% | 2.76%／0.05% |
| RKL／public_initial／residual_medium | 2.46%→1.30%→3.62% | 7.75%／1.67% |
| RKL／public_initial／residual_strong | 96.29%→93.82%→95.67% | 35.74%／97.77% |
| RKL／public_teacher／aligned | 0.10%→0.15%→0.18% | 68.75%／0.76% |
| RKL／public_teacher／residual_weak | 0.03%→0.11%→0.35% | 1.50%／0.03% |
| RKL／public_teacher／residual_medium | 1.78%→5.17%→3.58% | 5.24%／1.43% |
| RKL／public_teacher／residual_strong | 98.09%→94.57%→95.88% | 24.51%／97.78% |
| FKL／public_initial／aligned | 0.05%→0.17%→0.28% | 45.50%／0.57% |
| FKL／public_initial／residual_weak | 0.03%→0.00%→0.00% | 0.00%／0.00% |
| FKL／public_initial／residual_medium | 1.12%→0.77%→1.40% | 9.51%／2.29% |
| FKL／public_initial／residual_strong | 98.81%→99.06%→98.32% | 44.99%／97.14% |
| FKL／public_teacher／aligned | 0.18%→0.28%→0.34% | 57.98%／0.89% |
| FKL／public_teacher／residual_weak | 0.01%→0.00%→0.00% | 0.00%／0.00% |
| FKL／public_teacher／residual_medium | 0.89%→0.86%→1.13% | 8.76%／2.18% |
| FKL／public_teacher／residual_strong | 98.93%→98.86%→98.53% | 33.26%／96.93% |

在这批样本与上述阈值下，终态残差中仍有强局部梯度的组占 RKL loss 的 95.7%／95.9%，FKL 的 98.3%／98.5%（initial／teacher）；弱梯度残差仅占 RKL 的 0.59%／0.35%，FKL 未检出。因此‘平台主要剩下高 loss 但 logit 梯度很弱的位置’不符合本次样本读数。

| 目标／bank | KL≥1的位置权重：u0→u160→u960 | 该组loss份额：u0→u160→u960 | u960梯度L1份额 |
| --- | --- | --- | ---: |
| FKL／public_initial | 13.99%→7.50%→5.50% | 78.04%→53.44%→45.00% | 27.46% |
| FKL／public_teacher | 8.49%→4.50%→4.76% | 75.19%→44.34%→50.15% | 30.99% |
| RKL／public_initial | 14.50%→8.25%→7.50% | 80.66%→67.46%→67.96% | 37.17% |
| RKL／public_teacher | 12.00%→8.01%→6.51% | 79.46%→77.25%→74.49% | 52.37% |

大误差位置明显减少，但 RKL 终态约 6.5%–7.5% 的位置仍贡献约 68%–74% 的 loss，也贡献约 37%–52% 的 logit L1；其集中不能等同于梯度消失。FKL 的大误差组终态占约 4.8%–5.5% 位置、45%–50% loss；其余 loss 更多落在中等误差位置。

| 目标／bank | KL<.01的位置权重：u0→u160→u960 |
| --- | --- |
| FKL／public_initial | 48.50%→43.25%→45.50% |
| FKL／public_teacher | 63.23%→55.23%→57.98% |
| RKL／public_initial | 48.00%→53.50%→53.75% |
| RKL／public_teacher | 58.22%→66.49%→68.75% |

RKL 小误差位置占比增加，但后期增幅减小；FKL 平均 loss 下降时，KL<.01 的位置占比却可低于初始。这说明其改善并非所有位置一起向零收缩：修复大误差的同时，一部分原本接近对齐的位置也出现小幅失配。不能把误差均值降低直接解释为处处更接近。

下一表固定各阶段起点的组成员，gain=Σw max(L起−L终,0)，harm=Σw max(L终−L起,0)。该样本测到了逐 token 的改善与退步；不同于完整 panel 的逐题×decile 统计，不能混加或外推。

| 目标／bank／阶段／起点组 | 起点→终点loss贡献 | gain／harm／净降低 |
| --- | --- | --- |
| RKL／public_initial／0→160／aligned | 0.00025→0.00058 | 0.00011／0.00045／-0.00034 |
| RKL／public_initial／0→160／residual_weak | 0.00557→0.00591 | 0.00002／0.00035／-0.00033 |
| RKL／public_initial／0→160／residual_medium | 0.01149→0.01218 | 0.00059／0.00127／-0.00069 |
| RKL／public_initial／0→160／residual_strong | 0.44959→0.29169 | 0.21975／0.06185／+0.15790 |
| RKL／public_initial／160→960／aligned | 0.00038→0.00220 | 0.00012／0.00194／-0.00182 |
| RKL／public_initial／160→960／residual_weak | 0.01477→0.01444 | 0.00034／0.00001／+0.00033 |
| RKL／public_initial／160→960／residual_medium | 0.00402→0.00521 | 0.00049／0.00169／-0.00119 |
| RKL／public_initial／160→960／residual_strong | 0.29119→0.26785 | 0.05473／0.03139／+0.02335 |
| RKL／public_teacher／0→160／aligned | 0.00041→0.00117 | 0.00029／0.00104／-0.00075 |
| RKL／public_teacher／0→160／residual_weak | 0.00012→0.00012 | 0.00000／0.00000／-0.00000 |
| RKL／public_teacher／0→160／residual_medium | 0.00717→0.00758 | 0.00093／0.00134／-0.00041 |
| RKL／public_teacher／0→160／residual_strong | 0.39611→0.26385 | 0.19508／0.06282／+0.13226 |
| RKL／public_teacher／160→960／aligned | 0.00041→0.00085 | 0.00015／0.00059／-0.00043 |
| RKL／public_teacher／160→960／residual_weak | 0.00030→0.00025 | 0.00005／0.00000／+0.00005 |
| RKL／public_teacher／160→960／residual_medium | 0.01409→0.01449 | 0.00109／0.00149／-0.00040 |
| RKL／public_teacher／160→960／residual_strong | 0.25792→0.21028 | 0.07810／0.03046／+0.04764 |
| FKL／public_initial／0→160／aligned | 0.00023→0.00364 | 0.00006／0.00347／-0.00341 |
| FKL／public_initial／0→160／residual_weak | 0.00011→0.00017 | 0.00006／0.00012／-0.00006 |
| FKL／public_initial／0→160／residual_medium | 0.00475→0.00923 | 0.00154／0.00602／-0.00448 |
| FKL／public_initial／0→160／residual_strong | 0.42093→0.25177 | 0.21161／0.04245／+0.16916 |
| FKL／public_initial／160→960／aligned | 0.00044→0.00051 | 0.00013／0.00020／-0.00007 |
| FKL／public_initial／160→960／residual_weak | 0.00000→0.00000 | 0.00000／0.00000／+0.00000 |
| FKL／public_initial／160→960／residual_medium | 0.00204→0.00228 | 0.00048／0.00072／-0.00024 |
| FKL／public_initial／160→960／residual_strong | 0.26232→0.20493 | 0.06590／0.00850／+0.05739 |
| FKL／public_teacher／0→160／aligned | 0.00046→0.00723 | 0.00004／0.00681／-0.00678 |
| FKL／public_teacher／0→160／residual_weak | 0.00003→0.00001 | 0.00002／0.00000／+0.00002 |
| FKL／public_teacher／0→160／residual_medium | 0.00231→0.00615 | 0.00086／0.00470／-0.00384 |
| FKL／public_teacher／0→160／residual_strong | 0.25790→0.17262 | 0.12197／0.03669／+0.08528 |
| FKL／public_teacher／160→960／aligned | 0.00053→0.00049 | 0.00021／0.00017／+0.00004 |
| FKL／public_teacher／160→960／residual_weak | 0.00000→0.00000 | 0.00000／0.00000／+0.00000 |
| FKL／public_teacher／160→960／residual_medium | 0.00159→0.00230 | 0.00052／0.00123／-0.00071 |
| FKL／public_teacher／160→960／residual_strong | 0.18389→0.16473 | 0.03587／0.01671／+0.01916 |

| 目标／bank／阶段 | 全位置gain／harm | 退步量占改善量 | 净降低／100updates |
| --- | --- | ---: | ---: |
| FKL／public_initial／0→160 | 0.21327／0.05205 | 24.41% | 0.10076 |
| FKL／public_initial／160→960 | 0.06651／0.00942 | 14.17% | 0.00714 |
| FKL／public_teacher／0→160 | 0.12289／0.04820 | 39.22% | 0.04668 |
| FKL／public_teacher／160→960 | 0.03660／0.01810 | 49.47% | 0.00231 |
| RKL／public_initial／0→160 | 0.22046／0.06392 | 28.99% | 0.09784 |
| RKL／public_initial／160→960 | 0.05568／0.03502 | 62.89% | 0.00258 |
| RKL／public_teacher／0→160 | 0.19630／0.06520 | 33.22% | 0.08194 |
| RKL／public_teacher／160→960 | 0.07939／0.03254 | 40.99% | 0.00586 |

| u160起点强梯度残差组／目标／bank | u960仍为强梯度残差的位置占原组比例 | loss退步的位置占原组比例 |
| --- | ---: | ---: |
| RKL／public_initial | 94.39% | 37.06% |
| RKL／public_teacher | 85.40% | 31.06% |
| FKL／public_initial | 88.77% | 27.05% |
| FKL／public_teacher | 87.25% | 32.85% |

本次每个 outer 更换 rollout 批次，再执行 16 次更新；固定 heldout 是泛化读数，并不是把这 320 条历史逐 token 反复拟合。训练使用 token-mean，正式 heldout 是 population 加权的question-mean，位置与长度的权重也不同。因此‘一直训练’不保证这个固定 panel 每个位置单调下降。

局部梯度强只表示允许独立修改该位置 logits 时有修复方向。模型实际执行的是共享参数上的训练 batch 更新：ΔLᵢ≈∇θLᵢ·Δθ，而非 −η‖∇zLᵢ‖²。heldout 历史没有被逐条直接训练，参数共享、训练分布覆盖和 Adam 状态都可能令上述内积接近零或为正。已有输出投影组间负 cosine 是其中一部分的直接证据；尚缺训练 batch 的全参数梯度与实际 Adam 步投影，不能把 weak 组等同于平台全部来源，也不能由 strong 组持久存在推出模型容量已到极限。

这次分类支持的定位是：大误差位置的数量减少，剩余 loss 仍集中于有明显局部信号的难位置，而非大量位置进入局部导数为零的区域。后期新改善变慢，同时部分位置回退；共享参数下的方向关系和实际训练覆盖比‘loss高所以一定没梯度’更值得继续测量。要区分覆盖不足、参数冲突和 Adam 状态，需要记录同一次真实训练步中各组全参数梯度及其与实际参数改变量的内积；当前输出投影和范数不足以给这三种原因分配因果比例。

复算：[分类代码](../../../../research/studies/rkl_optimizers/qwen_plateau_components.py)、[完整loss/梯度网格](data/prefix-alignment/longrun-plateau/component-grid.csv)、[固定组阶段归因](data/prefix-alignment/longrun-plateau/component-phases.csv)、[阈值敏感性](data/prefix-alignment/longrun-plateau/component-sensitivity.csv)。
