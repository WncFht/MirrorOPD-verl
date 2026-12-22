### 本次 checkpoint 的 token 与梯度审计

本次独立 CPU 读数使用同一模型对、当前 batch256 的 u0／u160／u960 checkpoint 和原始固定历史。每库按 ID 选前 4 条长度至少 100 的历史，共 8 条：一组读完整 first100；另一组在每条完整回答的十个 decile 内，各无放回抽 10 个位置，随机种子由历史 ID 固定。两组各 800 个位置，所有模型比较完全相同的位置。全跨度样本按 bin长度／样本数／回答长度加权，再对四题等权，不能外推为完整 initial256／teacher64 的 token 类型比例。

模型为 CPU FP32；first100 用 eager attention，全跨度用 CPU SDPA，logits 在 FP64 重新归一化后计算双 KL 与解析梯度。完整词表保留，未训练、未生成、未新增 inner 评分。短前缀复用先前 CPU teacher 缓存前核对了模型路径、原始 prompt 与 response IDs；全跨度重新读 teacher。CPU 读数各自与同执行的 CPU initial 配对，不将其数值拼入 BF16 正式 heldout 曲线。

初始固定分组沿用本页定义：优先 highR_weakR（R>1 且 reverse L1<.01），再分 aligned（R<.01）、confident_disagreement（top1 不同且 student max≥.99）、same_top1、ordinary_disagreement。这些组以 RKL 定义，即使统计 FKL 自身 loss 时也不改变成员；机械词类按保存历史的 action token 分类，它描述发生 loss 的上下文，不等同于只有该词表候选贡献了 loss。

![当前长跑终态的局部梯度与 loss 分组](../../../figures/prefix-alignment/qwen-b256-token-gradients.png)

| 范围／目标／bank | 自身 KL：初始→u160→u960 | 自身 logit L1：初始→u160→u960 | u960 当前高R弱R的 RKL 份额 |
| --- | --- | --- | ---: |
| first100／RKL／public_initial | 0.3970→0.2586→0.2320 | 0.3703→0.2144→0.2067 | 1.37% |
| first100／RKL／public_teacher | 0.4567→0.2914→0.2263 | 0.5234→0.2701→0.1932 | 0.00% |
| first100／FKL／public_initial | 0.4221→0.2207→0.1823 | 0.2682→0.2817→0.2565 | 0.00% |
| first100／FKL／public_teacher | 0.2540→0.2092→0.1758 | 0.2488→0.2778→0.2412 | 0.00% |
| span／RKL／public_initial | 0.4669→0.3104→0.2897 | 0.4019→0.2623→0.2274 | 0.00% |
| span／RKL／public_teacher | 0.4038→0.2727→0.2259 | 0.4043→0.2514→0.1984 | 0.00% |
| span／FKL／public_initial | 0.4260→0.2648→0.2077 | 0.3226→0.3158→0.2760 | 0.00% |
| span／FKL／public_teacher | 0.2607→0.1860→0.1675 | 0.2282→0.2398→0.2148 | 0.00% |

这直接检查了当前状态仍有多少局部修复信号；不是只用高 loss 猜测弱梯度。highR_weakR 是一个描述阈值区域，不是所有优化困难的定义；小样本中未检出也不证明总体不存在。

| 全跨度终态／目标／bank | 初始位置组 | 位置权重 | 自身 loss份额 | 自身 logit L1份额 |
| --- | --- | ---: | ---: | ---: |
| RKL／public_initial | aligned | 48.00% | 0.23% | 1.01% |
| RKL／public_initial | same_top1 | 36.51% | 37.69% | 45.72% |
| RKL／public_initial | ordinary_disagreement | 14.74% | 55.92% | 51.09% |
| RKL／public_initial | confident_disagreement | 0.50% | 4.54% | 2.17% |
| RKL／public_initial | highR_weakR | 0.25% | 1.62% | 0.02% |
| RKL／public_teacher | aligned | 58.22% | 0.31% | 0.74% |
| RKL／public_teacher | same_top1 | 30.29% | 30.17% | 45.17% |
| RKL／public_teacher | ordinary_disagreement | 11.24% | 68.43% | 53.66% |
| RKL／public_teacher | confident_disagreement | 0.25% | 1.09% | 0.43% |
| RKL／public_teacher | highR_weakR | 0.00% | 0.00% | 0.00% |
| FKL／public_initial | aligned | 48.00% | 1.58% | 2.75% |
| FKL／public_initial | same_top1 | 36.51% | 36.07% | 45.80% |
| FKL／public_initial | ordinary_disagreement | 14.74% | 56.43% | 47.49% |
| FKL／public_initial | confident_disagreement | 0.50% | 3.69% | 2.64% |
| FKL／public_initial | highR_weakR | 0.25% | 2.24% | 1.31% |
| FKL／public_teacher | aligned | 58.22% | 1.95% | 3.27% |
| FKL／public_teacher | same_top1 | 30.29% | 38.96% | 49.36% |
| FKL／public_teacher | ordinary_disagreement | 11.24% | 57.82% | 46.05% |
| FKL／public_teacher | confident_disagreement | 0.25% | 1.27% | 1.32% |
| FKL／public_teacher | highR_weakR | 0.00% | 0.00% | 0.00% |

| 全跨度终态／目标／bank | 历史 action 机械词类 | 位置权重 | 自身 loss份额 | 自身 logit L1份额 |
| --- | --- | ---: | ---: | ---: |
| RKL／public_initial | math_or_structure | 19.50% | 10.04% | 11.31% |
| RKL／public_initial | number | 17.50% | 30.27% | 12.45% |
| RKL／public_initial | punctuation | 7.75% | 2.78% | 5.46% |
| RKL／public_initial | space | 8.01% | 1.92% | 3.81% |
| RKL／public_initial | text | 47.24% | 54.99% | 66.97% |
| RKL／public_teacher | math_or_structure | 17.26% | 12.61% | 14.77% |
| RKL／public_teacher | number | 22.72% | 1.60% | 2.97% |
| RKL／public_teacher | punctuation | 16.29% | 10.53% | 15.70% |
| RKL／public_teacher | space | 7.24% | 0.52% | 1.37% |
| RKL／public_teacher | text | 36.50% | 74.74% | 65.18% |
| FKL／public_initial | math_or_structure | 19.50% | 11.64% | 12.82% |
| FKL／public_initial | number | 17.50% | 15.75% | 14.39% |
| FKL／public_initial | punctuation | 7.75% | 4.28% | 6.05% |
| FKL／public_initial | space | 8.01% | 2.43% | 3.81% |
| FKL／public_initial | text | 47.24% | 65.90% | 62.93% |
| FKL／public_teacher | math_or_structure | 17.26% | 10.49% | 11.18% |
| FKL／public_teacher | number | 22.72% | 6.90% | 8.00% |
| FKL／public_teacher | punctuation | 16.29% | 10.31% | 15.08% |
| FKL／public_teacher | space | 7.24% | 1.54% | 2.52% |
| FKL／public_teacher | text | 36.50% | 70.76% | 63.21% |

| 全跨度／目标／bank／历史 action 类别 | 自身 loss份额：初始→u160→u960 |
| --- | --- |
| RKL／public_initial／text | 57.97%→57.25%→54.99% |
| RKL／public_initial／number | 16.16%→24.51%→30.27% |
| RKL／public_initial／math_or_structure | 15.38%→10.54%→10.04% |
| RKL／public_teacher／text | 60.24%→71.39%→74.74% |
| RKL／public_teacher／number | 10.47%→3.39%→1.60% |
| RKL／public_teacher／math_or_structure | 11.67%→14.73%→12.61% |
| FKL／public_initial／text | 59.45%→66.52%→65.90% |
| FKL／public_initial／number | 17.83%→13.87%→15.75% |
| FKL／public_initial／math_or_structure | 15.09%→11.47%→11.64% |
| FKL／public_teacher／text | 70.28%→69.73%→70.76% |
| FKL／public_teacher／number | 6.86%→5.67%→6.90% |
| FKL／public_teacher／math_or_structure | 9.55%→12.69%→10.49% |

上述是残差组成的变化，不是同类别绝对 loss 的变化：份额上升也可能只是其他类别下降更快。text 是宽泛字符串分类，不能据此把推理能力下降归因于自然语言 token。

### 词表尾部与候选词：区分净 loss 和梯度预算

| 全跨度终态／目标／bank | teacher 概率桶 | 自身 signed loss | 自身 logit L1份额 |
| --- | --- | ---: | ---: |
| RKL／public_initial | [0.1, 1.01) | 0.03922 | 54.07% |
| RKL／public_initial | [0.01, 0.1) | 0.10908 | 22.42% |
| RKL／public_initial | [0.0001, 0.01) | 0.09244 | 20.64% |
| RKL／public_initial | [0, 0.0001) | 0.04895 | 2.87% |
| RKL／public_teacher | [0.1, 1.01) | 0.01556 | 50.07% |
| RKL／public_teacher | [0.01, 0.1) | 0.06338 | 18.42% |
| RKL／public_teacher | [0.0001, 0.01) | 0.09106 | 21.80% |
| RKL／public_teacher | [0, 0.0001) | 0.05587 | 9.72% |
| FKL／public_initial | [0.1, 1.01) | 0.20061 | 54.13% |
| FKL／public_initial | [0.01, 0.1) | 0.00985 | 23.18% |
| FKL／public_initial | [0.0001, 0.01) | -0.00220 | 16.28% |
| FKL／public_initial | [0, 0.0001) | -0.00054 | 6.41% |
| FKL／public_teacher | [0.1, 1.01) | 0.17064 | 56.01% |
| FKL／public_teacher | [0.01, 0.1) | -0.00037 | 16.70% |
| FKL／public_teacher | [0.0001, 0.01) | -0.00245 | 16.79% |
| FKL／public_teacher | [0, 0.0001) | -0.00029 | 10.50% |

单候选的 p log(p/q) 或 q log(q/p) 可以为负，上表按 signed 项精确求和；绝对梯度份额为另一个量，不能将候选绝对 loss 当成净 KL。每位置候选通过 softmax 耦合，完整词表的 logit 梯度和为零也不代表梯度向量为零。

在此全跨度小样本中，RKL 终态 teacher 概率低于 1e-4 的候选贡献约 17%／25% 的净 loss，却只占约 3%／10% 的 logit L1（initial／teacher 库）。这支持部分尾部残差的 loss 与梯度不成比例，但不足以解释全部平台。FKL 的主要正项则来自 teacher 概率至少 0.1 的候选，约为净 loss 的 97%／102%；超过 100% 是其他桶有负项。FKL 的残差主要体现为学生未跟上教师高概率候选，而非词表尾部主导。

下面展示每库终态自身 KL 最大的两个已抽样位置，属于事后案例，不是随机样本比例。“候选”是该位置 signed KL 正项最大的词表 token；它可以不同于历史实际 action。完整 ID、初始 loss 与梯度见 CSV。

| 目标／bank／绝对位置 | 历史 action | 初始→终态自身 KL | 初始→终态 logit L1 | 主要候选／student p／teacher q／候选梯度 |
| --- | --- | ---: | ---: | --- |
| RKL／public_initial／451 | "1" | 4.117→16.645 | 6.26→0.758 | "7"／0.979／3.93e-08／+0.379 |
| RKL／public_initial／1388 | "8" | 8.457→6.813 | 3.07→0.62 | "8"／0.945／0.000799／+0.248 |
| RKL／public_teacher／239 | "And" | 13.659→12.089 | 0.664→1.56 | "Now"／0.594／1.05e-06／+0.685 |
| RKL／public_teacher／6925 | " above" | 4.040→4.967 | 2.79→0.817 | " cyclic"／0.297／0.00105／+0.201 |
| FKL／public_initial／392 | "only" | 6.923→4.336 | 1.91→1.83 | "can"／0.00181／0.455／-0.453 |
| FKL／public_initial／1259 | " MM" | 0.827→4.061 | 1.04→1.74 | " MM"／0.00104／0.358／-0.357 |
| FKL／public_teacher／6925 | " above" | 1.958→5.801 | 1.6→1.94 | " example"／0.000639／0.462／-0.462 |
| FKL／public_teacher／5604 | " can" | 2.758→2.965 | 1.49→1.3 | " saw"／0.00185／0.412／-0.41 |

### 共享输出投影后，位置梯度是否抵消？

这次额外测了真实 checkpoint 输出投影的直接梯度分量，而不是只停在 logits：固定隐藏向量 hᵢ，Gᵢ=gᵢhᵢᵀ；其 Gram 元素精确为 ⟨gᵢ,gⱼ⟩⟨hᵢ,hⱼ⟩。定义 C=‖ΣᵢwᵢGᵢ‖F／Σᵢwᵢ‖Gᵢ‖F，0≤C≤1；较小表示这些不同位置的直接输出梯度在向量求和时保留较少范数。它不是 Adam 更新比例，不包含 decoder 回传或共享 embedding 的输入路径，也不是全模型 Jacobian。

| 全跨度／目标／bank | C：初始→u160→u960 |
| --- | --- |
| RKL／public_initial | 0.1186→0.1255→0.1029 |
| RKL／public_teacher | 0.1239→0.1631→0.1418 |
| FKL／public_initial | 0.1068→0.0877→0.0870 |
| FKL／public_teacher | 0.1182→0.0976→0.1059 |

C 小可以来自不同上下文梯度近乎正交，也可以来自负向冲突，不能一律称为有害抵消。[固定组的直接输出梯度 cosine](data/prefix-alignment/longrun-plateau/head-group-cosines.csv)另保存组间方向，但它们都来自 heldout CPU 小样本，未参与正式更新。因此本次能排查局部信号不足和直接输出分量的方向关系，尚不能证明全模型平台由参数冲突主导。

| 全跨度／目标／bank | same_top1 与 ordinary_disagreement 直接输出梯度 cosine：初始→u160→u960 |
| --- | --- |
| RKL／public_initial | +0.0641→-0.0965→-0.1672 |
| RKL／public_teacher | -0.1316→-0.0166→-0.0784 |
| FKL／public_initial | +0.1265→-0.1005→-0.0992 |
| FKL／public_teacher | -0.0195→-0.0662→-0.0444 |

终态这两个主要残差组在两库、两个目标下的直接输出分量均呈负 cosine；因此这里确实测到了组间方向冲突，不能只用正交解释。不过 C 没有跨所有条件持续下降，组间负角也不能量化全网络或 Adam 的有效下降量。

本次平台更应按三层理解：完整固定 panel 上仍有缓慢净改善；部分逐题位置段退步抵消改善；局部可修复信号经过共享参数与当前训练历史后，未必转化为相同 heldout 位置的改善。具体是覆盖不足、全网络干扰还是优化器状态主导，仍需要真实训练 batch 的逐组完整参数梯度与更新投影，现有范数和输出分量测量不能唯一识别。

复算：[CPU 读数代码](../../../../research/studies/rkl_optimizers/qwen_plateau_tokens.py)、[配对归因与梯度报告](../../../../research/studies/rkl_optimizers/qwen_plateau_token_report.py)；[token 状态](data/prefix-alignment/longrun-plateau/token-states.csv)、[固定组归因](data/prefix-alignment/longrun-plateau/token-groups.csv)、[候选案例](data/prefix-alignment/longrun-plateau/token-examples.csv)。
