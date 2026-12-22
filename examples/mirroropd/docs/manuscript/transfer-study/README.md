# OPD 的准确率为什么进入平台

[论文目录](../README.md) · [三页中文导读](brief.pdf) · [ICML 英文稿](plateaus.pdf) · [LaTeX 源码](plateaus.tex) · [实验设计与投稿检查](experiments.md) · `复算与绘图` (`ff7b2ecd0:examples/mirroropd/research/studies/teacher_transfer/plateau/synthesis/transfer_revision/`)

同一个学生跟不同教师学，训练后期的准确率可以同时放缓，最后却相差近 10 个百分点。理解这个现象要分开看每题答对的概率、答对需要的时间，以及学生能否沿已有前缀把答案写完。论文最有力的证据是换训练轨迹来源后，增加推理时间对教师差距的作用会反向。只按最终成败给完整回答重加权，无法解释成功回答的用时分布也随教师改变。

## 论文结构与主张

正文 8 页。第 2 节定义什么叫准确率平台，第 3 节比较两位教师和六种训练来源，第 4 节检验纯成败重加权与交叉续写，第 5 节给出可复算的停笔上界，第 6 节把收益写成停止与继续两个动作的价值变化。附录 A 给完整配对与敏感性分析，B 给训练预算、投影和状态访问的证明，C 至 G 保留多教师、消融、负结果与 102 条 Qwen 数学评测明细。

[统一几何理论和审计](../../paper/theory/README.md)中最值得吸收的一点是，能表示教师、有限步内能拟合教师、拟合后能提高准确率，三者需要不同的证据。附录 B 证明带子空间外位移的单步风险界，限定其适用对象。正文第 5 节的上界直接以能否答对为目标。SFT 的单标签只在未经筛选、按教师分布采样且权重相同时，才与同前缀的全词表正向 KL 在条件均值上等价。当前数据没有证明三种训练方式的共同上限。

## 先看哪些结果

| 证据                                              | 结果                                                                                                                                                | 解释范围                                                                         |
| ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| R1-1.5B 学 JustRL 与 Polaris，u144–480 的八次读出 | AMC23 和 AIME24 任务等权，24K 平均分差 9.81，pass@16 差 0.05。8K 时两者差 16.28 和 12.60 点                                                         | 24K 允许多次尝试时，两个学生的实测覆盖接近。当前数据不能证明极限相同             |
| R1 同一初始学生，六种来源，u640                   | 当前学生来源的 pass@4 差从 8K 的 11.13 缩至 31K 的 5.12。换教师来源则从 17.93 增至 23.38                                                            | 两种来源的差距变化相差 11.47 点，按题配对的 95% 区间为 3.85 至 19.22             |
| MiMo-7B-SFT 学两个 7B 教师，u320                  | 24K 平均分差 9.41，pass@16 差 7.71。扣除两份初始评测差，覆盖增益差 5.21 点，区间为 −0.62 至 11.04                                                   | 同尺寸仍有分化。胜者主要保留原覆盖，另一支损失更多。教师强度也有差异             |
| Qwen3-1.7B 学 4B，u160，当前学生采样              | 训练上限 7K 相对 16K 的数学分差在评测 8K 时为 −1.79，24K 时为 +2.25。竞赛四项 pass@32 的差从 −7.29 变为 +0.21                                       | 训练短、测试长有时更好。短预算、覆盖和其他领域没有同时提高                       |
| Qwen 连续训练至 u960                              | u816–960 相对 u176–320，RKL 和 FKL 在 24K 的 Math3 均分分别变化 −0.48 和 +0.22 点。去除同编号乘积后估算的逐题成功率变化均方根分别为 6.90 和 5.14 点 | 题目间有净得失抵消。RKL 自然结束但答错少了 13.60 点，未正常完成反而多了 14.07 点 |

主分析按自然结束且原判正确计分。8K 等于 8192 个生成词元。短时限按原回答的实际终止位置回看，未提示模型主动缩短推理。平均分 avg@k 对随机 k 个样本取均值，期望等于 pass@1。pass@k 衡量至少一次成功的概率，预设能识别正确答案。各任务的实际前 k 个样本均分保留在 first 系列字段。缺少的采样次数留空。31K 为 31744，不能当成 32K。历史 32K 配置只有 JustRL 单教师的长程对照。

## 成功回答发生了什么变化

从同一道题的两位学生各抽一个答案，用不同采样编号配对。按最终是否答对，将 8K 分差拆为两部分。第一部分来自两答最终都正确，其中一方更早完成。第二部分来自最终只有一个答案正确。两部分相加严格等于 8K 准确率差。某道题即使两个模型都有能力做对，也可以在某次抽样中只有一个答对。

如果对同一道题只按最终成败给轨迹加权，成功回答内部的长度分布应保持不变。R1 的 u480 读出中，限定两答最终都成功，JustRL 学生在 8K 内完成的比例为 85.55%，Polaris 学生为 70.02%。两者相差 15.53 点，对四个时限同时校正后的区间为 9.47 至 21.59。乘回两答均成功的概率，时间差贡献总体 15.03 点中的 8.25 点。这个结果可以排除单纯按最终成败加权的解释。按词元调温、按长度偏好、按轨迹内容重分配概率都可能产生这个信号，是否学会新的算法需要独立验证。

u640 的证据进一步区分了两条路径。用当前学生生成训练轨迹时，前述两个部分分别为 5.34 和 5.70 点。换成教师轨迹后变为 0.58 和 15.14 点。当前学生来源相对教师来源，第一部分增加 4.75 点，第二部分减少 9.44 点。延长时间能追回一部分迟答，另一部分涉及给定尝试下能否答对。两者可以沿相反方向变化。

同前缀续写是另一组可独立检验的证据。C7 使用当前学生生成 7K 训练轨迹，S7 使用冻结的初始学生生成新回答。在三位模型都仍在生成的 124 题、402 个采样位置上，交换前缀来源和续写模型，每次另给 8K。C7 相对 S7 的前缀贡献为 −1.44 点，区间跨零，续写者贡献为 +6.43 点。自然结束多出 31.16 点，其中 24.73 点是错误结束。按原题目中符合条件的样本占比折回全体，续写者的贡献约为 0.90 点。这个实验使用 Qwen，R1 上的同一机制仍需直接检验。

## 只调停笔最多能补多少

固定 Qwen 的 8K 前缀，再给 8K。两模型都活到该位置的 163 道题中，每题取一个共同编号、两份前缀。固定冻结学生来源训练出的 S7 的非终止词分布，逐位置读取 S7、C7 的停笔概率。二值判分下，若此时停笔能答对，知道答案的最优控制器取允许的最高概率，否则取最低。即使看到未来也不能做得更好。未判位置给控制器满分，给 C7 零分。每题两位作者先等权，再按任务宏平均。

| 允许的停笔干预         | 成功率上界估计 | C7 的 25.39% 减去上界 | 15 个对比同时校正的区间 |
| ---------------------- | -------------: | --------------------: | ----------------------- |
| 每一步任意混合两个概率 |         16.23% |               9.16 点 | 3.94 至 14.38           |
| 两端赔率向外放宽十倍   |         17.06% |               8.32 点 | 3.07 至 13.58           |
| 两端赔率向外放宽百倍   |         19.94% |               5.44 点 | −0.47 至 11.36          |
| 下界放宽为零，上界不变 |         23.00% |               2.38 点 | −4.57 至 9.33           |

这批输入上的原 S7、借 C7 停笔和 C7 自身，积分后分别为 14.58%、16.23%、25.39%。另一方向把 C7 内容交给 S7 停笔，有 48.26% 走到了截断后没有非终止词支持的分支，不能直接做对称因果分摊。起始提示给足 24K 时，差值只有 2.23 点，区间跨零。证据最强的范围是已经写了很长的回答。它仍可能涉及格式、重复控制、搜索或求解过程。

[完整 18 组](data/joined.csv) · [选择规则](data/selection.csv) · [时限交互](data/interaction.csv) · [续写矩阵](data/matrix.csv) · [两组贡献](data/handoff.csv) · [停笔上界](data/oracle_grid.csv) · [前缀敏感性](data/oracle_sensitivity.csv)

## 哪些方案突破了什么

- **同起点分叉。** 先用教师轨迹做 80 步全词表 FKL，再改学生轨迹，u160 比继续教师轨迹高 6.58 点，但比从头用学生轨迹低 1.80 点。核对两个分支和后续运行的实际配置后，训练批量均为 64。分开处理此前资料中标成 256 的读出。
- **同预算换目标。** EOPD 在 u320 比同步 RKL 高 2.02 点，比自己 u80 低 0.23 点。TOP-D 从 u160 到 u320 增加 5.19 点，之后到 u480 增加 0.72 点。后段非数学均分仍提高 2.46 点。全 TV、TopQ、EMA、切换方向、动量和学习率在长稿附录逐项保留。
- **截断和复用。** R512 的 512 是累计异常成本预算，单位为 nat。相对等量固定截断与相对全量监督的结论会变。冻结初始学生、4K、B128、reuse 1 的 u60 严格数学分达到 52.61，但用了 7680 个新答，常规 B256、reuse 16、u160 用 2560 个新答。等更新数、等生成条数、等实际词元成本需要分开。
- **真正持续的改善。** 24 个 u160 备选与 RKL 基线的四类比较共 96 项。只有 C7 在 24K 平均分的同时区间下界为正，范围 0.08 至 4.42 点。这个集合是回顾筛选，仍缺独立训练种子。尚未找到在相同成本下同时提升短预算、长预算、覆盖和跨域表现的稳定配方。
- **机制证据。** 同尺寸五教师的 120 种配对中，真实对应关系按前三个新数字排第 1，按核验等式排第 3，按最终成败排第 81。几何比较中，早期与终点子空间重合和 KL 吸收的秩相关从 0.530 降至阶段内的 −0.073。BB D、CKA、谱和能量能描述更新能否传播，缺少更新对任务收益的方向。投影假说仍需在未见题、真实优化器位移上检验。

## 哪种限制会使平台持续

[两页中文推导](../../theory/outcome-response/budget-theory-cn.pdf)、[理论补充与完整证明](../../theory/outcome-response/budget-theory.pdf)和 [LaTeX 源码](../../theory/outcome-response/budget-theory.tex)给出两个可分开检验的命题。第一，在独立状态的反向 KL 模型里，状态出现的频率决定拟合时间尺度。固定生成条数和固定更新数时，改变复用次数的效果可以反向。第二，在自由轨迹分布的局部 KL 预算下，即使逐题长时限成功率固定，短时限的最优一阶提升也可以为正。两者分别刻画训练访问和结果分布，真实模型上的因果联系仍待干预。

[实际分差](../../theory/data/outcome-response/budget-theory/observed.csv)与[两状态构造](../../theory/data/outcome-response/budget-theory/construction.csv)分开记录。[有限样本估计](../../theory/data/outcome-response/budget-theory/bounds.csv)的 share_low 和 share_high 是固定长时限成功率时，短时限最优局部斜率平方所占比例的两个估计端点。它们不代表置信区间或实际可获得的涨分。[配对结果](../../theory/data/outcome-response/budget-theory/sources.csv)中的 S 减 T 表示当前学生来源减教师来源。独立复算材料保存在工作区 mirroropd_store/analyses/opd-plateau-theory-20261217 目录。

## 为什么不直接按早期 KL 选来源

第 80 步按固定教师库 KL 最低选择，JustRL、Polaris、Qwen 分别选中当前学生、逐词概率混合、教师。相对全用当前学生，第 640 步后两组低 5.83 和 8.87 点。用初始库则三组都选初始学生，与直接固定此策略没有区别。Polaris 组从当前来源改教师来源后，64 道同题有 53 道教师库更好而初始库变差。两个库的平均值也不能代替独立题上的任务验证。

## 原始证据入口

| 问题                     | 本地资料                                                                                                                                                                                                                                                                                                                                                                                                                | 复算包中的表                                                      |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| 旧 47 个条件与谱系       | [后期平台](../../experiments/learning-signal/loss-gradient/plateau-essence.md) · [固定库与跨批](../../experiments/teacher-transfer/cross-batch-transfer.md) · [MiMo 训练配置](../../experiments/teacher-transfer/cases/mimo-position-kl.md) · [阶段结果](../../experiments/teacher-transfer/post-training-stages.md)                                                                                                    | conditions50、repo_clean_47_conditions、fixed47、geometry         |
| R1、Qwen 六种训练来源    | [R1 对照](../../experiments/rollout-policy/r1-sources.md) · [Qwen 对照](../../experiments/rollout-policy/qwen-sources.md)                                                                                                                                                                                                                                                                                               | panels、contrasts、invariance、interactions                       |
| 训练预算与长程           | [训练预算](../../experiments/reuse-budget/budget.md) · [检查点评测](../../experiments/reuse-budget/checkpoint-accuracy/README.md) · [刷新实验](../../experiments/reuse-budget/inner-bank/rollout-refresh/README.md)                                                                                                                                                                                                     | allocation、clocks、windows、drift                                |
| R512 与权重              | [信号定义](../../experiments/reuse-budget/prefix-budget/signal-comparison.md) · [Qwen 硬截断](../../experiments/reuse-budget/prefix-budget/qwen-hard-budget.md) · [JustRL 硬截断](../../experiments/reuse-budget/prefix-budget/justrl-hard-budget.md) · [软权重](../../experiments/reuse-budget/prefix-budget/reweight-analysis.md)                                                                                     | heldout、tasks、screen                                            |
| TOP-D 及独立的大教师对照 | [目标、聚合和预算](../../experiments/learning-signal/weighted-targets.md) · [输入与解码](../../experiments/learning-signal/weighted-targets-controls.md) · [复用分叉](../../experiments/reuse-budget/inner-bank/interventions/README.md)                                                                                                                                                                                | local_tables、config_checks                                       |
| 优化器与平台             | [学习率](../../experiments/learning-signal/loss-gradient/lr-and-solutions.md) · [跨题迁移与反馈](../../experiments/teacher-transfer/mechanisms/2026-12-14-OPD平台的跨题迁移与自回归反馈.md)                                                                                                                                                                                                                             | lr、wide-activation、momentum_train、simultaneous                 |
| 已完成的干预             | `交叉续写` (`ff7b2ecd0:examples/mirroropd/research/studies/coherence_plateau/prefix_handoff.py`) · `终止探针` (`ff7b2ecd0:examples/mirroropd/research/studies/coherence_plateau/terminal_crossover.py`) · `词元替换` (`ff7b2ecd0:examples/mirroropd/research/studies/coherence_plateau/decision_forks.py`) · `前缀重判` (`ff7b2ecd0:examples/mirroropd/research/studies/coherence_plateau/prefix_regrading/regrade.py`) | handoff_effects、survivors、readers、decisions、accounting        |
| 机制和论文               | [理论与行为证据](../../theory/outcome-response/README.md) · [OPD 学习内容文献](../../literature/opd/2026-12-16-OPD学习内容与迁移证据.md) · [先例核查](../../literature/opd/2026-12-12-平台与迁移先例核查.md)                                                                                                                                                                                                            | assignment、calibration、coherence、spectrum-versus-frames、works |

本文写作 TOP-D 的本地长程实验实际使用全词表 MDPO 近端目标。Qwen3-1.7B-Base 学 30B-A3B 的独立长程对照里，改变目标形状使触顶率降低 30.83 点，五项平均分提高 2.56 点。在相同新答数量下，B256 比 B64 低 3.44 点。在相同更新数下，B256 多用四倍新答，高 1.27 点。批量的方向依赖所固定的预算。

另见[早期双库同题检验](../kl-diagnostics/README.md)、[采样词元对照](../../experiments/learning-signal/sampled-controls.md)、[跨批分量干扰](../../experiments/teacher-transfer/absorption/机制分析.md)、`停笔互换` (`ff7b2ecd0:examples/mirroropd/research/studies/coherence_plateau/stop_exchange.py`) 和`非终止词生成` (`ff7b2ecd0:examples/mirroropd/research/studies/coherence_plateau/conditional_content.py`)。

## 复算与追加证据

内部研究包归档在工作区的 mirroropd_store/analyses/opd-icml-2027-20261217。解压后在包根目录运行 bash reproduce.sh 重算新统计，历史表另由 historical 目录下的脚本重算。工作簿前部给出新增结果，后部保留原表。输入为匿名题号、分数、长度、逐位置停止概率和数学判分等数值，复算统计无需权重。原始回答重判需本地验证器、分词器、题目和生成流。内部包包含研究路径，不能直接对外提交。

主快照 12 个面板、669 条评测记录、2543639 个回答。另有 u320 开发集 4608 答、动量对照 10283 答、反向 KL 与正向 KL 交叉续写各 6432 和 6672 条。停笔干预含 1648 个输入、3296 条流、21383576 个位置，补判 14836 个位置。不同深度、时限和重复使用的末点不计为新增训练。新主文采用单独重抽的配对区间，历史包的重抽随机种子与主稿不同，点估计相同。各区间均未包含训练种子方差。

## 下一步检验

先在同一批 R1 权重上做来源交互、交叉续写与停笔干预，随后主动改变哪些状态进入训练。六组 B256、复用 16、u160 与 32K 八项评测单列为跨学生扩展。[逐项设置、预算、反证与投稿检查](experiments.md)均为方案，没有提交 GPU。
