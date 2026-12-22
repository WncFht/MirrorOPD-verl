# 外部研究与来源

本目录整理论文、公开实现与模型卡，记录版本、设置、原文位置和适用范围。项目自己的结果见[实验研究](../experiments/README.md)，数学推导见[理论](../theory/README.md)，当前接口见[工程](../infra/README.md)。

[OPD 学习内容的证据与研究边界](opd/2026-12-16-OPD学习内容与迁移证据.md)比较组合技能、知识获取、教师辨认、独立续写与外推，列出各自的证据和适用条件。

[OPD 平台、特征学习与重加权](opd/2026-12-14-OPD平台、特征学习与重加权.md)区分已有特征的使用变化、训练权重和跨题迁移，核对教师预热与初始学生回放的可比条件。

[初始学生回放与教师可达性](opd/rollout-feedback.md)比较 Semi-OPD、FastOPD、Flash-OPD、Relay-OPD、学习动力学与统计流形研究。

按信号停止和 chunk rollout 的请求、KV、版本与 GPU 所有权实现比较，见 [vLLM / SGLang / verl / AReaL / slime / KAT 调研](infra/signal-stopping.md)。

## 统一论文清单

[分类论文清单](paper-list.md)汇总 TIM、SC、IS、低精度、OPD，以及以往会话讨论的回放、泛化和技术报告。每篇保留标题、链接与简短摘要，类别内优先读的放在前面；深入比较见[阅读路线](learning-signal/2026-11-22-重要论文精读路线.md)。

[TIM 与离策略校正算法参考](learning-signal/TIM与离策略校正算法参考.md)提取各方法的核心 loss 与更新规则，统一 behavior、proximal reference、token/prefix/sequence ratio 的符号，并注明 stop-gradient、clipping 和 KL 的实际作用。

## 按问题阅读

| 读者问题                                | 资料与覆盖范围                                                                                                                                                                                                         |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| OPD、KD 与跨领域有哪些 token 级 loss    | [OPD 与跨领域 Token 级损失函数综述](learning-signal/2026-12-06-OPD与跨领域Token级损失函数综述.md)：OPD 六大谱系、通用 KD 散度演进、7 维 token 分类加权体系，以及 Rerank/LTR、偏好优化、多目标冲突与变分方向迁移        |
| RProx-Rényi 文献对比、基线与论文定位    | [RProx-Rényi 文献对比与论文定位分析](learning-signal/2026-12-06-RProx-Renyi文献对比与论文定位分析.md)：五大谱系 25+ 方法逐项对比、真实 8×H800 速度与平台期事实核查、5-outer/20-outer 强制基线套件                      |
| Full-RKL 怎样归一化                     | [OPD 消融与 verl 平均方式对照](learning-signal/2026-10-31-Full-RKL的平均方式与MOPD及verl实现对照.md)：词表求和、token/回答平均、多卡分母，以及 DAPO、Dr. GRPO 的相关证据                                               |
| 蒸馏边界如何设计配对与预算              | [论文对照与预算依据](teacher-transfer/2026-10-28-蒸馏边界实验的论文对照与预算依据.md)：配对实验、早期分化、step 含义和原始检索                                                                                         |
| 选择哪些评测领域与 benchmark            | [评测领域与泛化基准](teacher-transfer/2026-10-30-OPD评测领域与泛化迁移基准调研.md)：14 篇核验样本的编码、领域覆盖与候选任务                                                                                            |
| 如何设置采样次数、长度和 RKL 银行       | [四域正确率与银行生成](teacher-transfer/2026-10-31-四域正确率评测与RKL银行生成协议调研.md)：逐 bench 的 n、accuracy 全量产物、固定 RKL 子集，以及公共 32K 的依据与成本                                                 |
| RL/SFT 可吸收性和 filter 是否已被 claim | [教师可吸收性与过滤机制核查](teacher-transfer/2026-11-07-OPD教师可吸收性与过滤机制的先行工作核查.md)：直接重叠、反例、局部机制与受控研究空间                                                                           |
| SFT/RL 的迁移和吸收有哪些解释           | [泛化迁移问题综述](transfer-generalization/2026-10-31-泛化迁移研究问题与证据综述.md)：围绕 9 个问题比较新能力、知识使用、跨域、可学习性、状态来源、初始化、多教师和证据判别                                            |
| 相对策略变化有哪些方法                  | [Delta OPD 分类与证据](teacher-transfer/2026-10-31-Delta-OPD论文分类与研究问题综述.md)：15 篇主线，涵盖不同师生关系、输出/表示/梯度方法与解码前驱                                                                      |
| 训练和评估采用谁的 rollout              | [Rollout 来源与分布指标](teacher-transfer/2026-10-31-OPD的Rollout来源与分布评估指标调研.md)：12 篇论文与 1 篇技术文章，区分固定前缀拟合、当前行为、教师覆盖和任务能力                                                  |
| 长序列旧策略数据怎样做 IS               | [Prefix 与 sequence IS 调研](learning-signal/2026-11-16-prefix与sequence-IS调研.md)：经典 RL 的 per-decision、Retrace/V-trace 与 LLM 的 GSPO、VESPO、CTPO、prefix/segment 方法；映射到 MirrorOPD full-vocab state 目标 |
| 最近重要论文怎样按优先级精读            | [重要论文精读路线](learning-signal/2026-11-22-重要论文精读路线.md)：按执行一致性、SC、估计目标与 OPD 安排阅读顺序，论文条目统一回到分类清单                                                                            |
| 同家族尺寸如何影响蒸馏                  | [2609.32722 图解笔记](teacher-transfer/2026-10-31-同家族OPD缩放规律精读与实验启发.md)：七张原图、三个 RQ、策略位移与拟合残差                                                                                           |
| 后期拟合与任务成绩是否同步              | [Vanilla OPD 曲线核查](teacher-transfer/2026-10-31-VanillaOPD后期拟合与任务成绩核查.md)：2609.32722 的 25 组峰值/末值、对 S0 的 KL、训练 proxy 与 teacher-validation KL                                                |
| Gold score 指什么                       | [Gold/proxy 与奖励过优化](teacher-transfer/2026-10-31-Gold-score的来源与奖励过优化研究脉络.md)：术语和研究沿革；平方根 KL 命题与反例见[数学推导](../theory/accuracy-and-kl.md)                                         |
| 怎样区分拟合、留出验证与外推            | [缩放律历史与方法](teacher-transfer/2026-10-31-缩放律拟合的历史方法与蒸馏应用.md)：13 篇主线工作与蒸馏应用                                                                                                             |
| 公开模型如何构成阶段对照                | [模型来源与训练链](../settings/模型与师生配对.md)；[论文配对证据](teacher-transfer/model-pairing-reference.md)保存 Semi-OPD 配对数据及历史候选设计                                                                     |

## 资料归属与维护

[学习信号资料](learning-signal/README.md)汇集估计器、支持集与陈旧数据研究；[泛化迁移资料](transfer-generalization/README.md)提供逐篇证据和 SFT/RL 阅读路线。数值主题见[预训练后期的精度证据](optimization/2026-10-25-大规模预训练后期的数值精度证据.md)，生成后端见[vLLM 双模型融合调研](infra/2026-10-28-vLLM逐Token双模型融合实现调研.md)。`teacher-transfer/` 保存谱系与能力获取研究，`rollout-policy/` 保存生成分布研究。

问题综述解释外部证据的关系与分歧，逐篇证据保存完整设置及原文位置，`sources/`、`data/` 保存冻结来源和检索输出。相同论文可以支持多个主题，完整事实表优先引用既有证据，按内容需要决定是否单独成篇。项目当前预算和执行选择由研究协议维护，文献中的早期建议保留当时范围。

按 token 梯度效用选择非连续监督位置，见[跨领域文献调研](learning-signal/token-gradient-selection.md)：19 篇一手论文，区分已有思想、参考目标、近似空间和计算成本。
