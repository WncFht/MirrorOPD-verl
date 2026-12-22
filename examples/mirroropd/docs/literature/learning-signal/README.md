# OPD 目标与梯度估计

当前实现接口统一见[Sampled OPD](../../infra/architecture/sampled-opd.md)和[进度与 checkpoint](../../infra/architecture/progress-checkpoint.md)；本目录保留理论审计和实施记录。

统一记号见[符号约定](../../theory/符号约定.md)，与 `MirrorOPD/theory/core` 对齐。异步与陈旧数据的经验依据见[指标与实验对照](2026-10-21-陈旧数据训练的指标与实验对照.md)。

固定前缀的数学定义和证明集中在[理论目录](../../theory/README.md)。本目录维护论文实测、源码审计、实验开关和历史验算；已迁出的数学章节集中到各旧文末尾的跳转索引，原锚点继续可用。

TIM、SC、低精度、IS 与 OPD 见[分类论文清单](../paper-list.md)，按问题阅读见[精读路线](2026-11-22-重要论文精读路线.md)。本目录保留逐篇设置、分析和实现核对。

需要直接查 loss、权重和反向传播方式时，读 [TIM 与离策略校正算法参考](TIM与离策略校正算法参考.md)：统一符号提取 TIS、IcePop、KPop、CIS、SC/RSC、prefix 与 sequence 方法的核心公式，并区分 KL 正则、KL gate 和变分权重。

长序列 IS 与经典 RL 校正方法见 [Prefix 与 sequence IS 调研](2026-11-16-prefix与sequence-IS调研.md)。GSPO、VESPO、MinPRO、CTPO 的逐篇实测细节继续由[陈旧数据训练指标综述](2026-10-21-陈旧数据训练的指标与实验对照.md)维护；MirrorOPD 自身的固定前缀梯度定义见 theory。

| 内容                                                        | 入口                                                                                                        |
| ----------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| OPD 四种目标、full-vocab、镜像下降与控制变量                | [理论阅读入口](../../theory/README.md)                                                                      |
| 论文证据、实现刷新时机、实验建议                            | [固定前缀原审计](2026-10-21-固定前缀下的优势估计与重要性采样.md)                                            |
| 模式合同、更新计数、checkpoint 与历史验证                   | [优势与 IS 消融及更新计数实现方案](../../archive/engineering/2026-10-21-优势与更新计数原方案.md)            |
| Sampled-token、KL baseline、TA-OPD、ResOPD 的源码与实验比较 | [学习信号与梯度估计器审计](2026-10-21-OPD学习信号与梯度估计器对照.md)                                       |
| E1–E15 编号与学习/评测预算                                  | [训练配方](../../experiments/learning-signal/sampled-controls.md)                                           |
| Full-vocab 算子性能、payload 与工作区容量                   | [算子性能与容量](../../infra/performance/full-vocab/operators.md#容量预算)                                  |
| Reverse-KL 实验排序、top-k 支持集与 One-Shot 代码审计       | [实验排序与支持集](2026-10-21-Reverse-KL实验排序与Top-k支持集.md)                                           |
| Full-vocab 工程、参考资料与实现计划                         | [Full-vocab 目录](../../infra/numerics/full-vocab/README.md)                                                |
| CPU 梯度验算                                                | `verify_fixed_prefix.py` (`ff7b2ecd0:examples/mirroropd/research/checks/objectives/verify_fixed_prefix.py`) |
| 固定版本上的验算结果                                        | [gradient-audit.json](data/gradient-audit.json)                                                             |

系统工程分别由 [指标与验收](../../settings/指标口径.md)和[同步共享八卡方案](../../infra/training/runtime.md)负责。改变 GPU 调度、改变 advantage、取消 PPO clipping、切换 IS 分母是不同实验因素。

[生成与监督长度控制](rollout-horizons.md)比较 ESR、ADWIN、Prune-OPD、Flash-OPD、Adaptive FastOPD、STOPD 与 SH-OPD 的实际控制信号、理论和计时边界。

[Token 梯度选择调研](token-gradient-selection.md)先核对 ADWIN，再比较预训练 Rho-1/DoGE、梯度匹配、LESS 和选择性蒸馏；任意 token mask 的推导见[理论](../../theory/token-gradient-mask.md)。

[MaxRL 的目标与归一化](maxrl.md)核对同题成功轨迹估计器、有限采样对应的目标及其与 R token 权重的差别；不把 teacher 异常代理当作正确性概率。

[EOPD 后续竞争工作与改进机制综述](2026-12-08-EOPD后续竞争工作与改进机制综述.md)梳理 2026 年直接挑战 EOPD 的四条实质路线（师生分歧路由、信任域与访问状态分布、熵调控、轨迹过滤与高复用校正），剥离 top-k 截断修复与不同算力混杂因素，评估真实提升幅度与对 MirrorOPD 理论的启示。
