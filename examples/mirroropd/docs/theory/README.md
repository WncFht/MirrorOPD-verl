# 理论定义、推导与验算

[OPD 与 SFT 的正确率平台](outcome-response/README.md)整理教师配对、前缀来源、正确率变化与可补测的检查点。配对比较以任务结果为主，附有限更新路径推导和复算表。

[采样反馈与平台](rollout-feedback.md)推导更新如何改变下一批监督，给出教师可达性和静态采样与前缀降权近似等效的条件。

本目录维护数学对象及其适用条件，工程接口和实验状态分别由 infra 与研究正文维护。固定前缀理论把采样得到的状态及其权重视为常量；完整词表积分消除条件动作抽样误差，不自动给出完整序列分布的梯度。

[蒸馏 loss 的统一动力学](distillation-geometry.md)将目标构造、KL／MSE 几何、局部与共享参数梯度、访问状态分开，并给出平台诊断条件。

| 阅读顺序与问题                                     | 正文                                                                                                                     |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| 教师、anchor、当前学生与行为策略                   | [统一符号](符号约定.md)                                                                                                  |
| Current/frozen × IS/NoIS究竟优化什么，怎样backward | [固定前缀目标与计算图](fixed-prefix.md)，包含标量目标、detach、支持集和有限缓存                                          |
| KL 正则、MD 与 proximal 的关系，κ/η怎样构造目标    | [镜像下降与 weighted teacher](mirror-descent/objectives.md)，保留普通对数与一般形状的完整推导                            |
| 同批 reuse 是否是 MD，训练侧残差能否决定停止       | [Reuse 与镜像残差](mirror-descent/reuse-residuals.md)，区分 gap、KKT 残差、optimizer 下降效率与访问漂移                  |
| Baseline、top-k 和头尾估计怎样改变梯度估计         | [估计器与控制变量](estimators.md)                                                                                        |
| Rollout 混合分布怎样定义及求解                     | [分布中心](rollout-policy/objectives.md)；[验算与来源](rollout-policy/README.md)                                         |
| 正确率、序列 KL 与 token KL 怎样连接               | [任务概率与 KL](accuracy-and-kl.md)，区分固定银行和真实访问分布                                                          |
| 中心化与教师可学习性的解释需要什么条件             | [可学习性](teacher-learnability.md)，数学身份、局部模型与待验证假说分别说明                                              |
| PAC 能否区分梯度噪声、参数响应与跨 batch 传播缺口  | [PAC 与跨 batch 传播](2026-11-09-PAC与跨batch传播诊断.md)，区分 prefix/trajectory、Fisher/kernel/Gram 及有限 source span |
| SFT 后追加 RL 能否消除蒸馏残差                     | [组合教师的可蒸馏性](2026-11-01-SFT与RL组合教师的可蒸馏性.md)，奖励类内保留、有限预算界与 LLM 验证                       |
| 数值误差怎样影响 KL 观测                           | [误差模型](numerical-effects/error-model.md)，推导与原验算范围明确                                                       |

各正文保留所用论文版本、验算脚本及输入。CPU 小词表恒等式不是 GPU 或长程任务验收；当前代码映射从[架构](../infra/architecture/README.md)进入，研究结论从[五个 RQ](../experiments/README.md)进入。

[Prefix IS 与状态分布](prefix-is.md)区分条件 KL 梯度、访问分布校正及长前缀重要性权重的方差界。

[同批 reuse 中逐步缩短前缀](mirror-descent/reuse-horizon.md)推导累计行为漂移、截断遗漏与下降方向的关系，并区分数学依据、成本条件和待验证假设。

[任意 token mask 的梯度效用](token-gradient-mask.md)从参考目标下降推导 dot/cosine、子集冗余和 Adam 近似，给出 JVP 与输出头 sketch 两类计算方法及 detached 训练目标；文献先见[调研](../literature/learning-signal/token-gradient-selection.md)。
