# OPD 的生成长度与监督长度控制

截至 2026-11-25，已有论文用固定截断、训练进度、teacher/student 相容性、prefix/full 梯度对齐和随机 horizon 减少 OPD 计算。它们通常同时缩短生成、teacher scoring 和学生更新；不能把报告的总加速比直接套到“先生成完整轨迹，再只缩短 reuse update”的方案。后者的数学分析见[同批 reuse 前缀](../../theory/mirror-descent/reuse-horizon.md)，本地耗时证据见[训练性能](../../infra/performance/full-vocab/training.md#更新-token-数与-actor-耗时)。

## 控制信号与最接近的工作

| 论文及一手来源                                                                                                                   | 长度由什么决定                                                                                                                                                  | 与同批渐缩 reuse 的关系                                                                                                |
| -------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| [Less is More: Early Stopping Rollout for OPD](https://arxiv.org/abs/2605.27028)，ESR，v1                                        | 固定 response 前 N tokens；N 由 sweep 选择，并非每步自适应 KL/entropy gate                                                                                      | 最简单 prefix baseline；§5.3 的高 KL／高 entropy 选 token 对照不等同于实际长度控制器                                   |
| [Are Full Rollouts Necessary for OPD?](https://arxiv.org/abs/2605.31490)，所读 v2                                                | TOPD 固定截断，POPD 随训练推进扩长                                                                                                                              | 支持研究 horizon，不直接处理旧批次内部的参数漂移；其序列 future log-ratio 噪声分析不能原封不动套到 full-vocab local KL |
| [ADWIN: Adaptive Windows for Horizon-Aware OPD](https://arxiv.org/abs/2605.28396)，v1                                            | 以延迟 full-rollout probes 检查 prefix/full 方向 cosine，取达到约 0.707 的最短候选长度，可缩可扩                                                                | 最接近“用理论支持自适应前缀”；它调节新 rollout 的同步长度，非固定旧批次逐次单调渐缩                                    |
| [Prune-OPD](https://arxiv.org/abs/2605.07804)                                                                                    | top-k overlap 低于阈值记 bad event，累计事件使可靠性权重下降；可靠长度达到预算边缘的 batch 比例控制扩长／耐心缩短                                               | 相容性是 teacher/student 关系；不能直接用作 behavior/current staleness 指标                                            |
| [Adaptive FastOPD](https://arxiv.org/abs/2607.29494)                                                                             | 监测当前末端 chunk 的 overlap、shared probability mass、shared-greedy 和 unshared-token penalty；相对阶段基线归一化，取最差项做 EMA，平台期且长度利用充分才扩长 | 多信号 progress controller，方向为短到长；无需 held-out RKL，但监督信号平台不保证 held-out 改善                        |
| [Flash-OPD](https://arxiv.org/abs/2610.06105)，v1                                                                                | 边生成边验证；累计低 overlap 事件达到预算即停，近期事件率决定下次验证间隔                                                                                       | 在线单条轨迹 stopping，节约尚未支付的 rollout；其 teacher 调用也有成本                                                 |
| [Does OPD Need to Complete Every Rollout?](https://arxiv.org/abs/2610.21337)，STOPD，所读 v5（2026-11-17）                       | 逐条轨迹独立随机 cutoff，按 block 修正覆盖概率，token loss 乘 inverse retention probability                                                                     | 无需自适应状态信号；是重要的随机截断、目标保持及成本 baseline                                                          |
| [Rethinking Supervision Scaling in OPD: From Dense Supervision to Stochastic Horizons](https://arxiv.org/abs/2611.20687)，SH-OPD | batch 共用随机 horizon，生存概率 Pr(H≥kH0)=k^(−α)，有限 α 保留深位置曝光                                                                                        | 不做 STOPD 式 IPW，承认 supervision reweighting；固定-prefix replay 和 block controls 直接关联 reuse 研究              |

另有 [On the Position Bias of OPD](https://arxiv.org/abs/2606.22600)，所读 v3，以累计 teacher/student sampled-token 绝对 logprob 差重加权；其所有 token 有基础权重，并非真正裁短执行。[Prefix-Guided OPD](https://arxiv.org/abs/2606.21994)利用前缀 overlap 筛选 rollout；sample selection 和 horizon selection 需要分开比较。

## ADWIN 的理论和成本边界

§3.2 令 g 为目标方向、M 为局部曲率，在局部二次 surrogate 下，方向 d 的最优效用为 [gᵀd]₊²/(2dᵀMd)，因此方向对齐比单纯梯度范数更能解释 prefix 是否有用。§4.2 使用 prefix/full consensus ρ，令 SNR=ρ²/(1−ρ²)，把 SNR≥1 转为 ρ≥√2/2。该阈值表达一种近似质量选择，不是 held-out generalization 定理。

§4.1 把一小部分未完成前缀放进异步 pool，向完整长度延伸，并限制 probe 的优化步数陈旧程度。异步执行减少关键路径阻塞，不消除总 GPU 成本。§4.2 文字称在当前学生参数下经 forward 评估方向；论文对完整参数梯度／方向表示的实现交代不足，不能据此宣称精确参数 cosine 仅需一次普通 forward、或该指标零额外 backward 成本。本次核对论文正文，未验收其代码与吞吐。

## 相容性方法实际测什么

Prune-OPD 的 overlap Oτ=|TopK(student)∩TopK(teacher)|/k，低于阈值记 Bτ=1，Cτ=Σj≤τBj，可靠性 Rτ=clip(1−w_drop Cτ,0,1)。Loss 权重还加 w_base，因此 Rτ=0 不代表该 token 完全不训练。动态预算使用 Rτ>ε 的有效长度 E；若 E 达到当前预算减 margin 的样本比例足够高，就增加预算，连续低 hit 才缩短。

Flash-OPD 则在生成中真正停止：累计 low-compatibility 事件达到 B 即停，近期事件率预测距离预算还有多远，只用于安排验证间隔。不能把这个实现描述成“一预测未来不可靠就停止”。它报告的 2.23–7.52 倍总训练加速包含生成节约，不是 update-only 倍率。

这类指标比较的是 T 和 π。同批 reuse 时，π 可能越来越贴合旧轨迹上的 T，overlap 因而改善；与此同时 π 已经偏离 μ，旧状态不再代表新 rollout。因此需要把监督相容性和行为漂移分开记录。

## 随机截断提供的理论对照与反例

STOPD 设位置 t 的保留概率为 pt>0，对独立 cutoff 有 E[1[t retained]gt/pt]=gt。它证明的是相同局部监督及 baseline differentiation rule 下的期望 gradient sum；实际 token-mean 还使用前一步的加权 token 计数作为分母，并分析该分母与完整当前计数的偏差。不能把随机分母的比值说成无条件精确无偏，也不能把 Adam 的参数更新说成期望与 full update 完全一致。

论文 §5.1 报告 student update 加速 1.2–1.8 倍，明确归因于 forward/backward 处理更少 token。Appendix E 的一个数学设置中，Qwen3-1.7B-Base←Qwen3-4B-Instruct-2507、batch128，前 100 步平均 token 从约 9403 降到 5781（表中是每条 response 的长度尺度），update 从 91 秒降到 53 秒，总 step 从 516 秒降到 256 秒。这是不同训练轨迹上的方法级统计，不是同一 batch 的因果长度 sweep，更不对应本仓库的几秒 actor RPC。

Appendix F 比较固定前 100 token 的 ESR：其正确率较早饱和，评估长度及截断比例持续上升。作者将其联系到固定 prefix 截断漏掉较长回答的 EOS 监督。这个结果提醒单调渐缩方案保留长期深位置与自然 EOS 的曝光；它不是所有模型／任务都必然发生的失败。

SH-OPD §3 的固定轨迹 replay 显示监督长度收益饱和，但 equal-budget block controls 中，后段自身 discrepancy 仍能降低约 92%，跨 block 也有明显改善。因此“深位置可学习但部分信号重复”比“后段没有梯度／完全无用”更符合其证据。其随机 horizon 保留少量深位置，与永久删尾有实质区别。

## 对方案新意的判断

“较短前缀有用”“按信号调长度”“以梯度对齐论证截断”和“随机截断以减少训练时间”都有直接先例。尚值得单独检验的命题是：**以 behavior/current 的 prefix 漂移预算决定同批多次 reuse 的可信 horizon，再结合方向效用及实测 update 时间决定继续更新或刷新。** 本次检索没有确认已有论文完整采用同一组合，但这不是穷尽检索或 novelty 保证。
