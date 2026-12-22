# Prefix IS 诊断：协议、实测与校准边界

本诊断从历史 inner-bank 实验的 update480 完整 checkpoint 与 AdamW 状态建立独立四卡续训分支，已完成 48 次更新、三个连续 outer。原实验及其冻结 source、日志、checkpoint 不改写。目的是测量同批 16 次更新后 current/behavior prefix 权重退化，而不是先把 IS 加进训练。

本文先列采集协议，再给出实测结果；原训练未记录动作概率，与本诊断已测得 ESS 是两种证据范围。后续生产路径的 RoPE 缓存修复见[执行一致性审计](../../../../infra/numerics/train-inference/README.md#cpu-初始化与-rope-缓存生命周期)，不回写本页历史读数。

## 起点与对照

选取原实验 update480（`global_step_30`）完整快照，独立保留模型四分片、AdamW 四分片、extra/RNG、dataloader、rollout identity 和 reuse controller。原 experiment 为 Qwen3-1.7B ← Qwen3-4B-Instruct-2507，AdamW LR1e-6、batch64、reuse16、shuffle seed42。常数学习率不改变；保留原参数、优化器状态与题池。独立分支只缩短终止预算为 528（48 次新增更新、3 个连续 outer），在私有控制元数据中显式记录终止预算变更；不把诊断分支当作原 1280 更新实验的完成凭据。

每个 outer 生成 64 条新鲜训练轨迹，同一批继续更新 16 次；三个 outer 分别测量并报告，不将相邻 outer 当作独立 seed。原数据顺序和 dataloader 状态恢复；这是平台状态的诊断分支，不承诺与原训练随机数路径逐位相同。读取和评估开销单列。

## 必须保存的原始观测

保存 prompt/response token IDs、response/loss mask、问题身份、outer 与绝对 update、finish reason、实际采样协议及模型来源。rollout 开启 sampled-token processed log-prob，保留真正行为概率 $\log\beta(y_i\mid s_i)$。在 inner0（更新前）、1、2、4、8、12、16 对同一轨迹重算当前学生概率，保存所有有效 token 的 $\log p_k(y_i\mid s_i)$。

评分必须匹配 rollout 的 tokenizer-ID 支持集、temperature=1、top-p=1、top-k=-1；不能把训练 KL 原生词表的概率不加核对地当成行为概率。保留 vLLM 行为与 FSDP 在相同权重下的差异，另算同一 FSDP 评分器的 $p_k/p_0$ 对照。前者反映实际 current/behavior 权重（含数值引擎差异），后者主要隔离参数更新的漂移；两者不能互相替代。

评分不调用 optimizer.step、不推进 scheduler，不同步或刷新行为权重。显式保存/恢复评分 RPC 的 RNG 状态，核对成功更新计数不变，保持本批 token 身份不变。

## 权重与输出

对第 $t$ 个状态（prefix 含 $h=t-1$ 个回答 token）计算

$$
\ell_h=\sum_{i=1}^{h}(\log p_k(y_i\mid s_i)-\log\beta(y_i\mid s_i)),\quad w_h=e^{\ell_h}.
$$

当前位置的动作不进入 prefix 权重。用 float64 累加、log-sum-exp 算矩，不能为避免溢出悄悄截断原始权重。

| 观测                                                    | 用途                                      |
| ------------------------------------------------------- | ----------------------------------------- |
| 绝对长度 0/32/128/256/512/1024/2048/4096/6144 的 prefix | 比较长程累积，分别报告仍存活轨迹数 N      |
| log-weight 的 min/q01/q10/q50/q90/q99/max               | 看正负尾部及集中程度                      |
| mean(w)、mean(w²)、经验 variance、CV²                   | 看矩与尾部，保留 log-moment 避免溢出      |
| ESS=(Σw)²/Σw²及 ESS/N                                   | 看权重集中，按 outer、inner、长度分别报告 |
| 最大归一化权重与 top10% 权重占比                        | 识别少量轨迹支配                          |
| c=2/5/10 截断后的 ESS 与被截去的样本权重质量            | 估计稳定性与截断影响，不宣称偏差已知      |
| p_k/p_0对照及inner0校准                                 | 区分训练漂移和评分/生成引擎差异           |
| 同批 loss、Math/Code/IF 双 bank RKL                     | 对齐观测风险回吐与权重退化是否同时发生    |

在固定绝对长度处，只有生成到该位置的轨迹进入统计；这是行为策略存活子集上的描述，mean(w) 不必等于 1，也不直接给目标条件存活分布的归一化常数。终止位置的变长权重仅作补充，不能把它和固定长度的 ESS 混合。不同问题是固定训练 batch，不是同一 prompt 的大规模重复采样；64 条样本也可能漏掉罕见尾部。ESS 不是有效梯度样本数的精确值。

## 原因判别与边界

若 inner8→16 的 ESS 明显下降，且该区间出现 bank 回吐，支持进一步研究访问漂移，但相关不证明 IS 能改善泛化。若同评分器 $p_k/p_0$ 仍接近 1，bank 却回吐，状态覆盖不足、有限批适配、动量/曲率和跨状态梯度冲突更值得优先检查。若 inner0 的实际行为比率已高度退化，应先审计支持集与评分数值，而非归因于训练更新。

第一轮不做 IS 梯度调制，不改 LR、不换优化器、不扩大 batch。是否做截断 IS 或增加 sampling，等看到上述分布后决定。大平均 ESS 也不足以证明无尾部风险；低 ESS 同样不证明修正优于及时 rollout。

历史六来源实验 `examples/mirroropd/research-evidence/qwen-prefix-six/banks/S0` 与 `Q` 各 128 条，包含逐 token 行为概率；分别为 128658 与 261389 个 token，Math/Code/IF 数量 64/32/32，已核对概率有限且与 response 长度相等。Pair 与本次相同，但历史支持集/停止协议不同，且历史训练 checkpoint 曾按用户要求清理；它们适合补充 teacher/initial 或 checkpoint/initial 诊断，不能代替本次“同一平台 batch 内”的 current/behavior 观测。TOP-D outer bank 只存 token、未见行为概率，不能单独计算 IS。

## 结果归属

研究协议与最终统计、图保存在本专题；执行日志、独立 source 和恢复快照放 `examples/mirroropd/research-evidence/reuse-and-optimizers/prefix-is-inner-bank-20261116`。未实际完成前不填写 ESS 数字。完成凭据须核对 3 批×7 个 inner 评分、每次 64 条轨迹、48 次成功更新及双 bank 覆盖；任何失败保留原始证据，重试另立 attempt。

实现入口为 `prefix_is_probe.py` (`ff7b2ecd0:examples/mirroropd/research/studies/learning_signal/prefix_is_probe.py`)；独立 source 在训练循环中加入更新前回调。带诊断标记的概率评分使用原生 hidden/head 回调：在与 vLLM 一致的 tokenizer 支持集上，按 128 个位置分块，以 FP32 投影和 log-sum-exp 计算所选 token 的概率；既不构建全部序列的词表 logits，也不经过普通 sampled-token 概率内核。差异保存在[probe-source.patch](probe-source.patch)。`prefix_is_report.py` (`ff7b2ecd0:examples/mirroropd/research/studies/learning_signal/prefix_is_report.py`) 将原始概率读数保留到本专题 `probe-data/`，生成图并写入本机 Trackio `prefix-is` 项目；绝不上传。原始矩和截断统计仍可从逐 token 概率复算。

执行中的科学设置以独立配置及输入快照为准。已有两次零新增更新的失败：初始 bank 评分后未恢复 rollout residency，以及保存 64 条 rollout 后，普通 sampled-token 评分 RPC 出现 CUDA illegal access。后者的异步 CUDA 根因尚未定位；原生分块投影用于绕过该执行路径。失败不计入训练样本或成功更新。评分后恢复 residency、prefix 动作索引、权重数值稳定性与分块投影等价性均有 CPU 回归检查；GPU 概率读数仍以实际保存的观测为准。执行与清理凭据保留在运行目录。

## 实测结果：update480→528

三批均完成 16 次成功更新，共 48 次；21 次概率评分与 13 次双 bank 评分齐全，Math/Code/IF 及 development Math 全部有限，训练 loss 与 preclip grad 全部有限。逐 token 概率、轨迹与 bank 原始读数保存在 `probe-data/`，输入来源及观测 SHA256 见 [validated-summary.json](probe-data/validated-summary.json)。评分恢复的起点与原实验一致：initial Math RKL 为 0.2482689227，teacher Math RKL 为 0.2803659263。AdamW 四分片已从同一 checkpoint 恢复。

同评分器比率 $p_{16}/p_0$ 的经验 ESS/N 如下。N 是各批生成到相应位置且 loss mask 有效的轨迹数；这些数值不能直接视为总体渐近 ESS。

| Outer | 128-token prefix | 1024-token prefix | 4096-token prefix |
| ----- | ---------------- | ----------------- | ----------------- |
| 1     | 25.13%           | 3.16%             | 2.44%             |
| 2     | 12.48%           | 5.28%             | 5.08%             |
| 3     | 25.88%           | 1.74%             | 2.33%             |

![三个 outer 的 prefix ESS，实线为实际行为分母，虚线为同评分器 inner0 分母](probe-data/prefix-ess.png)

长 prefix 的权重集中已经很强。第一批 4096-token 位置有 41 条存活轨迹，inner16 同评分器比率的 ESS 约为 1，最大归一化权重约为 0.999999997。该子集上的 mean(w) 约为 0.000339，上界截断到 2/5/10 均不能改善 ESS：观察到的集中主要是多数轨迹权重接近零，不是少量已观测权重超过截断值。存活筛选、有限样本和自适应拟合使这个 mean(w) 不能当作总体归一化检验；它也提示 64 条样本无法可靠覆盖重要尾部。

| Outer | Initial Math inner0 | inner8   | inner16  | inner8→16 变化 | Teacher Math inner0→16 |
| ----- | ------------------- | -------- | -------- | -------------- | ---------------------- |
| 1     | 0.248269            | 0.247723 | 0.248606 | +0.000883      | +0.000099              |
| 2     | 0.248606            | 0.248585 | 0.249594 | +0.001009      | −0.000717              |
| 3     | 0.249594            | 0.247322 | 0.247835 | +0.000514      | −0.002454              |

![各批相对于 inner0 的 Math RKL 变化，左右分别是 initial 与 teacher 状态](probe-data/prefix-bank.png)

三批的 initial Math 在后八次更新中均回升，第三批的全 outer 净收益仍为正。Teacher Math 在第二、第三批全 outer 内继续改善；低 ESS 与 initial-bank 回吐共现，但并不决定所有 bank 的变化方向。三个连续 outer 不是三个独立 seed，也没有做 IS 加权干预，不能从共现推断 IS 能修复泛化。

### 行为概率校准与解释边界

第一批 inner0 尚未更新时，当前 FSDP 与真实 vLLM 行为比率的 ESS/N 在 128/1024/4096-token 位置已经是 84.85%/14.67%/6.48%。333355 个 token 的 log-prob 差值均值约 −0.000606、标准差约 0.03443，概率日志的相关系数约 0.99919。长乘积放大了这类逐 token 差异；不能将实际行为比率的全部退化归因于复用更新。两者使用相同 tokenizer 支持集和采样设置，仍需进一步审计数值路径与评分复现性。

同评分器 $p_k/p_0$ 减少了生成引擎差异，但没有进行零更新重复评分实验，仍含评分器数值复现误差，不能把其全部下降精确归因于参数变化。它在三个批上均出现随更新累积的强退化，足以否定“LR 小，所以长 prefix 权重必然接近 1”的经验假设。

现有结果优先支持比较平台阶段提前 rollout 与扩大不同 prompt 数的简单对照。直接上完整 prefix IS 的权重集中风险很高；只做上界 clipping 也不能保证可用的 ESS。若继续研究 IS，应先补零更新重复评分校准，再比较短 prefix、分段/截断权重与新 rollout，分别报告偏差和采样成本。

后续在独立的 50-outer 训练中复现同权重低 ESS，并验证了共同算子 forward，见 [TIM 与执行一致性](../../../../infra/numerics/train-inference/README.md)。旧实验的 6.48% 与新实验的 5.17% 来自不同轨迹批次。

[Prefix 权重变换](weights/README.md)同时比较原始、几何平均和 VESPO 核下的 ESS 与绝对尺度。[ESS 与后续 rebound 的配对检验](../stopping-signals/ess-rebound.md)进一步用原始概率复算当前 ESS，并只用后续 RKL 变化作离线标签；同时检查 TIM 对齐分支中固定 inner 后的关系。

## 原训练日志的可观测范围与测量动机

以下描述原 fixed16 日志，解释为何需要独立 probe；不表示本页已完成的 probe 或后续加权分支仍缺少 ESS。

### Prefix 与训练 state：原日志能判断什么

自回归模型的 state 就包含 prefix。这里至少有三种不同机制：复用导致当前策略与行为策略的访问分布分离；64 条有限轨迹不能覆盖总体状态；当前训练状态与固定 initial/teacher bank 的目标分布不同。现有曲线无法将三者分解。

条件 full-vocab reverse KL 的方向没有因为回升而变成错误，但“让这个状态上的学生靠近教师”不能保证共享参数使所有其他状态也靠近教师。若更新方向为 $v$、held-out 梯度为 $g_H$，则 $\Delta K_H\approx-\eta\langle g_H,v\rangle$；同批下降不约束这个内积的符号。AdamW 动量及有限步曲率也可能改变方向。尤其是本轮训练 loss 下降幅度早期约 0.05084、400 以后约 0.04967，几乎不变，而后 8 步 bank 收益从早期正值变成负值，说明可迁移收益正在耗尽，不能仅凭训练 loss 继续下降决定多拟合。

teacher Math 平台期只有 7/22 批后 8 步变差，initial Math 则 15/22。这说明结果依赖评估状态分布；它支持研究状态覆盖和梯度冲突，但不是“已经证明行为策略漂移是根因”。纯粹切换 batch 而不改变权重，也不会使固定 bank RKL 立即跳变。

### 原训练的条件 RKL 与缺失观测

这里必须分别回答 student/teacher 与 current/behavior。

| update | initial Math 上的 student→teacher KL | teacher Math 上的 student→teacher KL |
| ------ | -----------------------------------: | -----------------------------------: |
| 0      |                              0.41170 |                              0.42231 |
| 208    |                              0.26376 |                              0.29674 |
| 320    |                              0.25381 |                              0.28796 |
| 480    |                              0.24827 |                              0.28037 |
| 560    |                              0.24622 |                              0.27824 |

这些是固定 bank 上条件 KL 的问题均值，不是序列 KL，也不是 current/behavior KL。它们说明学生还没有在这些状态上匹配教师，不能据此算 prefix 权重或判断学生 16 步内漂移多少。每轮行为策略来自 rollout 时的学生；同轮后续学生漂移需要另外记录。

核查现有冻结指标、generation parquet 与 bank rkl parquet：指标保留教师 KL 和位置分桶；generation 保留 prompt/response token；bank parquet 保留 KL 总和及位置分桶。三者均缺少同轨迹的行为策略和当前策略 sampled-token log-prob。因而 **原训练日志本身未记录实际 prefix IS 方差、ESS、current/behavior KL**；[可复算核查结果](observability/prefix-diagnostics.json)以 null 表示，不能从 teacher KL 填补。

平台 22 批每批首个 inner 的有效训练 token 总数除以 64，平均为 4780 token/回答，各批均值范围4295–5254。它是 loss mask 下的有效长度，不保证等于全部生成长度，也不是单条轨迹长度分布；用于说明本实验面对的是长 prefix。逐批值见[prefix-lengths.csv](observability/prefix-lengths.csv)。

### Prefix IS 是否会有很大方差

精确关系是 $\operatorname{Var}(w)=e^{D_2(P_{\rm current,prefix}\Vert P_{\rm behavior,prefix})}-1$，独立轨迹的大样本 ESS 比例为 $e^{-D_2}$。小平均 KL 不能控制这个二阶矩；长 prefix 上少数罕见 token 的巨大比率也可能主导权重。

若额外假设每个历史的单 token 条件 Rényi-2 divergence 一致≤$\epsilon$，长度为 $h$ 的 prefix 有方差上界 $e^{h\epsilon}-1$、渐近 ESS 比例下界 $e^{-h\epsilon}$。在 4096 token 时，要保证 50% ESS，所需一致条件界约为 0.000169；保证 90% 则约 0.0000257。这些是条件保证，**不是测得的策略距离或实际 ESS**。

![长 prefix 条件界的敏感性；非实测 ESS](observability/prefix-bound.png)

仅凭原训练日志既不能断言 IS 方差一定大，也不能因为 LR 小就断言它安全。更关键的是，它只重新加权已有状态，不能补出未见过的轨迹；若主要问题是有限批过拟合或固定 bank 的梯度冲突，即使权重接近 1，也不解决根因。teacher/student prefix IS 则进一步改变训练目标，不是修正 reuse 的同一个开关。
