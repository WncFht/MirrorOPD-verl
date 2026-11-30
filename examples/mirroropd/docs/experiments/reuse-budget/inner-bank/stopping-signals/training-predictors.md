# 训练侧指标能否提前预测 held-out RKL 回升

现有数据支持继续研究训练侧停止信号，但尚未找到能稳定替代 held-out RKL 的单一指标。固定 inner 后，TIM 对齐方法分支中的短 prefix ESS 和相对梯度范数有探索价值；普通 OPD 训练中，已有 loss/grad-norm 标量没有稳定外推。完整条件 anchor KL 只在部分加正则或 weighted-target 的分支记录，不能据此判断普通 OPD 中它是否优于 ESS。本分析只读取保存数据，不新增训练或 GPU 实验。

## 背景：PCGR 论文能提供什么

本分析依据提供的 `60749_Not_All_Tokens_Should_Up.pdf`，标题为《Not All Tokens Should Update the Same Parameters: Prefix-Conditioned Gradient Routing for On-Policy Distillation》，ICLR 2027 匿名投稿。其 §3.1 定义累计 teacher/student sampled-token 绝对 log-prob 差，§3.2 用历史 verified successes 的 NLL 梯度作为保护参考，§3.4 按参考梯度冲突分配 block gate，Proposition 2 给出参考目标的一阶下降条件。论文每批 fresh rollout 只更新一次；没有检验本项目的 reuse16/32 刷新时机。

可迁移的关键是**更新方向与参考目标的冲突**。论文中的累计 discrepancy 是经验风险代理；冲突集中系数 κ 说明 blockwise routing 比 scalar gate 更省失真，不是停止阈值。参考 NLL regression、固定 bank teacher-RKL rebound 和任务准确率退化是三个不同读出。完整推导及 AdamW 条件见[参考梯度与刷新信号](../../../../theory/mirror-descent/reuse-residuals.md#9-从-pcgr-的参考梯度到-rollout-刷新信号)。

## 实际数据、标签与时间边界

分析入口是 [reuse_predictors.py](../../../../../research/studies/rkl_optimizers/reuse_predictors.py)，输出 [summary.json](signal-validation/summary.json)、[逐特征配对 CSV](signal-validation/pairs.csv) 与 [PDF 图](signal-validation/predictors.pdf)。原始来源逐文件记录 SHA256；新训练的完整指标日志保存为固定快照，默认复算不会继续吸收正在写入的日志。

| 数据                   | 本次覆盖                                                 | 在线特征 / 离线标签                                                                             | 可解释范围                                                   |
| ---------------------- | -------------------------------------------------------- | ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| 历史 fixed16           | 80 outer、1280 更新；前 13、旧平台 22、新增后段 45       | after8 使用更新 1–8 产生的 pre-update θ0–θ7 统计；标签 K16−K8                                   | 原始非 TIM 对齐路径；initial Math128；单训练 seed            |
| TIM 对齐分支           | 去重后 60 个起点×方法组合；只有 rollout30/31/32 三个起点 | 当前 θ4/θ8 的 sampled log-prob 与 raw ESS；先前 update 的 loss/norm；标签 K8−K4、K16−K4、K16−K8 | initial/teacher 各 24 题、六来源等权；方法改变目标和梯度方向 |
| 新 aligned reuse8 主干 | update1–480；完整面板 20 批、缩减面板 40 批              | after4 只读 θ0–θ3 的训练统计；标签 K8−K4                                                        | 前 160 步用 initial886，之后 initial256；两种口径不拼接      |
| fork8                  | 同一 update480 后新增 160 更新、20 批                    | 同上；initial256                                                                                | 共同 checkpoint 续训，非独立 seed                            |
| long0                  | 本分析冻结快照 96 次更新                                 | 冻结保存，但不加入多批分类统计                                                                  | 冻结时尚未完成；后来已到 128，但单批不能作为多批样本         |

long0 的原运行后来已完成 128 次更新，见[固定刷新完成状态](../rollout-refresh/README.md#固定刷新实验与完成状态)。本报告保留已发布的 96-update 输入快照和 SHA；该单批原本就未进入分类统计，因此本次状态勘误不改变下列表格，不将新日志悄悄拼入冻结分析。

定义未来 rebound 为 $Y=K_{k+h}-K_k>0$；特征只读取决定时已经可得的训练信息。Pearson 衡量回升幅度关系，AUROC 衡量回升/不回升的排序，0.5 为无排序力。统一保留“数值越大越危险”的方向；低于 0.5 不能在同一测试数据上反转后宣称成功。另保存排除 $|Y|\le10^{-4}$ 的敏感性结果，此界只是效果量筛选，不是已校准数值噪声。

已核查 sampled scores 的 64 条训练轨迹身份，并从原始 FP64 log-ratio 重算 prefix ESS，与原 weights 日志相符。统计单位是 rollout batch，不是 token、位置或方法分支；未给出把 60 分支当独立样本的置信区间。

## 历史 fixed16：前段关系不能外推到后段

| after8 训练特征            | 旧平台 22 批 Pearson / AUROC | 新增后段 45 批 Pearson / AUROC |
| -------------------------- | ---------------------------- | ------------------------------ |
| 已观测 training RKL 下降量 | +0.660 / 0.886               | +0.020 / 0.622                 |
| 最近两步平均下降量         | +0.625 / 0.895               | −0.025 / 0.451                 |
| 当前 preclip grad norm     | +0.062 / 0.524               | +0.043 / 0.366                 |
| 当前/本批初始 grad norm    | +0.005 / 0.476               | −0.027 / 0.732                 |
| loss 二阶差分              | −0.001 / 0.562               | −0.091 / 0.439                 |

后段 45 批中 41 批回升，永远预测“停止”就有 91.1% accuracy，却只有 0.5 balanced accuracy。因此高一致率必须同时报告类别基准。

做一次事后时间外推：前 35 批拟合单特征阈值及方向，冻结后测新增 45 批。结果如下；本历史已经用于开发，所以这是回顾性验证，不是 untouched test。

| 规则特征            | 测试 accuracy | 测试 balanced accuracy | 预测停止批数 |
| ------------------- | ------------- | ---------------------- | ------------ |
| training RKL 下降量 | 84.4%         | 0.576                  | 40/45        |
| 最近下降量          | 66.7%         | 0.479                  | 32/45        |
| 当前 grad norm      | 75.6%         | 0.527                  | 36/45        |
| 相对 grad norm      | 60.0%         | 0.442                  | 29/45        |
| 当前 training RKL   | 91.1%         | 0.500                  | 45/45        |
| 固定 inner8 停止    | 91.1%         | 0.500                  | 45/45        |

相对梯度范数在后段的 AUROC 看似尚可，但前段拟合的方向相反，时间外推失败。当前 training loss 规则的 91.1% 只是复现“后期每批都应少做”的阶段判断，没有证明逐批自适应。

## TIM 对齐分支：短 prefix 比长 prefix 保留更多信息

以下固定决定点 inner8、预测剩余 8 步；风险方向预设为更大漂移、更低 ESS、更大相对 grad norm。initial bank 有 31/60 个分支回升，teacher bank 只有 6/60。

| 训练侧风险量               | initial Pearson | initial AUROC | teacher AUROC |
| -------------------------- | --------------- | ------------- | ------------- |
| 1−128-prefix ESS/N         | +0.477          | 0.788         | 0.241         |
| 1−512-prefix ESS/N         | +0.345          | 0.758         | 0.213         |
| 1−1024-prefix ESS/N        | +0.187          | 0.565         | 0.235         |
| 1−4096-prefix ESS/N        | +0.128          | 0.587         | 0.367         |
| 1−单 token ESS/N           | +0.019          | 0.563         | 0.093         |
| sampled old/current KL，k3 | +0.232          | 0.653         | 0.114         |
| sampled old/current KL，k1 | +0.446          | 0.655         | 0.222         |
| token log-ratio 二阶矩     | +0.299          | 0.693         | 0.108         |
| token 绝对 ratio deviation | −0.008          | 0.513         | 0.093         |
| 相对 preclip grad norm     | +0.341          | 0.877         | 0.370         |

k1 为 $E_{\rm saved}[\log q-\log p]$，k3 为 $E_{\rm saved}[\exp(\log p-\log q)-1-(\log p-\log q)]$；其总体目标在固定策略、真实 q 采样下是 $\mathrm{KL}(q\Vert p)$。这些回答已被反复拟合，有限样本和自适应依赖会带来偏差；它们不是完整词表的 $\mathrm{KL}(p\Vert q)$。实际 $q$ 与行为概率在本面板起点已逐位对齐。

长 prefix ESS 接近一条历史主导的地板，短 prefix 保留了更多动态范围。排除 $|Y|\le10^{-4}$ 后，128/512/4096-prefix 的 AUROC 为 0.800/0.796/0.603，初步排序没有由极小变化完全造成。但风险量对 teacher bank 的方向明显不同，说明它不是普遍的“更新会坏”信号。

同一信号也依赖预警时刻：128-prefix ESS 在 inner4 预测 4→8、4→16、inner8 预测 8→16 的 AUROC 分别为 0.592、0.577、0.788；相对 grad norm 对应 0.540、0.833、0.877。inner8 上的优势不能称为提前到 inner4 就有效。

### 跨起点阈值的一致率

每次只在另外两个起点拟合阈值及方向，在剩余起点评估；同方法会出现在训练和评估起点，所以只能检验跨起点迁移，不是跨算法验证。表中为三个 fold 的 balanced accuracy。

| 特征                 | rollout30 | rollout31 | rollout32 |
| -------------------- | --------- | --------- | --------- |
| 128-prefix ESS risk  | 0.675     | 0.667     | 0.583     |
| 512-prefix ESS risk  | 0.611     | 0.767     | 0.667     |
| 4096-prefix ESS risk | 0.460     | 0.561     | 0.750     |
| sampled KL k3        | 0.651     | 0.778     | 0.625     |
| 相对 grad norm       | 0.873     | 0.817     | 0.875     |

相对 grad norm 是这个方法面板中最强的探索信号，但正则强度、目标及加权算法本身会改变 norm 和 rebound；普通 OPD 的历史时间外推又不成功。因此不能按此表直接把它部署为通用阈值。普通未加权 none 只有三个起点，无法据此估计可靠分类性能。

### anchor KL 为什么尚不能胜出

精确条件 current→anchor KL 保存在 26 个正则/weighted-target 分支，普通 none 及其他分支未记录；其中包含原生支持与合法动作支持两种定义。inner8 可得的是θ7 更新前值。混合面板的 initial Pearson 为−0.551、AUROC 为 0.420；teacher Pearson 为−0.804、AUROC 为 0.181。这不能推出“anchor KL 越大越安全”：方法同时改变了 teacher 吸收、漂移和未来方向，而且各起点阈值方向不稳。

[anchor KL=1 的干预收益](../interventions/README.md)回答“加正则是否有帮助”，本节回答“观测到的 KL 能否选择停止时刻”。前者有效不蕴含后者有效。需要在相同普通 OPD 中、不同新 batch 上同时记录精确 anchor KL，才可公平比较它与 ESS。

![训练信号与未来 RKL 变化](signal-validation/predictors.png)

## 新 aligned 普通训练：廉价标量没有复现强预测

统一比较 after4 已有的 pre-update 训练统计与后 4 步收益。

| 数据面板            | 批数 / rebound | 相对 grad norm AUROC | 最近 training 下降量 AUROC | training 下降总量 AUROC |
| ------------------- | -------------- | -------------------- | -------------------------- | ----------------------- |
| reuse8 初始完整面板 | 20 / 0         | 不可定义             | 不可定义                   | 不可定义                |
| reuse8 缩减面板     | 40 / 11        | 0.442                | 0.470                      | 0.489                   |
| fork8 缩减面板      | 20 / 6         | 0.417                | 0.321                      | 0.357                   |

完整面板 20 批全都继续改善，相关性再高也不能证明回升分类能力。后续两段最便宜的 loss/norm 特征仍没有稳定辨识力；它们未记录行为评分、完整 anchor KL 或 PCGR 参考梯度，因此不能用于补出这些指标的预测结果。

## 指标选择与下一步测量

按现有证据，优先保留**128/512短prefix ESS、sampled k3 及 log-ratio 二阶矩**作为漂移候选；4096-prefix ESS 作为访问漂移警报，不单独做停止器。相对 grad norm 作为零额外 forward 的辅助量保留，并始终配固定 inner 基准。以上“优先”是探索建议，不是统计确认的最优排名。

更接近机制的是**参考梯度与实际 AdamW 位移的内积**。若目标是 rebound，应优先使用少量历史训练轨迹上的 teacher-RKL reference，而非直接把论文的 verified-NLL reference 等同于 RKL。每 outer 或每 4 步计算一次小 reference，后续累积 $r^\top\Delta\theta$；它比每步完整 bank 更可能节省成本，但 reference backward 及保存梯度的成本需实测。当前日志没有这个点积，不能声称它已经与 rebound 一致。

无需额外 bank 的另一候选是 $R^2=E_s\operatorname{Var}_{p_\theta}\log(p_\theta/T)$，可在现有 full-vocab 投影增加二阶矩；它测局部剩余信号，配实际下降/秒和行为漂移，不能单独保证跨状态收益。原日志没有二阶矩、参考梯度或实际参数位移，无法从 loss 均值与 norm 重建。

PCGR 的累计 teacher/student discrepancy 也尚未精确验证：已保存 score 文件只有当前/anchor 动作分数，teacher 缓存是 hidden/head，需要重新词表投影才能得到教师动作 log-prob；training RKL 位置均值不是绝对 gap，不能用来冒充该指标。本轮不为补指标启动 GPU 计算。

建议先在同一普通 OPD、更多新 batch 保存这些训练统计，保持 loss 和更新轨迹不变，用未来 RKL 仅作离线标签。确认实验需固定 inner 内比较、按训练阶段分层，在不同 batch/seed 冻结阈值，并测试是否优于固定 8/12 或匹配平均 reuse 的策略；最终仍需实际刷新 rollout 的同 GPU-hours 对照。能预测旧轨迹继续更新有害，还不等于已经证明新 rollout 有净收益。

复算：

```bash
python examples/mirroropd/research/studies/rkl_optimizers/reuse_predictors.py
```

默认使用首次保存的新训练日志快照；只有显式传入 `--refresh-snapshots` 才更新该部分证据。历史与分支源不改写，全部统计、候选阈值及方向保存在 summary，逐样本数值在 CSV。

如果控制变量从“停止 reuse”扩展为“逐步缩短更新前缀”，见[漂移、截断与下降方向分析](../../../../theory/mirror-descent/reuse-horizon.md)；真实主干裁短能否省时，见[既有 actor 计时证据](../../../../infra/performance/full-vocab/training.md#更新-token-数与-actor-耗时)。
