# 批内 reuse：收益回吐、漂移指标与刷新策略

这里研究同一批 rollout 连续更新时，训练拟合何时不再转化为固定状态上的收益，以及能否用训练侧信号决定何时生成新轨迹。建议先看最低点位置与完整历史趋势，再按问题进入 ESS、预测或干预报告。所有固定 bank RKL 都是在保存回答上重新评分，不是 student 重新生成答案的准确率。

逐 token 原始观测和超过源码大小限制的派生表保留在本地，内容身份见[本地证据清单](local-evidence.json)。Git 保存报告、生成器、汇总与图；重新检出源码不会自动带回完整观测，复算需要恢复清单列出的同哈希文件。

## 按问题找报告

| 想回答的问题                              | 文档                                                      | 数据与状态                                                                    |
| ----------------------------------------- | --------------------------------------------------------- | ----------------------------------------------------------------------------- |
| 每个 outer 做到第几步最好，随训练怎么变？ | [最低点位置](within-outer/minimum-position/README.md)     | 历史 reuse8/16、Qwen 四种方法、R1/Polaris 与 JustRL；完整 outer 的事后 argmin |
| 后期收益回吐是否更频繁？                  | [完整轨迹趋势](within-outer/trends.md)                    | 历史 fixed16 全部 80 outer／1280 更新；同一 seed 的时间扩展                   |
| 最初如何发现回升，其他 bank 怎么样？      | [回升分布](within-outer/census.md)                        | 冻结于 560 更新／35 outer；保留 Math/Code/IF 及相关分析                       |
| 换批的 loss 跳升和同批回升是什么关系？    | [同权重局部分析](within-outer/plateau.md)                 | 冻结于 528 更新；20 个平台 outer 与 368/384 示例                              |
| prefix ratio 是否真的偏离 1？             | [Prefix IS 诊断](policy-drift/README.md)                  | 独立 480→528 分支，3 批×16 更新；含未对齐的行为概率与同评分器对照             |
| 变换权重能提高 ESS 吗，是否会使梯度消失？ | [权重变换与绝对尺度](policy-drift/weights/README.md)      | 上述三批的离线变换；没有将变换用于训练                                        |
| 低 ESS 能提前预示后续回升吗？             | [ESS 与未来回升](stopping-signals/ess-rebound.md)         | 原三批与 TIM 对齐分支；配对未来标签、阈值敏感性与 ESS 定义                    |
| loss、norm、KL 等是否比 ESS 更有效？      | [训练侧预测指标](stopping-signals/training-predictors.md) | 时间外推及固定 inner 比较；保留输入快照，尚无通用阈值                         |
| 实际加权或加入 anchor KL 后会改善吗？     | [加权与条件 KL 干预](interventions/README.md)             | 63 个真实训练分支／1008 更新；小面板、三个相关起点                            |
| 更频繁 rollout 或动态停止怎么比较？       | [固定刷新对照与动态方案](rollout-refresh/README.md)       | 已完成更新的固定刷新分支与单批 reuse128；动态停止仍为待验证设计               |

`census.md`、`plateau.md` 和 `trends.md` 是同一条历史训练的不同分析窗口，不是三次独立实验。前两篇保持原冻结截面，完整时间趋势由 `trends.md` 负责；跨方法最低点位置统一由 `minimum-position/` 维护，不在各页另存一套持续更新的总览。

## 目前证据支持什么

历史 Qwen3 fixed16 训练中，后期同批 training loss 继续下降，initial Math bank 却常在 outer 结束前达到最低。完整轨迹新增后段 45 个 outer 中，41 批后 8 步使该 bank 变差，最低点位置中位数为 inner10；逐批并非单调恶化。这个结果支持检验减少后期 reuse，不等于实际提前 rollout 已经优于固定 16。

该规律依赖模型对与读出分布。Qwen 四种长训练在 initial bank 上的平均最低点位置普遍提前，teacher bank 则更不稳定；R1←JustRL 的 initial bank 在 30/30 个 outer 中仍于 inner16 达到观测最低。因此不能从一条 Qwen 轨迹推出通用 reuse 上限，端点最低也不排除窗口外还有收益。

长 prefix 上的权重集中已在独立 probe 及后续对齐分支中实测。高单 token ESS 不保证高 prefix ESS；低 prefix ESS 也尚未证明能优于 inner 时钟或固定 8/12 的停止规则。权重整体缩小与相对集中不同，ESS 须结合均值、二阶矩和数值下溢解释。

真实干预中，条件 anchor KL=1 在小面板三个起点的双 bank 平均 RKL 上有改善，是候选方案；MATH-500 来源仍有负结果，尚无多 seed 或完整生成准确率支持生产切换。严格 prefix IS 和完整 prefix 导数没有显示统一优势。生产默认与科学候选分别解释，详细方法及成本只在[干预报告](interventions/README.md)维护。

## 阅读时先对齐这四件事

| 维度     | 本目录采用的区分                                                                                          |
| -------- | --------------------------------------------------------------------------------------------------------- |
| 时间     | training loss／grad norm 通常为更新前观测，固定 bank 为更新后观测；以各报告的权重坐标为准                 |
| 回升     | 相邻一步增加、后 8 步净变差、终点相对批内最低的回吐、换批 loss 跳升是不同量                               |
| 概率比   | current/behavior衡量旧生成历史，current/anchor隔离部分引擎差异；teacher/current的前缀一致长度属于另一指标 |
| 证据层级 | 离线重算、单批真实更新、长期刷新训练、任务准确率各自报告，不相互替代                                      |

原 fixed16 训练日志没有记录动作 logprob，因此不能单靠它计算 ESS；独立 probe 后来已补测，不能再概括为“本专题 ESS 未测得”。历史“TIM 已对齐”只适用于对应保存批次和当时验收；后续确认的 CPU 初始化 RoPE 缓存缺陷及 GPU 回放见[执行一致性审计](../../../infra/numerics/train-inference/README.md#cpu-初始化与-rope-缓存生命周期)，历史分支数字不被新修复追溯改写。

同一批有限轨迹的拟合、behavior/current 访问分布漂移、固定 bank 与训练状态分布差异都可能影响回吐。Full-vocab 消除了当前位置动作求和的采样误差，没有消除 prefix 状态采样误差。现有相关性与小分支干预仍不能唯一分解这些原因。

## 目录与脚本约定

| 目录                                           | 放什么                                                          |
| ---------------------------------------------- | --------------------------------------------------------------- |
| [within-outer](within-outer/README.md)         | 回升统计、局部对齐、完整历史趋势与跨实验最低点位置              |
| [policy-drift](policy-drift/README.md)         | 原始 prefix 诊断、概率数据、离线权重变换与可观测量审计          |
| [stopping-signals](stopping-signals/README.md) | ESS／loss／norm 的未来回升预测与开发信号回放                    |
| [interventions](interventions/README.md)       | 真正改变训练的状态权重、条件 KL、weighted teacher；短程扫描另列 |
| [rollout-refresh](rollout-refresh/README.md)   | 固定刷新协议、单批 reuse128 与动态停止设计                      |
| `archive/`                                     | 已被替代的计划                                                  |

**简单、只服务本报告的脚本与正文就近放置**，例如 `within-outer/census/analyze.py`、`within-outer/plateau/analyze.py`、`within-outer/minimum-position/plot.py`、`policy-drift/observability/prefix_diagnostics.py`。较复杂或多处复用的统计、训练、模型评分与监控留在 `research/studies/`；文档脚本可以导入这些公共函数，不复制一份实现。

图片、数据随所属报告归位，不再使用跨主题的公共 `trend-analysis/`。JSONL／逐 token 概率与冻结 JSON 保持原字节；迁移只更新活动文档和生成器的路径，证据内的旧路径仍表示当时来源。原始训练与 checkpoint 留在 runs，文档不搬运模型文件。

各篇末尾提供输入、生成器与复算方式，不要求从运行队列重建结果。[固定刷新状态核验](rollout-refresh/data/reuse-comparison-status.json)只证明本地日志中的已应用更新，不证明完整 checkpoint、准确率评测或实时 GPU 状态。预测报告中的 long0 仍保留 96 更新的冻结输入，原运行后来完成 128；两者明确分开。

后续优先补齐固定刷新实验的同预算效果与生成准确率，验证候选训练信号能否跨 batch／seed 迁移；若扩大 prompt 数同时改变 actor batch，应分别报告更新次数和每次更新 token 量。动态控制必须计入控制 probe 成本，并与简单固定／预定调度比较。训练、排队和故障修复不由本目录文档整理触发。

相关入口：[Reuse 与镜像残差](../../../theory/mirror-descent/reuse-residuals.md)、[Prefix IS 理论](../../../theory/prefix-is.md)、[师生前缀一致长度](../../rollout-policy/prefix-stopping/README.md)、[训练与推理性能](../../../infra/performance/README.md)。

## 从运行目录补回的证据与待补分析

| 材料                                  | 归属与处理                                                                                                                                                           |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| long0／long160／long480 单批 reuse128 | 已从三份原始日志重算，补齐旧 summary 缺少的 long480，见[单批完整轨迹](rollout-refresh/single-batch.md)；每组 128 次实际更新、129 次双 bank 读出                      |
| 18 组历史 prefix 短程扫描             | 已补入[短程权重扫描](interventions/prefix-sweeps.md)，保留原图和来源；仅比较 inner0..32，早于 CPU RoPE 修复                                                          |
| fork8／reuse2／online 固定刷新分支    | 已有 480→640 的更新状态证据；仍需补同预算效果、rollout 与更新耗时，以及生成准确率的统一比较，见[刷新报告](rollout-refresh/README.md)                                 |
| Power25 ESS 与最低点位置关联          | `runs/reuse-feasible-20261126/long-training/data/power25-ess-minimum-analysis.json` 尚需核对生成脚本、更新前后坐标和阶段混杂；核对后归停止信号，暂不作为有效停止规则 |
| Bernoulli prefix toy                  | `runs/prefix-ablation-toy-20261126/summary.json` 是局部 logit 梯度的玩具验证；应进入理论说明，不混入真实模型干预效果                                                 |
| parent480 回升与逐 outer 有符号汇总   | `runs/reuse-compare-20261124/analysis/parent480-initial-rebound.json` 与 `latest-signed-outer-summary.json` 待核对是否为已有趋势的重复截面；有独立信息再补刷新报告   |

修复后的 Power25 逐 prefix 分布、JustRL 前缀一致长度和测速结果已有各自正文，保持链接归属，不在此复制。cap1024／fixed64 的重跑与部分 checkpoint 评测，需通过完成验收后再补正式结论；运行状态不由历史图推断。
