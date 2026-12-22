# 每个 outer 达到最低 RKL 需要多少次更新

本页统一比较历史 reuse8/16、Qwen3 的 unweighted／Power25／归一化 Power25／Rational3，以及 R1←Polaris／JustRL。横轴是 **outer（从 1 开始）**，纵轴是 **本 outer 内达到最低 RKL 时已完成的 inner 更新数**。前期最低点常靠近 reuse 上限，后期是否提前依赖模型对、训练方法和固定评估 bank。

## 定义与可比范围

对 outer $o$，固定 bank 在第 $k$ 次更新后的 RKL 为 $R_{o,k}$，绘制

$$
k_o^*=\min\operatorname*{arg\,min}_{0\le k\le K}R_{o,k}.
$$

包含更新前的 inner0；相同最低值取最早位置。例如纵轴为 10 表示该 outer 做到第 10 次更新时，达到已观测路径内的最低 RKL。它与最低 RKL 的数值、训练全程历史最低值、首次反弹位置均不同。

只纳入具备全部 $K+1$ 次有限 RKL 读数、且 $K$ 次更新均实际应用的完整 outer。新长训练还要求每次 initial256／teacher64 有效行数完整、无无效行；相邻 outer 共用同一权重边界读数。细点为每个 outer，粗线为过去 10 个完整 outer 的算术均值，不补齐前 9 个点；三角表示最低点在观察上限。上限处最低不能说明窗口外已经没有收益。

历史两组只取 initial Math；现代六组使用各自固定 initial256／teacher64 的 `all/question_mean`（这些长训练 bank 为 Math）。不同模型对的 bank 身份独立，按不同图展示；即使同一模型对，相同更新数也不等于相同轨迹或计算预算。全部为单次运行的事后描述，不能直接作为在线早停的无偏收益估计。

## 历史 reuse16 与 reuse8

![历史训练的最低点位置](figures/historical-minimum-position.png)

两组均为 Qwen3-1.7B←Qwen3-4B-Instruct-2507。历史 reuse16 使用 Math128，覆盖 80 outer／1280 updates；reuse8 接 fork8 使用 Math256，覆盖 80 outer／640 updates。后者的 fork8 是训练续接，不是独立 seed；两组不是受控的 reuse8/16 因果比较。

| 轨迹           | 前 10 outer 平均位置 | 后 10 outer 平均位置 | 最低点在观察上限 |
| -------------- | -------------------: | -------------------: | ---------------: |
| 历史 reuse16   |                 14.9 |                 10.3 |             7/80 |
| reuse8 + fork8 |                  7.9 |                  4.3 |            40/80 |

历史 reuse16 最低点确实逐渐提前，但 reuse8 有一半 outer 在 inner8 仍达到观测最低，无法据此认定 8 已是最优。首次反弹与最低点的区别及原冻结窗口见[回升统计](../census.md)与[完整历史轨迹](../trends.md)。

## Qwen3：四种训练方法

![Qwen 四种方法每 outer 的最低点位置](figures/qwen-minimum-position.png)

四组均为 Qwen3-1.7B←Qwen3-4B-Instruct-2507，从初始学生开始，batch64、reuse16、480 次实际更新／30 outer。使用同一固定 initial256＋teacher64；Power25 的 prefix 权重幂为 0.25，归一化分支额外做全 batch 权重归一化，Rational3 使用饱和权重核。这些是保存的历史运行，不能把后续概率对齐修复回写成当时已生效的受控消融，执行问题见[概率对齐审计](../../../../../infra/numerics/train-inference/README.md)。

| 方法           | Initial 前 10 → 后 10 平均位置 | Teacher 前 10 → 后 10 平均位置 | Initial / Teacher 上限次数（各 30） |
| -------------- | -----------------------------: | -----------------------------: | ----------------------------------: |
| Unweighted     |                     14.6 → 9.8 |                     10.4 → 8.7 |                               7 / 7 |
| Power25        |                     16.0 → 7.4 |                      9.0 → 9.5 |                              13 / 7 |
| 归一化 Power25 |                    15.8 → 10.5 |                     13.0 → 7.5 |                              9 / 11 |
| Rational3      |                     15.0 → 8.1 |                      9.1 → 9.5 |                              8 / 10 |

Initial bank 上，四种方法后期最低点都提前；但 teacher bank 没有一致的下降趋势。Power25 与 Rational3 的 teacher 最低位置前后相近，逐 outer 却经常在 inner0 和 inner16 之间跳变。平均约 9 次不能解释成“每个 outer 都应该做 9 次”，需要同时看原始点和 bank 取舍。

最低点更早只表明在本条路径内，后续更新没有刷新该 bank 的最低值，不意味着其最低值更低，也不保证更高任务准确率。

### 最低 RKL 数值作为补充

以下保留历史最低值的信息，避免与上图的“达到最低点需要的步数”混淆；它不作为主图纵轴。

| 分支           | Initial 最低值（update） | Teacher 最低值（update） | Teacher 最终值 | 最终相对最低反弹 |
| -------------- | -----------------------: | -----------------------: | -------------: | ---------------: |
| Power25        |          0.255466（477） |          0.286092（400） |       0.288448 |          +0.824% |
| 归一化 Power25 |          0.259458（475） |          0.282830（367） |       0.292002 |          +3.242% |

归一化分支 teacher 历史最低较低，但末期反弹更明显，initial 最低也没有优于 Power25。单次运行且完整准确率未测完，尚不能判定哪种方法普遍更好。

## R1：Polaris 与 JustRL

![R1 两种教师下每 outer 的最低点位置](figures/r1-minimum-position.png)

学生均为 DeepSeek-R1-Distill-Qwen-1.5B，教师分别为 Polaris-7B 与 JustRL-DeepSeek-1.5B；两组从初始学生开始，unweighted、batch64、reuse16、480 次实际更新／30 outer。各用自己的 initial256＋teacher64。教师及 bank 不同，这里比较路径形状，不把两个 teacher bank 当成同一测试分布。

| 模型对     | Initial 前 10 → 后 10 平均位置 | Teacher 前 10 → 后 10 平均位置 | Initial / Teacher 上限次数（各 30） |
| ---------- | -----------------------------: | -----------------------------: | ----------------------------------: |
| R1←Polaris |                     11.0 → 8.3 |                     14.9 → 9.0 |                              6 / 18 |
| R1←JustRL  |                    16.0 → 16.0 |                    16.0 → 15.5 |                             30 / 24 |

JustRL 的 initial bank **30/30 outer 最低点都在 inner16**；teacher bank 也有 24/30。观察窗口内尚未出现 Qwen initial 那样明显的最低点提前，不能把 Qwen 后期减少 reuse 的判断直接套到 JustRL。Polaris 后期均值提前，但 teacher 在全程仍有 18/30 落在上限。JustRL 的密度差长度见[师生前缀一致长度](../../../../rollout-policy/prefix-stopping/README.md)。

## 来源、脚本与复算

原统计函数来自 `reuse_feasible.py` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/reuse_feasible.py`)：加载实际更新集合、检查完整 outer、取包含 inner0 的最早 argmin。`reuse_long_curves.py` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/reuse_long_curves.py`) 添加 initial256／teacher64 完整覆盖校验；本页生成器 [plot.py](plot.py)复用这两者，统一输出图、逐 outer CSV、完整路径 JSON 与输入 SHA256。

从仓库根目录运行，只读本地日志，不启动 GPU：

```bash
PYTHONPATH=. .venv-tim/bin/python examples/mirroropd/docs/experiments/reuse-budget/inner-bank/within-outer/minimum-position/plot.py
```

[汇总与来源哈希](data/summary.json)记录各图输入位置、指标、覆盖和统计。历史输入为 `research-evidence/reuse-and-optimizers/fixed16-inner-bank-20261116` 与 `runs/reuse-compare-20261124`；现代六组源日志路径由脚本及汇总精确列出。每个 bank 的 CSV 和完整路径也在 `data/`，PNG/PDF 集中在 `figures/`。

[11 月 27 日周报](../../../../../progress/2026-11-27-reuse-prefix.md)保留当时的冻结图；其 `historical-minimum.png` 来自 `reuse_feasible.py`，`long-minimum.png` 来自 `reuse_long_curves.py`，由 `progress_reuse_report.py`复制。本页负责后续统一重算，冻结周报不随新日志更新。
