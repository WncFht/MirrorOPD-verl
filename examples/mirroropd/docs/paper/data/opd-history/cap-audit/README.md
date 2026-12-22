# 评测预算复核的数据与复现方法

[研究结论和文献核查](../../../cap-audit/README.md) · [训练来源与预算论文](../../../02-budget/README.md) · [实验索引](../../../README.md)

这是一份固定的 2026-12-16 本地档案快照。原始回答和历史运行均未改动。使用 CSV 时按 `key` 连接；路径相对包含 `MirrorOPD-verl`、`mirroropd_store` 和 `wandb-logs` 的工作区。空白表示没有该指标或样本数不够，不能用零替代。

## 查数据

| 文件 | 行数 | 读法 |
| --- | ---: | --- |
| [manifest.csv](manifest.csv) | 1,102 | 每目录一行。先筛 `scope=archive`、`status=checked`，如需按数值记录合并再筛 `same_rows_as` 为空。row 指纹不含生成文本 |
| [tasks.csv](tasks.csv) | 3,730 | 各任务题数、题内采样范围、已知 cap、协议摘要、最大观测长度、原始均分与异常得分 |
| [task_curves.csv](task_curves.csv) | 53,432 | 每个任务各预算的五类结果、平均成本和可估的 pass@4/8/16/32。按 `key,task` 接任务表 |
| [panels.csv](panels.csv) | 19,609 | 任务等权。先看 `tasks` 和 `ends`。`native` 取各任务各自终点，数字行只取各任务都有的截止点。`raw` 与两种 credit 始终来自原始终点 |
| [math5_keys.csv](math5_keys.csv) | 92 | 主分析的来源、评分文件 SHA-256、权重身份和输入题库摘要。混合面板只取五项数学，逐题另核对题号 |
| [math5.csv](math5.csv) | 92 | 主分析每项一行。`s8` 为严格 8K，`late8` 为 8K 后至 24K 正常答对的全题占比，`shared24` 为最多四次合用 24K |
| [math5_pairs.csv](math5_pairs.csv) | 622 | A 减 B，`lo/hi` 逐点区间，`curve_lo/hi` 对同一对照的截止点校正，`family_lo/hi` 对该对照的所有输出指标校正 |
| [historical.csv](historical.csv) 与 [historical_pairs.csv](historical_pairs.csv) | 60 / 560 | 六来源、训练阶段和硬软前缀对照，含逐点及同时区间 |
| [aime_pairs.csv](aime_pairs.csv) | 90 | AIME 三年内 6 对模型，3 个预算与 5 个 k。family 区间在每对内联合校正 |
| [mimo_pairs.csv](mimo_pairs.csv) | 100 | E91/E93 同题端点减初始，按面板和单项拆分。native 是各任务严格原生截止 |
| [early.csv](early.csv) 与 [early_tasks.csv](early_tasks.csv) | 38 / 112 | 早期登记与逐任务末次读数。后者保留来源的 0–1 概率、原字段名和已有区间 |
| [queue.csv](queue.csv) 与 [store.csv](store.csv) | 151 / 122 | 主评测目录和模型归档的路径覆盖。`no-results` 只描述当前路径，`outside-snapshot` 表示未进逐题清单 |
| [configurations.csv](configurations.csv) | 690 | 644 份配置按输出路径连接到 533 个通过、3 个不齐、27 个无分和 81 个未关联引用。另有 46 个列表文件。未关联不等于试验丢失 |

图 1 有 [PNG](paired.png) 和 [PDF](paired.pdf)，图 2 有 [PNG](longitudinal.png) 和 [PDF](longitudinal.pdf)。复算脚本按保存的逐题分数统计，没有对截断前缀重新执行判题。

## 字段与分母

- `checked` 需要完成标志、各任务历史均分核对和可用校验无异常。`no-marker` 能核对分数但缺完成标志。`observed` 缺完整核对依据。`inconsistent` 包括未齐、题内不等样本和原始生成未配对。`score-only` 缺逐答长度或终止。`no-score` 缺可用评分。后两者没有曲线。局部记录仍可能出现在曲线表，只作缺口诊断。
- `tokens_checked` 核验内嵌或配对的 token 序列长度；`raw` 在清单中是可读生成行数，在结果表是历史准确率。记录指纹按数据集、题、样本编号、长度、终止、评分排序计算。`same_rows_as` 用于去除镜像的重复计数，不声称模型文件相同。
- `correct/wrong/live/length/repeat` 分别为正常答对、正常未得分、仍在生成、已触顶和重复终止，总和为 100%。`tokens` 为平均 $\min(L,c)$。原生端点 `correct + length_credit + repeat_credit = raw`。均按每题、每任务依次等权。除 token 数、样本量、摘要和另有标注的早期表外，分数使用百分数，差值使用百分点。
- `cap` 来自协议、旧完结记录、E39 和六来源的历史设置，或 E54 的分组字段。缺失时保留为空，网格止于最早观察到的 length 事件或最大观测长度，另留观测端点。不能把这种支持范围当成实验配置。E54 使用同一请求的不同截断记录。E39 的 `@u` 后缀沿用原始 step，此处是验证 outer。六来源的 `020` 为 DAPO-heldout，`040` 为 Math5。`fkl-960` 和 `rkl-960` 表示 (640,960] 的 20 个点的平均。
- `self12/switch12` 是 12K 仍未结束时由自身或 R 从头重答，全题 24K。`gain_vs_self/gain_vs_switch` 是原策略减重答策略，`switch_cost` 按固定已耗预算与替代回答的实际长度计费。配对区间固定训练结果，10,000 次题级分层 bootstrap，种子 20261216。区间不覆盖跨训练种子、跨所有模型筛选或未观测的额外生成噪声。
- [主脚本](../../../../../research/studies/coherence_plateau/cap_comparisons.py)按无放回排列估计共享成功率。若某题有 $n$ 答，$j$ 次失败后首次成功，则枚举含 $j$ 个失败的集合 $S$ 和一条正确回答 $i$，若 $\sum_{s\in S}L_s+L_i\le B$，权重为 $1/[\binom nj(n-j)]$。对 $j=0,1,2,3$ 求和。每题四答或以上才可用。小例子与全部排列逐预算一致。

## 复算

从 `examples/mirroropd` 运行。需要原始五个数据根目录、Python、NumPy、orjson、PyArrow。图另需 matplotlib 和可导入的 fvstyle。输出写入新目录，避免覆盖档案。采集耗时取决于共享盘。若运行目录在新增数据，清单和计数随之变化，92 份已冻结主表的源文件可用哈希校验。

```bash
work=$(mktemp -d)
src=research/studies/coherence_plateau
export OPENBLAS_NUM_THREADS=1
python "$src/accuracy_archive.py" --jobs 6 --cache "$work/numeric"
python "$src/cap_panels.py" --cache "$work/numeric" --out "$work/results"
python "$src/cap_comparisons.py" --cache "$work/numeric" --out "$work/results" --verify-files
python "$src/cap_inventory.py" --out "$work/results"
PYTHONPATH="$(python ../../../dotfiles/.agents/skills/figure-viz/scripts/fvlocate.py)" MPLBACKEND=Agg python "$src/cap_figures.py" "$work/results"
```

[提取器](../../../../../research/studies/coherence_plateau/accuracy_archive.py)识别 scores、records、scored、E39 压缩记录、旧文本 reward 和 Parquet。[逐任务脚本](../../../../../research/studies/coherence_plateau/cap_panels.py)计算面板并校验恒等式。[配置映射](../../../../../research/studies/coherence_plateau/cap_inventory.py)和[画图脚本](../../../../../research/studies/coherence_plateau/cap_figures.py)独立运行。外部工作区目录和原始逐题文件不随文档复制。
