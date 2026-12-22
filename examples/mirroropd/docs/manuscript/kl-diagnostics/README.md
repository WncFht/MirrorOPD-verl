# 双向 KL 与准确率平台的早期稿

[论文目录](../README.md) · [早期英文稿 PDF](opd-plateaus.pdf) · [LaTeX 入口](opd-plateaus.tex) · [参考文献](references.bib) · [实验来源目录](data/studies.csv)

这份早期稿分析解题正确率进入平台后仍在变化的教师信号。跨教师、推理时限与交叉续写的结果见[当前主稿](../transfer-study/README.md)。论文使用 ICML 2026 匿名模板，保留完整附录供修改。数据截止 2026 年 12 月 16 日。

## 论文的三个检验

- **同一道题上，换指标能否改变改善方向**。在 Qwen3-1.7B 学习 Qwen3-4B-Instruct-2507 的 FKL 轨迹上，比较第 176–320 步与 336–640 步。64 道题、两种固定回答、两向 KL 共 256 个均值都下降。570 题 Math3 的严格正确率变化为 −0.46 个百分点，题级 95% 区间为 [−1.25, 0.26]。两类读数都有的 40 题中，7 题提高、18 题下降、15 题持平。单点比较和不同窗口的结果见[敏感性表](data/sensitivity.csv)。
- **换来源是在改善两类前缀，还是把误差从一类转到另一类**。同一第 480 步模型切换到教师采样，80 步后相对同期每步刷新的学生，48/64 题的教师前缀改善且初始学生前缀恶化。切回学生后平均偏移缩小，逐题差异仍存在。[续训分支](data/switch.csv)与[三组师生的六来源矩阵](data/six.csv)分开比较。
- **一次保证改善分布拟合的纠正能否帮助学生完成答案**。交换双方首选词在学生分布中的概率，熵保持不变，两向 KL 严格下降。798 对单词替换续写中，教师首选救回 53 次，也改错 60 次。两种学生的题级区间均包含零。[配对读数](data/swaps.csv)保留严格得分、停止原因和交换前的概率。

最接近的先例是 Li 等关于首选词分歧与单词替换的研究、Hong 等关于更新如何传播到其他前缀的研究，以及 Zhao 等关于 OPD 信号衰减的研究。论文第 6 节对照了这些已知结果。拟议贡献集中在逐题双来源双向 KL 同时改善的实证、同母点切换并切回的响应，以及保持熵的概率交换检验。单次训练、回顾性窗口和少量前缀都限制了可推广性。优先补独立师生对、新题和多种子复现，再检验按续写成功率选位置能否带来真实训练收益。

## 证据与归属

| 用途                     | 归档与复算入口                                                                                                                                                                                                                                                                                                                                              |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 固定前缀、生成评测与交集 | [逐题时间序列](data/long.csv)、[120 个检查点](data/trajectory.csv)、[四项降幅](data/joint.csv)、[准确率配对](data/accuracy.csv)、[同题 FKL](data/matched_fkl.csv)、[同题 RKL](data/matched_rkl.csv)                                                                                                                                                         |
| 续训干预与来源           | [逐题分支](data/branches.csv)、[历史分层权重](data/original_weights.csv)、[六来源风险](data/sources.csv)、[六来源成绩](data/source_tasks.csv)、[R1 协议](../../experiments/rollout-policy/r1-sources.md)、[Qwen 协议](../../experiments/rollout-policy/qwen-sources.md)                                                                                     |
| 词表干预                 | [原始数值](data/actions.csv)、[区间与敏感性](data/swap_summary.csv)、`历史位置筛选和续写` (`ff7b2ecd0:examples/mirroropd/research/studies/coherence_plateau/decision_forks.py`)                                                                                                                                                                             |
| 学习率、长度与任务成绩   | [35 个学习率读数](data/rates.csv)、[学习率原报告](../../experiments/learning-signal/loss-gradient/lr-and-solutions.md)、[92 份同协议 Math5](data/math5.csv)、[题级区间](data/math5_pairs.csv)、[响应长度](../../experiments/reuse-budget/response-cap/README.md)                                                                                            |
| 早期对照和吸收边界       | [38 条早期本地运行记录](data/legacy.csv)、[采样修正](../../experiments/learning-signal/sampled-controls.md)、[更新预算](../../experiments/reuse-budget/budget.md)、[目标形状](../../experiments/learning-signal/weighted-targets.md)、[47 条件](data/repo_clean_47_conditions.csv)、[MiMo 阶段](../../experiments/teacher-transfer/post-training-stages.md) |
| 机制与外推限制           | [平台分析](../../experiments/learning-signal/loss-gradient/plateau-essence.md)、[跨题迁移](../../experiments/teacher-transfer/mechanisms/2026-12-14-OPD平台的跨题迁移与自回归反馈.md)、[批次梯度张成空间](data/historical_span_capture.csv)、[梯度集中度](data/concentration.csv)                                                                           |

[605 份输入文件与 SHA-256](data/inputs.csv)对应重新提取的核心分析。[历史评测目录](data/manifest.csv)包括 1,102 个候选目录，含重复、缺失与旧协议。[训练指标清单](data/metrics.csv)和实验来源目录用于定位证据。目录、文档、训练运行与检查点的计数不能相加。

## 复算与编译

在仓库根目录，用以下命令从已存的逐题 CSV 重算主结果。加上参数 --extract 时会重新读取本机的原始评测文件和已保存的续写对照。需要 NumPy、pandas、orjson，重新提取还需要 PyArrow。无需模型推理。

    OPENBLAS_NUM_THREADS=1 python3 examples/mirroropd/research/studies/coherence_plateau/paired_plateaus.py

`统计脚本` (`ff7b2ecd0:examples/mirroropd/research/studies/coherence_plateau/paired_plateaus.py`) 按题重抽 10,000 次，种子为 20261216。`绘图脚本` (`ff7b2ecd0:examples/mirroropd/research/studies/coherence_plateau/plateau_panels.py`) 依赖 Matplotlib 与 figure-viz 的 fvstyle。下列第二条命令在本工作区从仓库根目录执行，使用本地排版工具。

    export PYTHONPATH=../dotfiles/.agents/skills/figure-viz/assets/mpl
    MPLBACKEND=Agg python3 examples/mirroropd/research/studies/coherence_plateau/plateau_panels.py

在 kl-diagnostics 目录用 Tectonic 或支持 BibTeX 的标准 LaTeX 工具编译。三幅图已有矢量文件，编译不依赖训练目录。

    tectonic --reruns 2 opd-plateaus.tex

## 数据字段

长程表以 arm、u、q 表示训练目标、更新数和表内问题编号。ri、rt、fi、ft 的首字母表示逆向或前向 KL，第二个字母表示初始学生或教师前缀。长程表中 raw、s8、s24 为题内比例，时间轨迹汇总表为百分数，差值表用百分点。长程表的空值表示该题没有对应评测。分支表与长程表的整数题号分别编码，不用它们跨表连接。

四项降幅取旧值减新值。分支比较取新分支风险减同期当前学生风险。词表干预的 strict 是两条强制续写的严格得分差，weighted 还乘以被交换的概率差。学习率表的 c8 允许对截断文本重新判题，和严格自然结束指标 s8 含义不同。
