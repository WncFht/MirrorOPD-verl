# 结构化证据索引

正文维护结论与适用条件；本目录保存复算用 JSON / CSV；图与 PDF 位于同级 `figures/`。原始日志、checkpoint 和运行配置仍留在 `runs/`，没有随文档整理移动。这里的历史数据不因当前默认配置变化而重写。

| 数据 | 内容 | 生成来源 |
| --- | --- | --- |
| [summary.json](summary.json)、[gap-recovery.json](gap-recovery.json) | JustRL 硬预算设置、准确率、RKL 与恢复量 | `justrl_budget_report.py` |
| [signal-comparison.json](signal-comparison.json)、[signal-topk-comparison.json](signal-topk-comparison.json) | 同轨迹 P/Z/R/KL 与 Top-K 预算匹配 | `prefix_signal_report.py`、`topk_signal_report.py` |
| [qwen-signal-comparison.json](qwen-signal-comparison.json) | Qwen full5 离线信号和分配 | `qwen_signal_summary.py` |
| [individual-r/qwen-r-individual-trends.json](individual-r/qwen-r-individual-trends.json) | 逐轨迹 R 累积趋势 | `signal_path_trends.py` |
| [teacher-excess/teacher-excess-b512-weights.json](teacher-excess/teacher-excess-b512-weights.json)、[teacher-excess/teacher-excess-r-b512-weights.json](teacher-excess/teacher-excess-r-b512-weights.json) | P 与 R 的 B512 离线权重预览，输入不是软权重训练轨迹 | `teacher_excess_weight_report.py --signal p/r` |
| [reweight-outer/heldout.csv](reweight-outer/heldout.csv)、[reweight-outer/sources.json](reweight-outer/sources.json) | 同 pair、同固定 heldout 的 outer 端点及日志 SHA256 | `reweight_outer_report.py` |
| [top16-mechanism.json](top16-mechanism.json) | Top16 正式训练同轨迹 mask、等量固定 cap 诊断、u160 准确率与题目配对 bootstrap 区间 | `top16_mechanism_report.py` |
| [signal-correlations.json](signal-correlations.json) | 同 checkpoint 等 R128/512/1024 总量的截点、保留比例与累计终值相关矩阵；两两 MAE/Jaccard、合并及长度残差诊断 | `signal_correlation_report.py` |
| [entropy-centering.json](entropy-centering.json) | 同完整轨迹减/不减 entropy 的累计成本、B128/512/1024 截点、等量匹配和权重 | `entropy_centering_report.py` |
| [outer-details.json](outer-details.json)、[outer-details-sources.json](outer-details-sources.json) | 逐 outer 生成量、训练量、两种 reduction、计时与原始来源 SHA256 | 历史 inspection-comparison 快照的字段统一；由 `reweight_outer_report.py` 渲染 |

以上脚本均位于 `examples/mirroropd/research/studies/rkl_optimizers/`。报告生成器通过 `prefix_report_paths.evidence_directory` 将正式图目录对应的结构化输出写入本目录；任意外部 CLI 输出目录仍遵循调用者指定路径。

`outer-details.json` 的 reduction 是“参考 RKL − 当前 RKL”，正值表示改善；分别记录固定初始与本 outer inner0，不能混用。`update_actor_including_eval` 已含 `eval_subset`，总时间不再次加 eval。`weight_mass_fraction` 是原始软权重总量占有效 token 数的比例，不是 ESS、硬保留率或实际参数步长；未记录字段使用空值。
