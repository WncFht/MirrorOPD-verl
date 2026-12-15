# 教师迁移与平台机制

[OPD 平台的跨题迁移与自回归反馈](2026-12-14-OPD平台的跨题迁移与自回归反馈.md)汇总 2026-12-14 的文献审阅、历史日志及 checkpoint 复算、Qwen3 特征探针 RoPE 复核和新 CPU 诊断。该研究将准确率、固定前缀拟合、教师局部动作偏好和任务成功参考分开报告。

配对统计摘要及原始文件 SHA-256 清单见[复算汇总](data/2026-12-14/manifest.json)。报告中的图表包括[交叉轨迹效应](figures/2026-12-14/2026-12-14-crossed-rollout-effects.png)、[分支排序](figures/2026-12-14/2026-12-14-sampled-branch-value.png)和[梯度精度敏感性](figures/2026-12-14/2026-12-14-gradient-transfer-precision.png)。

[能力筛选](capability-filter.md)包含固定 prefix、随机映射记忆和截断续写控制。[谱诊断](spectral.md)记录有限梯度空间与参数更新的投影分析。它们测量对象不同，不能把某一项几何统计直接解释成新能力。
