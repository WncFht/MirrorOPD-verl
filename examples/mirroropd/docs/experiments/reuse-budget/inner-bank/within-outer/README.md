# 同一批 rollout 内的收益变化

先读[完整 1280 更新趋势](trends.md)，再看[跨实验最低点位置](minimum-position/README.md)。前者解释同一历史训练后期的收益回吐，后者比较多个模型对／方法的最低点位置。

- [回升分布](census.md)：冻结于 560 更新，包含其他 bank 与 training loss 相关统计；简单分析脚本与快照在`census/`。
- [同权重局部分析](plateau.md)：冻结于 528 更新，只取 20 个平台 outer；脚本与产物在`plateau/`。
- `trend-analysis/`只保留完整历史趋势的图、CSV、统计和审计，不再混入 ESS 预测产物。

三份历史分析不是独立 seed。各窗口保留原样，跨实验总览只由最低点位置页维护。单批 reuse128 的长窗口与实际刷新比较见[rollout 刷新](../rollout-refresh/README.md)。
