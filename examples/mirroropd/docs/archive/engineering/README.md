# 工程历史归档（Archive）

本目录集中保存已过时、被新实现替代或属一次性诊断的工程文档（默认不在 [docs/infra/](../../infra/README.md) 展开）。其中保留的旧吞吐、显存与默认值仅按当时源码与环境口径解释，**新实验与新运行请一律以 [docs/infra/](../../infra/README.md) 的当前基线与 [运行指南](../../infra/training/runtime.md) 为准**。

## 归档目录索引

| 目录 | 归档内容 | 当前替代主入口 |
| :--- | :--- | :--- |
| [performance/](performance/) | 2026 年 10–11 月四卡/旧栈性能实测、MFU 口径、EOS 候选与融合验收、Token 融合热点、全层谱调研 | [性能总览](../../infra/performance/README.md) / [operators.md](../../infra/performance/full-vocab/operators.md) / [training.md](../../infra/performance/full-vocab/training.md) |
| [numerics/](numerics/) | 10 月末数值链路审计、早期精度与误差实验、数值修复验收 | [数值实现](../../infra/numerics/README.md) / [优化对照](../../infra/numerics/optimization/README.md) |
| [model-compatibility/](model-compatibility/) | MiMo / Olmo3 / LightR1 阶段链接入验收、早期 OPD 探针、E54 长度膨胀、终止动作对齐诊断 | [模型兼容性](../../infra/model-compatibility/README.md) / [动作空间](../../infra/model-compatibility/action-space.md) |
| [evaluation/](evaluation/) | 早期四域评估接入设计、配置/存储草案、分阶段验收快照及 LCB 故障隔离设计稿 | [评估总览](../../infra/evaluation/README.md) / [LCB 使用与验收](../../infra/evaluation/lcb/2026-10-22-隔离判分器使用与验收.md) |
| [rollout-fusion/](rollout-fusion/) | 2026-10-28 至 10-31 的 Rollout 双融合架构方案与实施计划 | [Rollout 总览](../../infra/rollout/README.md) |
