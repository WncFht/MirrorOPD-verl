# Rollout 历史设计与验收

这些材料按各自代码版本解释，原有字段、计划和资源安排不作为当前启动说明。当前语义、用法及支持范围从[Rollout 入口](../../README.md)进入。

| 材料 | 保留理由 |
| --- | --- |
| [可组合策略原方案](../../../../archive/engineering/rollout-fusion/2026-10-28-可组合Rollout策略架构与实现方案.md) | 原接口设计、融合推导、外部依据与 TRB 候选 |
| [实现细节与原验收计划](../../../../archive/engineering/rollout-fusion/2026-10-28-Rollout双融合实现细节与验收计划.md) | 原数学、失败协议和分层验收要求 |
| [vLLM 原方案](../../../../archive/engineering/rollout-fusion/2026-10-28-vLLM双模型融合重构与优化方案.md) | 原生组合模型、KV、refit 与驻留设计；后续实测已迁出 |
| [实现与验收记录](../../../../archive/engineering/rollout-fusion/2026-10-28-Rollout双融合实现与验收记录.md) | 分版本结果、失败候选与 HF 历史证据 |
| [实施交接说明](../../../../archive/engineering/rollout-fusion/2026-10-28-Rollout双融合实施交接说明.md) | 当时环境与执行命令 |
| [统一接口实施与验收](../../../../archive/engineering/rollout-fusion/2026-10-31-Rollout统一接口实施计划.md) | 已交付重构、CPU/GPU 验收及未重测范围 |
| [旧版本架构走读](../../../../archive/engineering/rollout-fusion/2026-10-31-Rollout架构走读与重构建议.md) | 针对 `9fad6d43` 的问题与取舍，不是当前缺陷清单 |
| [2026-10-31 工作区回执](workspaces-20261031.md) | 旧目录清理、源码封存和冻结执行身份 |
