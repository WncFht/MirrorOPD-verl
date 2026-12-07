# Agent Notes

只记录现有代码、测试和文档不能充分表达的长期理由、真实备选与代价。机械格式修改不新建记录，不复制来源项目的已完成过程记录。

生命周期与格式见[记录规范](../references/decision-notes.md)，按需使用[维护决策技能](../skills/maintain-decision-notes/SKILL.md)。当前未建立封存项，不创建空哈希清单。`make docs-check` 检查结构；提交检查还会对照本地 HEAD 已封存内容，不能通过修改正文和清单一起绕过。

比较不同 IS 方案对 held-out RKL 的影响，见 [Prefix 加权统一接入提案](proposed/architecture/2026-11-20-Prefix加权统一接入.md)：区分 behavior 与 anchor，复用现有逐行加权和 inner 更新循环。

将研究版数值对齐接入正式 FSDP/vLLM，见 [TIM 执行一致性生产接入](proposed/architecture/2026-11-22-TIM执行一致性生产接入.md)：保留目标与同步链，处理模型安装、共享教师和真实生成闭环。

按 signal 分段停止及请求/KV/GPU 所有权的选择，见 [Signal 停止与 Chunk 资源边界](proposed/architecture/2026-11-29-Signal停止与Chunk资源边界.md)：公共配对统计已实现，在线 continuation 和八卡吞吐仍待验收。

主线与 benchmark 的职责收敛、无兼容迁移及分阶段验收，见 [主线与 Benchmark 无兼容重构](proposed/architecture/2026-11-30-主线与Benchmark无兼容重构.md)：复用已有计算、产物和生命周期，本提案待 review，尚未实施。

将任意位置监督选择接入现有 full-vocab 栈，见[梯度效用 TokenMask 提案](proposed/architecture/2026-12-02-梯度效用TokenMask.md)：先校准 compact 输出头特征，再验收非连续 loss mask；当前尚未实现。
