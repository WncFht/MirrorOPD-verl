# Agent Notes

只记录现有代码、测试和文档不能充分表达的长期理由、真实备选与代价。机械格式修改不新建记录，不复制来源项目的已完成过程记录。

生命周期与格式见[记录规范](../references/decision-notes.md)，按需使用[维护决策技能](../skills/maintain-decision-notes/SKILL.md)。当前未建立封存项，不创建空哈希清单。`make docs-check` 检查结构；提交检查还会对照本地 HEAD 已封存内容，不能通过修改正文和清单一起绕过。

## 已实施决策（`implemented/architecture/`）

- 统一训练与只读评估的模型配对合同与概率空间编译，见[训练与评估共用动作空间合同](implemented/architecture/2026-11-01-训练与评估共用动作空间合同.md)：将 raw head RKL、EOS 合并与 teacher 额外支持显式化，避免静默裁剪词表。
- 统一 full-vocab KL 后端执行计划与公共预计算 VJP，见[KL 后端统一执行与 VJP 重构](implemented/architecture/2026-11-04-KL后端统一执行与VJP重构.md)：解耦数学公式、分布空间、轨迹信用与梯度存储，同步迁移活动消费者。
- 全仓四层单向依赖架构与七波次无兼容重构总纲，见[全仓非主线代码无兼容重构方案](implemented/architecture/2026-12-22-全仓非主线代码无兼容重构方案.md)：统一 `paths.py`、`assets/`、`launchers/`、`research/`、`benchmarks/` 与 `tests/examples/` 边界并退役旧历史域至 `ff7b2ecd0`。
- Research 底座与原生算子引擎无兼容重构细则，见[Research 底层与原生算子无兼容重构](implemented/architecture/2026-12-22-Research底层与原生算子无兼容重构.md)：零改动复用 `verl/` 主线原语，收敛 `research/backends/{hf,params,vocab,qwen3_jvp,vllm_rollout}.py` 与 `studies/offline_fkl/` 原生算子及 Triton 契约。

## 进行中提案（`proposed/architecture/`）

- 统一验证协调层与不可变任务计划边界，见[统一验证的任务计划与产物边界](proposed/architecture/2026-10-31-统一验证的任务计划与产物边界.md)：复用生成与 FSDP 评分生命周期，基础与短程验收已完成，完整 50 outer 科研运行待闭环。
- Full-vocab 回答级聚合与未来信用分配，见[Full-vocab 聚合与未来信用实现计划](proposed/architecture/2026-11-03-Full-vocab聚合与未来信用实现计划.md)：执行优化已由公共 VJP 决策落地，数学合同与混合精度严格参数门槛记录保留于本文。
- 评估与训练执行分阶段清理，见[评估与训练执行重构计划](proposed/architecture/2026-11-04-评估与训练执行重构计划.md)：A–G 阶段及公共 VJP/engine 拆分已落地，剩余配置、指标与编排精简延续验收条件。
- 比较不同 IS 方案对 held-out RKL 的影响，见[Prefix 加权统一接入提案](proposed/architecture/2026-11-20-Prefix加权统一接入.md)：区分 behavior 与 anchor，复用现有逐行加权和 inner 更新循环，尚未实现。
- 将研究版数值对齐接入正式 FSDP/vLLM，见[TIM 执行一致性生产接入](proposed/architecture/2026-11-22-TIM执行一致性生产接入.md)：保留目标与同步链，处理模型安装、共享教师和真实生成闭环，完整性能对照与服务组合验收待补齐。
- 按 signal 分段停止及请求/KV/GPU 所有权的选择，见[Signal 停止与 Chunk 资源边界](proposed/architecture/2026-11-29-Signal停止与Chunk资源边界.md)：公共配对统计已实现，在线 continuation 和八卡吞吐仍待验收。
- 主线与 benchmark 的职责收敛、无兼容迁移及分阶段验收，见[主线与 Benchmark 无兼容重构](proposed/architecture/2026-11-30-主线与Benchmark无兼容重构.md)：复用已有计算、产物和生命周期，在线多 outer 与动态停止闭环仍受独立验收门控。
- 将任意位置监督选择接入现有 full-vocab 栈，见[梯度效用 TokenMask 提案](proposed/architecture/2026-12-02-梯度效用TokenMask.md)：先校准 compact 输出头特征，再验收非连续 loss mask；当前尚未实现。
