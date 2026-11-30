# 已被续训设计替代的 from0 全量面板计划

本页保存原 F16/F8/F2/Online 各 800 更新的设计与预算推导；它不是已完成实验，也不是当前队列。后续实际采用共同 update480 的续训设计，见[固定刷新对照与动态方案](../rollout-refresh/README.md)。以下预算和推荐语句均属于当时计划，不作为当前默认设置。

### 历史计划：从初始化开始的全量面板对照

- 从同一初始 student 开始，沿用上述模型、训练池、采样顺序与 seed、batch、生成、目标和 optimizer 参数。所有新组使用同一已验证的 TIM 对齐执行路径；推荐同型号 8GPU 顺序运行，具体并行与微批参数在 resolved config 中冻结。历史 4GPU 结果保留为参考。
- prompt 池跨 outer 使用 `shuffle=true, seed=42`，每个数据 epoch 结束后重新洗牌；已形成的 batch 在 actor 内使用 `shuffle=false`。四组共用同一采样策略和 seed。执行采用已验证的生产对齐路径：vLLM 0.28、`forward_implementation=vllm_aligned`，并冻结 resolved config 与源码快照；已完成的 50-outer aligned run 使用此配置。
- 新组包含 F16、F8、F2、Online1。同路径 F16 可把刷新频率与执行升级的影响分开；若只新增后三组，与旧 F16 的比较同时包含 TIM 执行变化。
- 每次成功 optimizer 更新后测固定 heldout 双 bank，update0 先测一次；不测 Code 或 IF。Math 面板建议包含完整 MATH-500 500 题、AMC23 40 题、AIME24/25/26 各 30 题及 DAPO 256 题，去重前最多 886 题。所有组共用同一题目和 initial-student/teacher 冻结回答；每个 inner 重算当前学生相对教师的 full-vocab RKL。按来源报告 question-mean、token-mean、median、p90、有效题数与 token 数；总体同时报告按题加权均值和来源宏平均。Online 每批只有一个 inner，也在每次更新后评估。
- 题目准备时规范化题面并移除共同答案格式后缀，先对 train/heldout 去重，再对各 heldout 来源全局去重。完全相同的题在总体均值中只计一次，来源标签保留作分组诊断；只自动合并规范化后完全相同的题，不因文本相似而合并不同数学题。记录去重前后各来源数量、排除数量及 train/heldout 零交集审计。
- 每 inner 评估沿用 fixed16 inner-bank 的更新后边界，并接入当前 aligned 路径；不能只设置 outer-level validation。若最终仍有 886 题，每个状态最多需重算 1,772 条轨迹；相对旧 576 条 bank 为 3.08 倍。四组各 800 更新、包含 update0 时共 3,204 个评估状态，约为旧实验全程 1,281 个状态评估量的 7.7 倍。逐 inner RKL 属于实验预算，启动前用完整 bank 计时并据此安排运行时长，不降低评估频率。
- 固定 bank 的 token 始终不变；每步不重新生成 heldout 答案。训练 RKL 明确标记更新前读数，heldout 标记更新后读数。可另列低频动态生成成绩，但不替代逐 inner 固定 bank 评估。
- 不启用基于 heldout 的早停、选 inner 或回滚；本轮只改变 reuse。训练 RKL、梯度范数、成功更新数，以及 TIM、token/prefix ESS 诊断的测量频率另行冻结；不把 ESS 作为停止条件。

Heldout 回答 bank 在新 aligned 路径下统一生成并冻结，四组共用。训练题与 heldout 题先做规范化去重审计，确认无交集后再启动。

### 历史预算推导（800 更新计划已由续训设计替代）

训练池有 16,954 行、16,952 个唯一题目。配置使用 batch64 和 `drop_last=true`，每个数据 epoch 因而有 264 个完整 rollout batch，约覆盖整个题池一次；之后 dataloader 才重新洗牌并进入下一 epoch。不重复访问 prompt 的上限约为 264 个 outer。固定 reuse 改变每个 outer 的更新数，不改变题目池能支持的 outer 数。

主比较建议用 800 次成功更新，对齐 50-outer 主训练；这样每组都有 update0–800 的 801 个 heldout 状态：

| 组      | 每批 reuse | Rollout 批数 | 新生成回答数 | Optimizer 更新数 |
| ------- | ---------: | -----------: | -----------: | ---------------: |
| F16     |         16 |           50 |        3,200 |              800 |
| F8      |          8 |          100 |        6,400 |              800 |
| F2      |          2 |          400 |       25,600 |              800 |
| Online1 |          1 |          800 |       51,200 |              800 |

在 800 次更新时，F16/F8/F2/Online 分别访问题池约 0.19/0.38/1.52/3.03 遍。F2 和 Online 会跨 epoch 重访题目，但每次访问都由当时学生重新生成回答，所以是重复 prompt、不同时间点的新轨迹，不是重复训练同一条回答。若完全不重复 prompt，各组最多 264 个 outer，对应 F16/F8/F2/Online 分别 4,224/2,112/528/264 次更新；因此无法同时对齐更新数。

旧逐 inner fixed16 的 1,280 更新预算可作为扩展预算，对应 80/160/640/1,280 个 rollout batch，即约 0.30/0.61/2.42/4.85 遍题池。它可以运行，但 F2/Online 会多轮重访 prompt。主比较先用 800 更新，避免首次对照混入更长训练；如需与旧 fixed16 终点逐点核对，再增加 1,280 更新扩展组。

这项比较同时改变刷新状态与题目访问频率，是整体训练策略差异；若要单独归因到回答刷新并排除 prompt 重访，需要额外采用匹配 prompt 序列的分支设计。新回答数不等于独立样本数。主图同时展示 RKL 对成功更新、累计新回答、生成 token 和训练 GPU-hours 的曲线，区分 rollout、teacher scoring、更新、同步与公共评估时间，并报告包含评估的总墙钟。相同 outer 数不是相同训练预算；Online 的 outer31 也不能直接对比 F16 的 outer31。

历史逐 inner 评估占 outer 计时约 69.1%；旧 4GPU 全程 outer 计时合计约 11.55 小时。这仅帮助识别评估开销，不是当前 8GPU 速度预测。正式运行前先测去重后的完整 Math bank 一次评分和短训练耗时，再估计四组总成本，不通过减少逐 inner 评估来省时间。

保存建议为每 160 次成功更新提交一次 model、optimizer、RNG 与 sampler 恢复状态，滚动保留最近 2 份，最终 1280 单独保留；不保留每 inner 权重，不额外重复导出每个 HF 副本。逐 inner 标量持久保留，逐题读数按 update0 及每 160 步保留。

SwanLab 沿用 MirrorOPD-verl 项目，各组独立 run 并共享比较组标识；横轴显式使用成功 optimizer update，另记 outer/inner/reuse，避免旧日志外层 step 是 outer、内层 step 是 update 的混合语义。记录上述分 bank/来源 RKL 及 coverage、training RKL、资源与时间账，保留本地 JSONL 以便复算和上传恢复。

推荐主设置固定为 800 次成功更新；若更看重与旧 fixed16 逐 inner 实验对齐，再选 1,280 次。确定后各组统一更新终点，并记录题目访问遍数与每个 epoch 的 prompt 覆盖。

