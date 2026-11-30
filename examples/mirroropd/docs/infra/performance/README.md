# 工程性能与资源测量

相同目标与工作量下比较执行成本，区分固定前缀算子测量、自然生成完整批和整轮训练；周期 GPU 观测不替代连续 trace。

- [Prefix 与 GPU 执行实验导航](prefix-execution.md)：原生 bubble、放置、cache、hidden/IPC、pooling、交接、训练 smoke 和任务评测的证据归属；代码与未来接入边界分别链接到 architecture 与提案。

- [Token fusion 热点与并发](inference/2026-11-01-Token融合热点与并发测量.md)：固定热点、完整自然生成、TP 拓扑和训练驻留边界。
- [Full-vocab 性能专题](full-vocab/README.md)。
- [E55–E57 长程耗时诊断](full-vocab/2026-10-31-MDPO长程训练与验证耗时诊断.md)：完整验证预算、actor 慢路径与证据边界。
- [生成重复检测与提前停止](../rollout/repetition-detection.md)：16–128/8、训练与验证独立开关、停止语义和四卡接入验收；实验依据见[参数回放与误停分析](inference/2026-10-30-重复停止参数回放与误停分析.md)，后续方案见[实现调研](inference/2026-10-30-验证提前停止方案与实现调研.md)。
- [Sampled/full公平性能方案](sampled-full/README.md)。
- [Power25/reuse16 的 16K 与 96K token budget 测速](token-budget/README.md)：逐卡 microbatch 核验、预热后首 update/后续 update、完整 rollout 长尾与阶段耗时。
- [学生推理参数实测](2026-10-27-学生模型推理性能与参数选择.md)。
- [MiMo 原生评估调度](inference/validation-resources.md#native-scheduler)：跨 benchmark 请求池、独立判分与同参数 GPU 对照。
- [离线 checkpoint 评测性能](checkpoint-evaluation/README.md)：主线离线引擎、CUDA Graph、生成与判分分离，以及 GPU 吞吐和 kernel 热点对照。
- [Qwen 完整验证资源](inference/validation-resources.md#observed)与[并发估计](inference/validation-resources.md#estimated)。
- [训练与验证测量](2026-10-22-训练与验证性能实测.md)。

Reuse 和 response cap 如何改变学习效果与预算，归[预算研究](../../experiments/reuse-budget/README.md)。

[模型验证资源与并发标定](inference/validation-resources.md#calibration)保存历史 A–F 的接口独立测量，按冻结条件解释。

[全层谱计算加速调研](spectral/2026-11-12-全层谱计算加速调研.md)核查 GPU FP64 solver、分解需求裁剪、跨阶段复用及 ISO／SPACE／Pion 实现。

[固定谱优化器加速](spectral/固定谱优化器加速.md)：FP64 Newton 极分解、18 种真实形状、完整优化器与 DAPO 两步低精度读出。
