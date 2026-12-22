# Prefix 权重变换：ESS 与绝对尺度

本页比较原 inner-bank outer31–33 的离线权重变换；与 [TIM 重训练诊断](../../../../../infra/numerics/train-inference/README.md)是不同批次。每批只观测 inner 0/1/2/4/8/12/16，同一 prefix 处各方法使用相同存活轨迹。

behavior 分母来自真实 vLLM 生成概率，包含同权重执行差异；anchor 分母来自保存的 FSDP inner0 概率，主要观察更新变化。anchor inner0 使用同一数组，恒为 1，不代表通过独立重复评分。

记 $z_h=\log W_h$ 为前 $h$ 个动作的 log-ratio 总和，当前位置动作不进入历史乘积。

| 曲线        | 实际权重                  | 解释                                         |
| ----------- | ------------------------- | -------------------------------------------- |
| Raw IS      | $e^{z_h}$                 | 原始 prefix ratio                            |
| Geometric   | $\min(e^{z_h/h},4)$       | 几何平均加上界，未包含 REVO 的其他优先级机制 |
| VESPO (2,3) | $\exp[2z_h+3(1-e^{z_h})]$ | 正 advantage 分支参数，单独作用于全部轨迹    |
| VESPO (3,2) | $\exp[3z_h+2(1-e^{z_h})]$ | 负 advantage 分支参数，单独作用于全部轨迹    |

这是将序列权重核移用于固定 prefix 的诊断，没有按真实 advantage 正负号混合，也未运行相应训练。**有偏变换提高 ESS，不等于完成精确校正。**

## 权重集中与绝对尺度

![behavior ESS](weight-comparison-ess-behavior.png)

![anchor ESS](weight-comparison-ess-anchor.png)

ESS 只描述相对集中程度，对整体缩放不敏感。所有权重同时很小也可能有较高 ESS，实际梯度却接近消失，因此还要看绝对尺度。以下尺度图使用原始变换值，没有归一化到均值 1。

![behavior 权重尺度](weight-comparison-scale-behavior.png)

![anchor 权重尺度](weight-comparison-scale-anchor.png)

outer31 的 4096-prefix anchor ESS，在 inner1/8/16 分别为 16.05%/2.65%/2.44%；behavior inner0 已为 6.48%。inner0 权重上截到 2 可把 ESS 提高到 29.51%，但截去了 89.49% 的原始权重质量；inner8 三批的 behavior 权重又已全部小于 1，仅限制上界没有效果。

因此应同时观察同权重执行差异、更新漂移、权重集中和绝对尺度。先对齐 forward、比较更频繁刷新历史，再决定是否采用有偏变换。

逐节点结果见 [原始 prefix 统计](summary.json)与[变换对照表](weight-comparison.csv)。复算入口为 `execution_consistency` (`ff7b2ecd0:examples/mirroropd/research/studies/diagnostics/execution_consistency/README.md`) 的 `weights` 命令，传入 `--prefix-data` 指向原 inner-bank 的 `probe-data`；图和 CSV 写入指定 `--output`。
