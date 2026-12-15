# LR 探针准确率复算数据

这些聚合结果来自完整 canonical 评测输出。正式 `scores.jsonl` 文件及模型 checkpoint 留在工作区外部模型目录中，配对 JSON 记录输入目录、问题/模型身份和评分文件 SHA-256。重新分析需保证引用的运行目录仍可访问。

- `rkl-2e-6-u32-all-summary.json` 为 u32 的 Math5+OOD3 八项任务汇总。
- `rkl-2e-6-u80-math5-n32-summary.json` 和 `rkl-3e-6-u80-math5-n32-summary.json` 为两个 LR 的同面板 u80 结果。
- `rkl-2e-6-u80-vs-rkl-3e-6-u80.json` 与 CSV 为同题、同样本 seed 的完整 Math5 配对。
- 另两个配对文件使用已有 `1e-6` RKL u80 数据。可逐题对齐的任务仅 AMC23、AIME24，且仅使用两边共享的前 16 个样本。它们不能代表完整 Math5 或 OOD3。
- `rkl-2e-6-u160-vs-rkl-1e-6-u160-math5.json`、`rkl-3e-6-u160-vs-rkl-1e-6-u160-math5.json` 是 u160 的五任务 Math5 配对；`*-ood3-only.json` 是 LCBv5、GPQA-Diamond、IFEval 的三任务配对。`rkl-2e-6-u160-vs-rkl-3e-6-u160-{math5,ood3}.json` 直接比较两档高学习率。
- `geometry-u160/` 包含 u160 FP32 主权重层级位移、采样块更新谱和固定 S0 Math5 前缀激活 MPA/CKA。它们描述表示变化，不是任务得分的因果估计。
- `lr-u160-accuracy-geometry.spec.json` 及同目录的 CSV 是图 `figures/lr-u160-accuracy-geometry.{png,pdf,svg}` 的可复现输入和聚合数据。

所有配对区间都以题目为单位，在任务内重抽 20,000 次，再等权汇总任务。区间覆盖有限题目抽样误差，不覆盖训练 seed 和方案筛选误差。

u160 的主要点估计为 Math5 `1e-6/2e-6/3e-6 = 48.63/47.51/47.61%`，OOD3 为 `36.52/38.87/39.83%`。相对 `1e-6`，Math5 差分别为 `−1.12pp [−2.54,+0.24]` 和 `−1.02pp [−2.54,+0.47]`，OOD3 差为 `+2.34pp [+0.69,+3.99]` 和 `+3.31pp [+1.64,+4.96]`。这些区间只覆盖题目重抽误差。

`mirroropd_store/analyses/lr-plateau-20261214/rollout-quality/` 中保存了 3e-6 与 2e-6 训练 rollout 的配对质量代理。它覆盖 outer 4–9 的 1,536 个样本，数字 boxed 匹配与长度、停止、重复等字段均按 conservative proxy 计算，不能替代 held-out 任务准确率。
