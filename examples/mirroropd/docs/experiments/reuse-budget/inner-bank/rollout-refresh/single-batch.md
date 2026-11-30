# 从三个训练阶段固定一批回答复用 128 次

三组均为 Qwen3-1.7B←Qwen3-4B-Instruct-2507，unweighted full-vocab RKL、batch64、AdamW LR1e-6。起点分别为初始学生、reuse8 主干 update160 和 update480；三组使用同一份 64 题题单，各自从起点模型新采样回答，再固定这批轨迹更新 128 次。起点 0 使用新 AdamW，160 和 480 恢复各自 optimizer；不是三个独立 seed，也不是每步重新 rollout。

此前`runs/reuse-compare-20261124/analysis/reuse-stages/summary.json`只汇总 long0 与 long160。本页直接重新读取三组完整日志，补入 long480：每组 128 次应用更新、129 个固定 bank 状态，所有状态均为 initial256＋teacher64 完整覆盖、RKL 有限。

![三组固定轨迹长复用的双 bank 变化](figures/reuse128.png)

横轴是在同一批回答上已完成的更新数；纵轴相对该批 inner0 的 RKL 变化。每个模型起点和 bank 单独归一，三角标记已观测最低位置。不同面板的纵轴范围独立，不能按斜率视觉大小比较绝对效果。

| 分支    | Initial 终点变化 | 最低 inner | 终点较最低反弹 | Teacher 终点变化 | 最低 inner | 终点较最低反弹 |
| ------- | ---------------: | ---------: | -------------: | ---------------: | ---------: | -------------: |
| long0   |         -21.468% |         96 |        +0.373% |         -10.361% |         83 |        +1.015% |
| long160 |          +2.166% |         13 |        +2.860% |          -1.216% |         15 |        +1.012% |
| long480 |          +4.447% |          8 |        +5.257% |          +3.426% |          9 |        +7.292% |

起点越晚并不保证这批数据越快或越慢用尽；每阶段仅一批轨迹，题单相同但生成回答不同。这里测的是固定回答上的条件风险，不能用这些最低点直接选在线停止位置，也不能把 128 步内的逐步状态当成 128 个独立 batch。

与持续刷新 reuse8 的旧对比保留在原 runs 摘要中；两者生成量、prompt 访问与 rollout 成本不同，本页未将该结果解释为等 GPU 时间下的因果收益。完整固定刷新协议及已完成分支见[刷新专题](README.md)。

简单复算脚本与报告就近维护，从仓库根执行：

```bash
.venv-tim/bin/python examples/mirroropd/docs/experiments/reuse-budget/inner-bank/rollout-refresh/analyze_reuse128.py
```

[逐 bank 完整路径与源日志 SHA256](data/reuse128.json)保存所有图点及统计，原始日志留在`runs/reuse-compare-20261124/long{0,160,480}/metrics.jsonl`。此复算不启动训练或 GPU。
