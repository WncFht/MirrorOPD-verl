# 单批 32 更新的 prefix 权重历史扫描

本页收录此前主要出现在 11 月 27 日周报与 runs 中的短程结果。它比较从 origin0 和公共 checkpoint160 开始、每个方法各自新采一批 64 条响应、固定复用 32 次的训练；起点 160 恢复原 optimizer。不是 30 outer 的长期训练，也不是三组 reuse128 的终点比较。同起点不同方法未保证生成相同回答，因此不是固定轨迹上的完全配对消融。

此扫描早于后来确认的 CPU 初始化 RoPE 缓存修复。其 raw current/behavior比值可能混入起点数值失配，保留历史观察，不能当作修复后机制已被验证的证据。新采样、修复后的逐prefix分布见[Power25 分布专题](../../power25-prefix-distribution/README.md)。

![历史短程扫描的双 bank 轨迹](figures/prefix-sweeps.png)

图复制自已保存分析，不重新拟合或平滑。完整扫描含每起点 9 种方法，正文仅摘录五种；其他 power 与 rational 参数保留于完整 JSON。以下为 inner32 相对各自 inner0 的固定 bank RKL 变化，负值表示下降：

| 起点 | 方法      | Initial 终点变化 | Teacher 终点变化 |
| ---- | --------- | ---------------: | ---------------: |
| 0    | long      |         -14.486% |          -2.456% |
| 0    | exact     |         -15.082% |         -16.379% |
| 0    | geometric |         -15.558% |          -3.372% |
| 0    | power25   |         -16.230% |         -14.777% |
| 0    | rational3 |         -15.560% |         -15.660% |
| 160  | long      |          +0.003% |          -1.104% |
| 160  | exact     |          -0.195% |          -2.999% |
| 160  | geometric |          +0.418% |          +0.583% |
| 160  | power25   |          -1.819% |          -4.100% |
| 160  | rational3 |          -1.899% |          -3.868% |

origin160 中，Power25 与 Rational3 在这批数据上的双 bank 末点都比无校正和 geometric 更好；origin0 没有双 bank 一致的唯一赢家。该表只说明历史单批表现，尚未比较相同 GPU 时间下的长期效果，也没有生成准确率支持。

完整数值见[18 组摘要](data/prefix-sweeps-summary.json)，文件身份见[来源 SHA256](data/prefix-sweeps-provenance.json)。原始读数来自`runs/reuse-compare-20261124`的`long/exact/geometric/sweep`分支；`分析器` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/analyze_prefix_sweeps.py`) 复用权重核与多方法统计，继续留在 studies。该历史扫描只取 inner0..32；不要用 long 分支完整 128 更新的终点替换本页基线。
