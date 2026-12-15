# 学习率 feature geometry 数据

本目录保存固定 S0 sample-0 前缀上的激活几何诊断。每个 Math5 任务最多取 30 道题，取回答前 15 个 token 和前置位置组成 16 个位置，按层记录题目激活 Gram 结构、线性 CKA、有效秩、stable rank、top-8 方差占比和 rank 16/32/64 主角。

| 文件 | 内容 |
| --- | --- |
| wide-activation-summary.csv | 聚合输入，按模型和层保存全部几何行 |
| fkl*u160.csv, rkl*u160.csv | 每个 checkpoint 的宽面板结果 |
| qwen-*.csv | 旧版五任务前缀面板的逐层结果 |
| ../figures/lr-u160-feature-geometry-20261215.png | 可视化输出 |

宽面板固定了输入和前缀，不能测 checkpoint 自己的 on-policy visitation。它说明表示怎样变化，不能单独证明形成了有用特征。训练只有一个种子，样本量也小于正式任务评测。
