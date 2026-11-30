# Training response cap：1024 与 7168 的效果和成本

在相同 480 次更新下，cap1024 的固定双 bank RKL 略差，但训练循环快 38.5%。缩短响应让 initial bank 后期最低点稍晚，并未改善 teacher bank 后期最低点位置或回吐。因此它是较便宜的预算选项，尚不能替代长回答作为最终质量配置；这里的“质量”指保存状态上的条件 RKL，生成准确率尚未完成，不能据此断言数学解题能力下降。

## 实际条件与可比范围

两组均为 Qwen3-1.7B←Qwen3-4B-Instruct-2507，unweighted full-vocab RKL、batch64、reuse16、30 outer／480 次真实 AdamW 更新、LR1e-6、seed42，从初始学生新建 optimizer，每 outer 重新 rollout。对照使用原 cap7168，实验使用已完成的 cap1024 retry2；固定 64 题实验不纳入本次结果。

逐项比较 resolved config：科学参数差异为`data.max_response_length`与`rollout.response_length`的 7168→1024。cap1024 另增加 teacher/student action trace 和 PrefixStoppingReadout；运行路径与缓存路径也不同。两次运行跨代码修复，特别是 CPU 初始化 RoPE 缓存修复，不能把全部差异归因于 cap；两组 inner0 RKL 也有小幅差异。相关边界见[执行一致性审计](../../../infra/numerics/train-inference/README.md#cpu-初始化与-rope-缓存生命周期)。这是一对历史运行比较，不是相同代码下的严格单因素、多 seed 实验。

评估 bootstrap 和 contract SHA256 相同，compact panel 文件字节不同，但 bank 题目 ID 列表一致。两组各 481 个状态均有 initial256＋teacher64 有效行、无缺测，480 次更新无 loss／梯度非有限标记。相同题目并不意味着两组使用相同训练轨迹；学生参数与采样会逐步分岔。

## 最终效果与随预算变化

![更新数与循环耗时下的双 bank RKL](figures/effect.png)

上排比较相同应用更新数，下排比较每个完整 outer 后的累计训练循环时间。时间轴包含当前每 inner 固定 bank 读出，排除初始化，不能解释为纯训练算力。图中各 bank 独立，不把 initial 和 teacher 的绝对 RKL 相互比较。

| Bank    | cap7168 末点 | cap1024 末点 | 1024 相对 7168 | 全程降幅：7168／1024 | 最优更新：7168／1024 |
| ------- | -----------: | -----------: | -------------: | -------------------: | -------------------: |
| Initial |     0.255826 |     0.263037 |         +2.82% |     -34.06%／-32.21% |             476／476 |
| Teacher |     0.287593 |     0.296549 |         +3.11% |     -29.07%／-26.83% |             444／302 |

长 cap 的两个末点都更低。cap1024 的 teacher 最优点提前到 update302，最终又回吐，说明不能只看最终 training loss 判断固定 bank 是否继续改善。最优更新是全路径事后选择，不是已经验证的早停策略。

## 每个 outer 到最低点需要多少步

![逐 outer 最低点位置](figures/minimum-position.png)

每个 outer 包含 inner0..16 共 17 个状态，取 RKL 最低的最早 inner；纵轴是更新次数，不是最低 RKL 值。实线为后向 10 个 outer 均值。最低点在 16 表示观测窗口内端点最好，不证明 16 以后的最优位置；0 表示本批更新未超过起点。

| Bank／cap     | 全部 30 批平均 inner | 前 10 批→后 10 批 | 最低点在 0／16 的批数 | 整批净变差批数 | 平均终点回吐 |
| ------------- | -------------------: | ----------------: | --------------------: | -------------: | -----------: |
| Initial／7168 |                12.50 |          14.6→9.8 |                  0／7 |          5／30 |       0.151% |
| Initial／1024 |                13.03 |         14.3→11.8 |                  0／6 |          3／30 |       0.163% |
| Teacher／7168 |                 9.93 |          10.4→8.7 |                  6／7 |         12／30 |       0.443% |
| Teacher／1024 |                 9.83 |          10.9→8.7 |                  5／9 |         10／30 |       0.653% |

initial 后期平均最低点由 9.8 推迟到 11.8，整批净变差从 5 批减少到 3 批；但平均回吐没有下降，且末点仍不如长 cap。teacher 后 10 批都是 8.7，短 cap 平均回吐反而更大（0.653% 对 0.443%）。这些批内统计不支持“短回答使 teacher 更 on-policy”这一概括；ESS 未记录，不能拿覆盖率或最低点替代 on-policy 指标。

## 训练时间、生成量与内存

![循环时间、回答长度与嵌套计时](figures/cost.png)

| 量                         |    cap7168 |    cap1024 | 1024 变化 |
| -------------------------- | ---------: | ---------: | --------: |
| 30 个 outer 循环总分钟     |     161.46 |      99.34 |    -38.5% |
| Actor 嵌套计时分钟         |     112.20 |      90.48 |    -19.4% |
| Rollout pipeline 分钟      |      44.97 |       5.10 |    -88.6% |
| 固定 bank 评估嵌套计时分钟 |      63.39 |      63.14 |     -0.4% |
| 平均新响应 token           |    4739.47 |     988.69 |    -79.1% |
| 新生成 response token 总量 | 9099777.00 | 1898293.00 |    -79.1% |
| Actor 分配内存峰值 GiB     |      12.25 |       8.80 |    -28.1% |

计时为日志中 30 个 outer 的总和。`update_actor`包住逐 inner optimizer RPC 和固定 bank callback，所以包含评估，不是纯反向更新时间；`evaluation`也嵌套在循环内，不能把表中各项加成总耗时。rollout pipeline 从 45.0 分钟降至 5.1 分钟是最大的直接节省，固定 bank 评估仍约 63 分钟，形成短 cap 成本下限。较短响应只使 actor 包围计时下降 19.4%，不等于计算 token 减少多少就能同比提速。

同机队列从 job started 至 trainer exit 的墙钟分别约 176.0 分钟和 114.5 分钟，包含启动、加载、编译与训练收尾，未包含 guardian 回收；只计这两次成功运行，不包含此前失败重试成本。循环计时约为墙钟的 91.8% 与 86.8%。因此报告两种口径：循环加速约 1.63 倍，成功 job 墙钟加速约 1.54 倍。

平均新回答长度从 4739 降至 989，token 量减少 79.1%，而非上限缩短 85.7% 就会实际减少 85.7%。cap1024 大量回答达到 1024，学习到的是长解答的前段；长 cap 保留更多后段状态。图和日志支持“成本下降、末点 RKL 略差”的观察，不能单独证明差异来自缺少后段推理：轨迹分岔、数值修复、诊断开销均未控制。

## 下一步与复算

优先用同一修复后代码补 cap7168 对照，保留相同诊断开关、题序、seed 和评估 bank；再比较相同更新、相同新生成 token 和相同墙钟三种预算。若继续测 cap，可加入 2048／4096，先判断收益是否集中在 1024 之后。生成准确率沿原协议 MATH500×4、AMC23×16、AIME24×16 汇总完成结果后再补，当前不将部分评测当作末点准确率。

简单脚本留在本报告目录，从仓库根执行：

```bash
.venv-tim/bin/python examples/mirroropd/docs/experiments/reuse-budget/response-cap/analyze.py
```

[完整统计与源日志 SHA256](data/summary.json)包含全部 481 点曲线、30 个最低点位置、配置与评估身份、计时和长度。原始来源为`runs/unweighted-reuse16-480u-20261127-glrm7/unweighted_reuse16`与`runs/qwen-unweighted-reuse16-cap1024-480u-20261128-bsud-quicksilver-glrm-7-retry2/reuse8`。跨方法最低点总览继续由[批内最低点专题](../inner-bank/within-outer/minimum-position/README.md)维护。
