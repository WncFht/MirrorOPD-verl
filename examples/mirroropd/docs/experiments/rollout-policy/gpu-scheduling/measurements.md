# 八卡调度：实验、结果与解释

本页保存各实验的条件、图解、负结果和复算入口。每组实验用于区分信号、算子、缓存、放置和交接的收益；当前推荐与未完成问题见[研究总览](../gpu-scheduling.md)。模型、流程和计时口径见[实验协议](methods.md)。

## 阶段时间与 GPU 占用

非零学习率的条件、共同 readout、等 token 对照与训练曲线统一见[前缀预算训练实验](training.md)。本页保留执行和调度证据；LR=0 矩阵不提供学习质量结论。

### 完整矩阵先给出了什么结论

G1、G2 的 decoder 矩阵各完成 30/30 case、364 次实际 LR=0 更新，guardian 回收分别为 21.36、20.60 秒。cap2048 的无停止八卡 labels-only 周期中位数为 26.54、30.57 秒；额外计算 paired statistics 后，G1 的 HF/decoder 为 31.31/30.87 秒，G2 为 34.71/34.64 秒。G2 两次结果范围重叠，不能把 decoder hidden 描述成跨 pair 稳定提速；它的更明确价值是消除第二次 student backbone 并改善 action-logprob 对齐。

G3 同样完成 30/30 case、364 次 LR=0 更新，19.39 秒完成回收。八卡 labels-only/HF/decoder 周期为 31.43/37.83/36.18 秒。其 cap16K 的 B512 截断明显更早：八卡 decoder 只生成完整 cap 的 8.6%、保留 7.2%，收集时间为 43.1%；两卡 decoder 对应为 5.3%、3.9%、15.3%。这里全员忽略 EOS，极大截断比例可能意味着 pair 的 R 尺度不同，并非“质量不损的巨大提速”；它进一步说明统一 B512 不能在未校准质量时当作跨 pair 最优值。

![已完成 pair 的周期与停止成本](../data/gpu-scheduling/decoder-matrix.png)

**读图说明。** 每行一个已完成且已回收的 pair。左图比较 cap2048 的完整实测周期中位数，labels-only 不计算停止信号；右图为 cap16K、B512 相对不停止的收集、生成和 scorer forward 比值，每个长 case 只有一次。数值小于 1 表示该项减少。两种模式或不同放置的 token hash、停止位置可能不同，图是实际执行成本比较，不是固定轨迹因果加速；周期排除生产权重同步，LR=0 不提供学习质量结论。[数据](../data/gpu-scheduling/decoder-matrix.json)包含重复次数和工作量。

G2 的八卡 HF 停止将生成量降至 31.8%，评分量却增至 105.8%；decoder 对应为 36.5% 与 116.3%。两卡 HF 也出现 35.9% 生成量、114.0% 评分量。G1 同类配置没有全部出现反转，因此应测量缓存失效与存活请求，而不是把一个 pair 的评分比例当成通用常数。NVML 低利用率 GPU·s 同时增长，说明总 token、卡活跃度和最长链必须分别报告。

下面是 G1 首轮已完成 case 的执行示例：相同 64×2048 固定生成量、decode Graph。停止列使用 chunk512、B512，这一组预算没有截掉任何轨迹，因而适合观察“添加在线评分要额外付多少成本”。这些 case 只测收集和交接，**不含 actor 更新**；完整 reuse 周期另见后文图 6–8。

![图 2：各调度的阶段时间，G1 首轮固定 2K 工作量](../data/gpu-scheduling/stages-g1.png)

**图 2 说明。** 左面板为无停止、只取得 teacher hidden；右面板为在线 R 评分。横轴计 activation+collection+handoff 秒数，横柱依次分解激活、生成、评分、流水联合窗口、切换/卸载和其他 host 开销。对于 pipeline，请求生成和评分在墙钟上可能重叠，所以用绿色“Pipeline joint”保留联合窗口，不把各请求耗时相加。右列没有绘制 phased，是因为该首轮切片没有同名 case；不表示此方案不可实现。数值是首轮单次示例，不能代替重复对照的最终排名。

顺序执行方案可直接拆成相加的阶段（单位秒）：

| G1 首轮示例           | 激活 | 生成 | 评分 | 切换/卸载 | 其他 |  总计 |
| --------------------- | ---: | ---: | ---: | --------: | ---: | ----: |
| 分阶段，无停止        | 0.40 | 5.47 | 2.70 |      1.74 | 0.05 | 10.36 |
| 共享 round，无停止    | 0.44 | 5.19 | 0.28 |      1.93 | 0.05 |  7.90 |
| 共享 round，B512/c512 | 2.27 | 5.34 | 1.21 |      3.01 | 0.22 | 12.04 |

首个 phased forward 包含冷初始化等待；该表用于解释执行流程，不用 2.70 秒与 0.28 秒推断 teacher 的稳态算子速度。Pipeline 的分段不能照此相加，其联合窗口及各卡指标保存在配套 JSON 中。

![图 3：四个调度示例的阶段、八卡利用率与显存时间线](../data/gpu-scheduling/activity-g1.png)

**图 3 说明。** 每个面板上层是 host 请求窗口：青色生成、橙色评分 forward、紫色切换/卸载；中层是 GPU0–7 的 NVML 利用率，颜色越深越活跃；下层是八卡显存折线，观察切换时何时释放和重新占用。GPU0–7 顺序与热图标签一致，显存曲线依次使用蓝/橙/绿/红/紫/棕/粉/灰。横轴从 collection 开始，**不含前置 activation**，因此比图 2 总时间短。右下 6+2 中 GPU0–5 承担生成、GPU6–7 承担评分；两组都可能忙于通信或等待，不可直接把深色解释成有效算力。

图中 host 窗口的重叠只说明请求允许流水，不是 kernel 实际重叠的证据；NVML 约 0.2 秒采样，可能看不到很短的空隙，也不等于 SM occupancy。当前图展示了采样而非平滑插值；精确 bubble 仍用 Nsight 的设备活动并集验收。原始 case、各卡平均 util、显存峰值和阶段秒数保存在[配套数据](../data/gpu-scheduling/illustrations.json)。

## 实测结果

### 1. 先修好 decode 与评分批处理，再比较分卡

![图 4：固定工作量下，eager 与 decode CUDA Graph 的阶段时间](../data/gpu-scheduling/decode-backends.png)

**图 4 说明。** 左右两列分别为 4B 与 30B teacher，上下两行分别为 64×2K、64×16K。横轴是恢复 + 收集 + 最终释放交接的秒数，越短越好；青色为 decode，橙色为 teacher hidden 评分，蓝灰色为恢复、交接及其他时间。Graph 的主要收益来自 decode，teacher 评分基本不变。图上的总时间含 activation，不能与仅含 collection 的数值混用。

以 collection 口径看，4B 的 64×2K 从 eager30.70 秒降至 Graph8.37 秒；30B Graph 为 12.88 秒。64×16K 的 eager/Graph 分别为 4B 的 232.89/89.83 秒、30B 的 244.30/96.21 秒。说明后端效率是放置比较的重要控制变量，不能把 Graph 带来的收益误归于 GPU 分配。[图 4 数据与阶段读数](../data/gpu-scheduling/decode-backends.json)。

![图 5：同一冻结轨迹下，整段评分、prefix replay 与 KV 评分的成本](../../../infra/performance/full-vocab/data/gpu-scheduling/cache-scoring.png)

**图 5 说明。** 两个面板为 4B/30B；横轴只计评分秒数，排除 activation 和最终卸载。青色柱是第二遍，橙色菱形是第一遍。四行依次是整条 batch2、逐条 prefix replay、逐条 KV、batch2 cohort KV。第二遍 cohort KV 为 0.859/2.487 秒，快于逐条 KV 的 1.524/4.731 秒，但整条 batch2 仅 0.192/0.442 秒。**保留 KV 并不自动更快，批处理和多轮调用开销同样重要。** 所有模式使用相同 16×512 冻结 token；这张图不含生成收益。

### 2. 永久分卡在当前短序列中没有赢得完整周期

无停止、batch48×512 时，actor8/6/4 的热 reuse16 周期估计为 11.06/13.30/16.53 秒；[短序列分解图](../data/gpu-scheduling/actor-short-4b.png)中青色为收集与恢复交接、蓝灰色为 actor block 上下卡、橙色为 16 次热更新。更少的 actor 卡数没有换来周期收益。[原始读数](../data/gpu-scheduling/actor-short.json)还保留实际 actor 墙钟：八/六/四卡约 12.18/101.82/85.24 秒。少卡脚手架重建子进程组，启动包含在实际墙钟里，不能用这组启动差异代替稳定更新速度。

cap 增至 2048 后，每种卡数也实际完成 18 次更新；统计关闭的热单步约为八卡 0.84 秒、六卡 1.20 秒、四卡 1.60 秒，两组 teacher 下接近。Teacher 不参加 actor 反向，因此更新时间接近符合预期。

| Teacher          | actor8 周期估计 | actor6 周期估计 | actor4 周期估计 |
| ---------------- | --------------: | --------------: | --------------: |
| 4B-Instruct-2507 |          23.22s |          32.01s |          38.22s |
| 30B-A3B          |          26.55s |          45.18s |          44.73s |

![图 6:4B teacher，无停止 2K 工作量的周期分解](../data/gpu-scheduling/actor-2k-4b.png)

**图 6 说明。** 每行是一个 actor 放置，横轴为热 reuse16 周期估计；青色、蓝灰色、橙色依次为收集与恢复交接、actor block 上下卡、16 次热更新。前三行比较 actor4/6/8；最下行是八卡 teacher 驻留方案的第一个 outer，仍包含初次激活，不能当成稳态收益。少卡使橙色更新段明显变长，本组八卡共享更快。

![图 7:30B teacher，无停止 2K 工作量的周期分解](../data/gpu-scheduling/actor-2k-30b.png)

**图 7 说明。** 设置与配色同图 6，teacher 换成 30B。六卡 actor 更新比四卡快，但配套的两卡 teacher 恢复与收集更慢，最终 45.18 与 44.73 秒接近；单次估计不足以区分两者优劣。八卡共享约 26.55 秒，但这一比较都包含一次 teacher 激活，尚不能推广到 teacher 永久驻留的情况。[两组数据与真实墙钟](../data/gpu-scheduling/actor-fixed-workload.json)。

本节所有周期估计适用前述 head H2D 与生产同步限制；它们比较完整阶段成本，但不冒充生产 outer 实测。

### 3. 在线停止可能少算 token，却增加周期时间

![图 8:4B teacher，在线停止与连续两个 outer 的周期分解](../data/gpu-scheduling/actor-dynamic-4b.png)

**图 8 说明。** batch48、cap2048、chunk512、预算 512。每种 actor 卡数各有 outer0/1 两行，配色同图 6；outer1 复用驻留 teacher，用来排除每轮重复计入 teacher H2D 的问题。第二轮 actor8/6/4 的恢复 + 收集约 12.07/10.56/11.38 秒，周期估计约 24.13/25.59/32.78 秒。六卡部分收集更快，但更新时间更长；四卡 actor 仍未获得周期收益。

三种放置分别保留 52076/54375/56291 tokens、生成 61952/64512/66048 tokens，signal 停止 40/39/37 条。生成量和轨迹不同，因此 24.13 与 25.59 秒不能解释为精确等量加速比；[图 8 数据](../data/gpu-scheduling/actor-dynamic.json)保留这些差异。

30B 八卡共享的第二 outer 提供了更直接的负例：无停止时恢复仅 0.41 秒，周期估计 22.79 秒；启用在线停止后保留 75074/98304 tokens，周期反而约 30.32 秒。**本条件下验证成本超过节省，不能仅凭少生成 token 宣称提速。** 这些仍是早期 pilot 估计，适用 head H2D 限制。

G1 首轮也有尚待重复的负例：64×2048、共享八卡 round、预算 512，所有轨迹都达到 cap，未省 token；终点 R 最小/中位/最大约 39.86/182.16/332.74。恢复 + 收集 + 交接由 hidden-only 的 7.90 秒增至 paired 停止的 12.04 秒。差额含额外分布计算，不能全归于调度；也不以事后调低预算替换这条结果。预算与 pair 是否匹配，是决定停止能否省计算的条件。

### 4. 冻结 teacher 的交接，可以避免重复搬运权重

普通卸载会把 GPU 权重复制回 CPU；teacher 不更新时，CPU 已有的正确权重可以保留。实验分两步：**CPU 镜像**避免重复 D2H，但恢复 CPU 模型时仍分配和复制；**存储复用**直接让参数引用不可变 CPU 镜像，进一步避免第二份模型分配与复制。

下面两批独立实验都使用同一 16×512 冻结轨迹。表内只计最终 scorer 卸载交接，含两条路径相同的重算 student 卸载；不含评分、冷构造与首次冷 forward。两批不拼成跨运行加速比。

| Teacher / 评分卡数 | 第一批：D2H | 第一批：镜像两次 | 第二批：镜像基线 | 第二批：存储复用两次 |
| ------------------ | ----------: | ---------------: | ---------------: | -------------------: |
| 4B / 8             |      3.414s |   3.090 / 2.405s |           3.146s |       1.219 / 1.181s |
| 4B / 1             |      5.170s |   3.022 / 2.917s |           3.185s |       1.047 / 1.066s |
| 30B / 8            |      6.686s |   3.259 / 3.577s |           3.483s |       1.291 / 1.292s |
| 30B / 1            |     35.423s | 17.066 / 15.519s |          18.127s |       1.034 / 1.034s |

![图 9：CPU 镜像与存储复用的配对交接时间](../data/gpu-scheduling/frozen-alias.png)

**图 9 说明。** 左右列分别为 4B/30B，上下行为八卡/单卡 scorer。横轴是交接秒数，橙色为第二批 CPU 镜像基线，青色为两次存储复用。30B 单卡从 18.13 秒降至约 1.03 秒，证明这一交接阶段有效；**不代表完整训练加速 17 倍。** 第一批 D2H→镜像的[分解图](../data/gpu-scheduling/frozen-offload.png)采用相同坐标，橙色为 D2H、青色为两次镜像恢复。

两批中，四组 teacher/卡数均连续恢复两次，八项 token 统计逐位一致，累计 R 误差为零，预算 128/512/2048 截断位置不变。实现仍走 FSDP 参数恢复路径，并恢复非持久 buffer；CPU 镜像不得写入，不能用于会更新的 actor。镜像增加约一份本地 teacher shard 的 CPU 存储，普通镜像路径还有另一份 CPU 模型；主机内存峰值、长时间恢复与尾延迟尚未实测。

[第一批数据](../data/gpu-scheduling/frozen-offload.json)、[第二批数据](../data/gpu-scheduling/frozen-alias.json)及对应运行`frozen-mirror`/`frozen-alias`保存配对验收。第二批 12 个 case 完成后，guardian 在 21.51 秒恢复全部八卡。

### 5. 更换并行方式，还要验收停止语义

同一 30B teacher、16×512 冻结轨迹下，FSDP8 整条、FSDP8 cohort KV、FSDP2 整条及 FSDP2 cohort KV 的八项统计逐位相同。HF 自动 TP2/TP4 不能视为等价替换：累计 R 最大误差约 8.26–9.35；预算 128 时 16 条中 6–9 条改变停止位置，最大偏移 5–15 tokens；预算 512/2048 未改变位置。

这不证明 TP 不可用，但在解释误差来源前，不能把其收益记为保持相同停止语义。BF16 分块、MoE 路由是否造成差异尚未隔离。[同 token 数值验收](../data/gpu-scheduling/layout-verification.json)保存全部字段误差与截断偏移。

## 哪些机制值得进一步形成论文结论

### G1/G2 已完成放置实验的判断

相同 batch64、cap2048、greedy、忽略 EOS，六种放置各两次、反转执行顺序。以下为激活加收集的中位数，含最终交接，不含 actor 更新和冷构造；原始计时和逐卡采样见下方各 pair 图。

| Pair | 无停止共享八卡 round / pipeline | 无停止分卡 teacher1 / 2 / 4 | 停止共享八卡 round | 停止分卡 teacher4 |
| ---- | ------------------------------: | --------------------------: | -----------------: | ----------------: |
| G1   |                    7.51 / 7.10s |         8.67 / 7.89 / 7.60s |             11.55s |            10.80s |
| G2   |                    8.56 / 8.82s |      23.03 / 15.99 / 10.89s |             16.35s |            14.00s |

无停止时，共享八卡在这两组中更快；teacher 较大的 G2 单卡 scorer 明显限制收集吞吐。开启 R 预算 512、chunk512 后，G1 仍全部保留 131072 tokens；G2 仅少量截断，八卡 round 的保留量中位数为 130238。此时验证开销超过节省，分卡 teacher4 的停止收集虽更快，也不能由此推出完整 reuse 周期最好。不能把这些结果推广到 30B MoE、不同预算或真实 EOS 长尾。

长轨迹也出现“少生成但更慢”：同一批 64 个 prompt、cap12288、自然 EOS，共享八卡 round 的无停止/预算 512 结果如下。这两条执行路径的组批不同，响应不保证逐位一致；表内是实际工作量，不是固定轨迹的因果加速比，各配置目前仅一次。

| Pair | 无停止生成 / 停止生成 tokens | 停止保留 tokens | 无停止 / 停止：激活加收集 |
| ---- | ---------------------------: | --------------: | ------------------------: |
| G1   |              584937 / 442026 |          437032 |            37.22 / 48.48s |
| G2   |              582737 / 278885 |          269601 |            40.29 / 49.54s |

因此，即使在这组长轨迹上明显少生成，当前检查路径仍抵消了节省。不能只以停止率或保留比例选择调度；需要减少重复 forward、频繁小 batch 评分与 KV 重建，再重新测墙钟。

优先优化的对象因而是验证路径本身：消除独立 RKL 的重复词表读取，随后验证能否复用 decoder hidden，减少重复 student backbone/KV。是否启用在线停止仍取决于实测的生成节省能否覆盖检查成本。

### 已实现的验证归约优化

在线决策仍使用原来的八列 paired statistics 和累计 R，未改变算法。新增的 `compute_rkl` 将诊断与决策分开：collector 路径开启时，在 paired kernel 的第二轮词表读取中顺便归约 RKL；关闭时不计算，产物以 `rkl_computed=false`、RKL `null` 标记缺失。direct 路径保留独立 RKL 实现，作为成本对照。训练的 loss/VJP 不使用这项 detached 诊断。

H800 上，256 行、词表 151936、随机 FP32 logits，预热 10 次、CUDA events 单次计时 30 次，中位数如下。这里没有 backbone、head 投影、网络或 actor 更新，不能把算子加速当作完整周期加速；原始结果与计时源码保存在 `runs/prefix-critical-path-20261130/`。

| 归约路径          | 中位时间 |
| ----------------- | -------- |
| paired + 独立 RKL | 1.221 ms |
| paired 内融合 RKL | 0.644 ms |
| paired，不算 RKL  | 0.641 ms |

融合路径在本小测中比独立计算少约 47% 时间。GPU 测试覆盖非整块词表、151936 词表、masked/teacher-only support、相同及近似相同分布、尖锐分布、logit 平移和空输入：八字段与未融合路径逐位一致，RKL 对齐独立 FP64 参考，冻结轨迹的预算停止位置不变。现有九项 prefix 主线测试通过。复算入口是 [GPU 测试](../../../../../../tests/trainer/distillation/test_prefix_statistics_on_gpu.py)及扩展后的 [prefix benchmark](../../../../benchmarks/operators_cuda.py)；八卡端到端对照见下文；算子时间不直接代替完整周期收益。

完整关键路径消融覆盖 G1–G4 与 Qwen3-1.7B-Base→30B-A3B，共 155 个 case。每个 pair 先固定真实生成轨迹，在两种 scorer 卡数、两种 chunk 下比较三条 RKL 路径，再测真实生成与 18 次 actor 更新；各组合重复两次并反转执行顺序。算法、预算和八列统计不变，冻结轨迹检查负责数值等价，真实生成负责成本；具体配置由`生成器` (`ff7b2ecd0:examples/mirroropd/benchmarks/gpu_scheduling/studies/critical_path.py`) 写入各 run，终态读数在下方独立结果区维护。

G1 的 31 项已完成。24 项冻结评分八字段逐位相同，三个预算均无截断差异；6 个更新块的 108 次 optimizer 更新全部应用。**算子收益尚未形成稳定的端到端提速结论：** 八卡 chunk512 的独立/融合评分两次分别为 1.835/1.862s 与 2.056/1.792s，范围重叠；真实收集加激活分别为 12.073/11.042s 与 11.758/11.314s。完整 18-update 周期的首个独立路径为 34.655s，但其两次预热更新共耗 8.408s，其余配置约 3.95–4.20s，不能将这项冷启动差异归因于 RKL 融合。热更新总时长均约 10.72–10.88s。融合保留诊断的成本很低，但需要从 backbone、组批和交接继续寻找更大的收益。

G2 的冻结对照有 19/24 项逐位相同；差异都位于两卡异步流水、chunk128，预算 128 累计发现 9 个停止位置差异，预算 512/2048 没有变化。**同一独立 RKL 路径第二次运行也有差异**，不能将它归因于融合。与第一遍相比，第二遍独立路径及首遍融合路径各有 22/128 个 chunk 的 cohort、KV 命中或 forward-token 回执不同；原始批次配对并未固定。两卡固定 round 的同轨迹控制已完成：六项八字段全部逐位一致，128 个 chunk 的 cohort/cache 回执全部相同，三个预算均无截断差异。这支持原差异来自执行分组变化，而非 RKL 融合路径。首个 actor block 的计划误启用异宽 head 统计，主线明确拒绝；其余更新由修正后的独立恢复计划补测，原失败和冻结结果保留。

G4 的固定 round 控制也已完成：六项八字段全部逐位相同，128 个 chunk 的 cohort/cache 回执一致，预算 128/512/2048 均没有停止位置变化。结合原两卡异步运行的 10 个分组回执变化，G2/G4 都支持先固定执行分组再验收数值优化；不能把批次重组引起的漂移归于 RKL 融合。

### 复用 decoder hidden：省去重复 student backbone

原型使用 opt-in vLLM worker extension，在 pre-action head 输入处写入有界 GPU 缓冲区；chunk 边界按 request ID、绝对位置和实际 action 校验后传给 scorer。只传 hidden，不传全词表 logits；scorer 保留 teacher forward 与两侧 head/联合归约，省去 student backbone 和其评分 KV。缓冲区满、重复 owner 或错位立即失败。当前 host bytes/CPU 中转是可测原型，尚未作为生产训练传输；`调度 A/B 入口` (`ff7b2ecd0:examples/mirroropd/benchmarks/gpu_scheduling/studies/decoder_path.py`) 统一同步 TP1、FP32 head、Graph 与采样契约，再比较 HF 重算和 decoder hidden。

六项 GPU 捕获探针及五个 pair 的同轨迹评分全部完成；guardian 回收已核验。捕获覆盖变长 batch8、Graph/Eager、2k/4k 与 16k 的连续 session，action/位置全部对齐。FP32 head 的采样原始 logits 与同 hidden 的训练侧投影在 probe rows 上最大误差为零；默认 BF16 head 与 FP32 投影最大差异约 0.125，因此不能只凭权重相同就把重算分布当作 behavior。捕获开关两次反序比较中，Graph 生成时间变化约 +0.1%～+2.0%，Eager 为 −0.6%；范围接近测量波动，且不含 drain/校验。部分长轨迹的输出 hash 仍不完全相同，不能宣称捕获开关保证 bitwise 生成一致。

![Decoder hidden 捕获与本地传输成本](../data/gpu-scheduling/hidden-reuse.png)

**读图说明。** 左图是开启捕获相对关闭的生成耗时变化，只有两次重复；右图是在同一轨迹上比较 HF student replay 与 captured hidden 的本地 H2D，各柱取八个 owner 的中位数。右图不包含 decoder drain、CPU 序列化、RPC、两侧 head 和 teacher 计算，不能据此宣称端到端加速。

| Pair | HF student replay / H2D 中位数 | 最大累计 R 差异 | 预算 32/128/512/2048 的截断差异数（各 8 条） |
| ---- | -----------------------------: | --------------: | -------------------------------------------- |
| G1   |                  28.9 / 3.0 ms |           1.960 | 2 / 1 / 0 / 0                                |
| G2   |                  29.5 / 3.0 ms |           4.206 | 2 / 8 / 0 / 0                                |
| G3   |                  32.0 / 3.8 ms |           1.947 | 1 / 0 / 2 / 0                                |
| G4   |                  42.0 / 3.9 ms |           2.225 | 0 / 1 / 0 / 0                                |
| MoE  |                  30.8 / 3.1 ms |           1.907 | 0 / 2 / 1 / 0                                |

![相同轨迹上的累计 R 与数值偏差](../data/gpu-scheduling/hidden-drift.png)

**读图说明。** 每个 pair 从八条中选最大累计 R 差异的诊断极端 case；横轴为 response token，左轴为 R，右轴红线为 decoder−HF 的差。曲线重叠不表示截断位置相同，靠近预算时几 nats 也会移动停止点。选择规则和所有 owner 的截断保存在[图数据](../data/gpu-scheduling/hidden-drift.json)。

两条路径共享同一次 teacher forward，因此 teacher logprob、H、方差和背景 b 逐位相同；差异只来自 student 分布，影响 a、delta、采样方差和 R。**decoder hidden 复用是一个需独立验收的数值路径，不是 HF 重算的逐位等价替换。** 实际八卡 A/B 的首轮 G3 pilot 已完成，固定 batch48×cap2048、chunk512、不停止，两项预热后分别运行两次、反转顺序，每 case 实际 18 次更新；72 次比较更新全部应用，另有 4 次预热更新。Captured case 未执行 student backbone。停止质量仍需独立训练验证。

| 路径           | 收集 + 激活（两次） | 完整 18-update 周期（两次） | 收集设备显存峰值 |
| -------------- | ------------------: | --------------------------: | ---------------: |
| HF 重算        |     17.00 / 16.49 s |             37.96 / 37.29 s |        36.33 GiB |
| Decoder hidden |     15.68 / 16.81 s |             36.52 / 37.30 s |        31.09 GiB |

中位数分别约减少 3.0% 和 1.9%，范围重叠，不构成稳定吞吐提升结论；显存减少约 5.23GiB 更明确。两条路径均生成并保留 98,304 token，但同次 repeat 只有 16/48 与 30/48 条轨迹 hash 相同，因此不是逐 token 冻结的因果性能对照。Captured action logprob 与采样记录最大差异约 3.7×10⁻⁶，HF 为 1.44；它支持采样 action 的数值对齐，不是全分布等价证明。

![八卡 decoder hidden 的完整周期与工作量](../data/gpu-scheduling/decoder-pilot-g3.png)

**读图说明。** 左图蓝/青为收集加激活，橙为真实 actor block，含 2 次预热和 16 次热更新；右图核对生成/保留工作量。首次 captured 预热包含 driver 首次导入和首次 Tensor transport，不参与排名。每个实测批次的 drain 累计约 2.02/2.40s，尚未使用 GPU 直连，stage 的局部收益不能直接累计为完整周期收益。完整阶段、更新和逐卡证据见[图数据](../data/gpu-scheduling/decoder-pilot-g3.json)。

![G3 完整周期的逐卡活动与显存](../data/gpu-scheduling/decoder-pilot-timeline.png)

**读图说明。** 上下两组为同 repeat 的 HF/decoder 路径，每组依次画 driver 阶段、八张物理卡的 NVML 利用率、设备显存的均值和极差。蓝色生成、青色评分、紫色 drain、灰色交接、橙色 actor；未标记的浅灰段不推断为任何计算。横轴从收集开始，包含文件交接间隙，因而不等于表中“激活 + 收集 + actor”的求和。低活跃区域在每个 drain、交接和 actor staging 周围都可见，不能全算作 teacher bubble；[逐阶段数据](../data/gpu-scheduling/decoder-pilot-timeline.json)保留采样覆盖。

### Hidden 传输的独立消融

同卡双进程 GPU 小测已完成，覆盖三种 hidden 宽度、6 owners、chunk128/512/2048，每种四次交替执行，首轮预热排除。生产者固定持有不可变 GPU storage，消费者在 checksum、同步和释放确认后才允许复用。72 次传输 checksum 全部相同；该实验只验证同一物理 GPU 的 IPC，不包含 vLLM、跨 GPU 和模型执行。

![同卡 hidden 传输的阶段成本](../data/gpu-scheduling/hidden-transport.png)

**读图说明。** 横轴是每 owner 的 chunk 长度，纵轴只计生产者 export + 消费者 map；蓝线经 CPU，青线 CUDA IPC，各点为三次热运行中位数。chunk2048 时，三种宽度的 CPU 路径分别为 26.70/36.89/46.98ms，IPC 为 0.42/0.45/0.40ms。完整往返仍约 25–26ms，包含控制 RPC、GPU checksum、同步和垃圾回收；因此不能把图中的比值当成集成后的加速。[图数据](../data/gpu-scheduling/hidden-transport.json)同时保存完整往返。

当前优先级是先验证 compact CPU payload 的完整周期，再考虑 GPU 直连。IPC 要保留显式 storage lease 和完成确认，且同卡条件并不覆盖两卡 scorer 的跨卡传输。独立实验尚未接入生产 rollout；不提前引入跨进程 KV 所有权或新的调度层。

补充跨 GPU 探针已完成：GPU0→0/1/4，各 72 次传输，checksum 全部一致，跨卡均报告 peer access 可用，guardian 22.74 秒完成回收。宽 2048、每 owner chunk2048、六条 owner 时，CPU export+map 为 37.05/42.75/34.81ms，IPC+显式 peer materialization 为 0.43/1.11/0.73ms；完整往返分别为 CPU 96.60/120.65/92.13ms、IPC 25.39/26.86/25.60ms。这仅证明 tensor 传输，不包含 vLLM、teacher 计算或生产资源交接。GPU ordinal 按该次 guard 分配解释，不能自动当作某一固定 NUMA 路径。

首次多设备探针在同一进程内反复更换 multiprocessing 认证密钥，resource-sharer 沿用首次身份而失败；修正后每组独立 exec，保留原失败日志，不改生产传输协议。CPU 原始结果与重测都留存，不能挑单次最小延迟替代完整周期。

### 批量对齐 hidden：局部提速是否进入完整周期

G3 独立 A/B 已完成：batch48、cap2048、chunk512、不停止，八卡与两卡 scorer 各两次反序重复。原路径为每个 token 创建 Tensor view，再组装 chunk；新路径只批量读取位置与 action，校验 owner 后按 chunk 做一次 gather。统计公式、模型和优化器配置相同，新增 144 次比较更新及 4 次预热更新均实际应用，guardian 在 21.76 秒内恢复占卡。

![批量对齐的局部时间与完整周期](../data/gpu-scheduling/hidden-alignment.png)

**读图说明。** 蓝色为原 token views，青色为批量 gather，横柱为两次运行中位数，黑点为各次实测。三行分别比较 hidden 对齐、含激活与交接的收集、收集加 actor；它们是包含关系，不能相加。八卡配置的对齐中位数减少约 72%，完整周期减少约 4%；两卡配置对齐减少约 52%，完整周期反而增加约 3.5%。因此只凭第一行不足以选择实现。[图数据](../data/gpu-scheduling/hidden-alignment.json)保留两次结果和工作量。

两卡新路径的 scorer offload 为 2.77/3.11 秒，原路径为 1.55/1.35 秒；这是可见的阶段差异，尚未证明由 gather 导致。两侧每次都生成并保留 98,304 token，但同次对照的轨迹 hash 只有 19–36/48 相同，不能宣称是严格固定轨迹的因果加速。Captured action logprob 的最大误差仍低于 4×10⁻⁶。批量路径保持 opt-in，下一步应隔离交接与主机内存成本，再决定是否默认启用。

### Teacher 原生 prefix cache：先验证 suffix 契约

Qwen3-4B 的独立单卡 GPU 探针已完成默认配置：将八条冻结 student 轨迹按 512、1024、1536、2048 延长，中间移除、再加入部分 owner。vLLM token pooling 返回了所有必需 hidden，但四轮 cached tokens 全为零；启用 `enable_prefix_caching` 本身并没有得到评分缓存收益。该版本的 `PoolingParams` 对 `token_embed` 默认设置 `skip_reading_prefix_cache=True`，以保证返回完整输入的 hidden。

后续独立探针显式设置 `skip_reading_prefix_cache=False`，四轮输入 / 返回 hidden / 命中位置为 4869/4869/0、6740/3140/3600、9758/4158/5600、17157/5205/11952。成员退出、重入后，所有待评分 suffix 均覆盖；第四轮返回量减少约 69.7%。这验证了原生 paged cache 能跨 cohort 变化复用历史，但尚未验证全词表信号或训练周期收益。

![原生 pooling 的缓存覆盖与单次耗时](../data/gpu-scheduling/pooling-cache.png)

**读图说明。** 灰线为默认跳过 cache 读取，青线为允许读取。左图统计实际返回 hidden 位置，右图是各轮 encode 墙钟；每个配置仅一次，cold run、组批和预热均可能影响时间。横轴为 response prefix 终点，活跃 owner 数按 8→6→6→8 变化，不能把相邻点当作同一 batch 的边际吞吐。左图减少包含已缓存历史，不等于少打分所需 suffix。[图数据](../data/gpu-scheduling/pooling-cache.json)保留实际输入量、返回量、命中和覆盖。

默认探针与单条冷参考的 hidden 平均绝对差为 0.00062–0.01317，个别元素最大差达到 6.5；参考 hidden 的平均向量范数为 106–146。是否影响决策仍须检查到 head、八字段统计和停止位置，不能只检查缓存命中或某一个最大误差。下一验收使用同一 student hidden 分别配对缓存与冷 teacher hidden；它隔离 teacher cache 数值影响，不声称 HF student 等于 decoder behavior。

补充的 BF16-head GPU 验收已完成：八条冻结轨迹、四轮 8→6→6→8 owner，共 28 个 suffix 对照全部覆盖。两条 teacher 路径均使用 BF16 hidden/head 操作数、FP32 投影输出，与同一 HF student hidden 配对。此前 FP32 pooling 输出直接乘 BF16 head 的失败是 dtype 不匹配，此次修复了操作数类型；它没有消除 backbone 和执行形状带来的数值差异。

| 字段                             | 28 个 suffix 上的最大绝对差 |
| -------------------------------- | --------------------------: |
| teacher / student action logprob |                 0.33973 / 0 |
| H / varentropy                   |           0.22085 / 0.81275 |
| a / b / δ                        | 0.32968 / 0.06842 / 0.35205 |
| student 正 excess 的采样方差     |                     2.57452 |

这里是逐字段最坏位置，不是均值或相对误差。B128/512/2048 的 24 个停止对照中，22 个一致；owner0 在 B2048 保留 1349/1350，owner5 保留 1876/1875，均差 1 token。探针同样有首轮未命中缓存时的漂移，且比较批量热路径与单条冷参考，因此不能把全部差异归因于 cache；下一步应增加同形状无 cache、重复 cold 和固定组批对照。该路径尚未达到严格等价，不替换现有 cap16K 评分源，也不把缓存命中直接计为训练收益。[数值与停止对照数据](../data/gpu-scheduling/pooling-signal-validation.json)保留来源与回收凭据；原始 summary、paired-statistics 与冻结探针源码保存在 `runs/prefix-critical-path-20261130/pooling-signal-probe-bf16-head/results/`，guardian 回收单张授权卡耗时 8.39 秒。

长轨迹的瓶颈也不只在传输。G1 的 batch16×cap16384 单次八卡对照中，不停止的 HF 收集加激活为 74.12s，生成 262,144 token，scorer forward 263,629 token；预算 512 后为 68.48s，生成 90,112、保留 86,169 token，scorer 仍 forward 177,274 token。缓存命中由 496/512 降到 135/176 个 chunk。这里 forward-token 计数是实际样本的非 padding 输入，含重放，不含空 FSDP rank 的 dummy forward。当前实现释放成员会失效其 padded cohort，导致幸存轨迹重放 prefix；这是生成量大减而时间只小降的一个可见成本来源，不能据此推断停止信号本身无效。对应 decoder 路径为 75.53→67.49s，工作量近似相同；仅一次收集，不含 actor，也未验证训练质量。

![G1 长轨迹停止前后的逐卡时间线](../data/gpu-scheduling/decoder-g1-long-timeline.png)

**读图说明。** 两组为 batch16×cap16384 的 decoder 路径，不停止与预算 512；阶段色带、逐卡 NVML、显存的定义同前。停止后有 14 条提前结束，两条仍到 16k；只剩两条活跃轨迹的尾段约 38.86s，占收集窗口 58.1%，大部分卡空闲。两条轨迹累计 R 分别为 472.7 和 452.7，尚未越过 512；无需推断它们发生了死循环。减小总 token 未必减小最长自回归依赖链。该设置同时受 cohort 重算和长尾约束，优化 teacher 缓存不能单独消除后者；[逐阶段数据](../data/gpu-scheduling/decoder-g1-long-timeline.json)保留采样覆盖。所有 case 忽略 EOS 用于控制工作量，不能当作自然结束率。

Flash-OPD 已经有逐轨迹边界验证、生成与评分交替，以及“预测决定何时检查，实际事件决定是否停止”。**chunk、KV 缓存和自适应检查本身不能重新作为我们的贡献。** 值得追的是能解释现象、给出可验证预测并迁移到其他 pair 的机制。

| 候选机制                          | 目前证据                                          | 关键对照与缺口                                                                                  |
| --------------------------------- | ------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| 按完整 reuse 周期切换 GPU 角色    | 少卡收集收益可能被多次更新抵消                    | 共享、永久分卡、收集分卡后恢复八卡；独立 reuse1/4/16 验证收益交叉点，计入同步与交接             |
| 期望正 excess 预算 R              | 能定义逐位置非负预算；额外 forward 可能使停止更慢 | full OPD、Flash 原始 top-k 停止、固定长度及等保留 token 对照；behavior 对齐、质量与跨 seed 验证 |
| 利用 teacher 不可变性降低交接成本 | CPU 镜像/存储复用已通过配对数值验收               | 长时间恢复、主机内存、尾延迟与完整周期收益；单项卸载优化宜作为系统机制的一部分                  |
| 按验证成本安排检查间隔            | 小 chunk 多次验证，大 chunk 多生成废弃后缀        | 固定 128/512/2048、预算速率预测、Flash 原始调度；新增点须是成本感知，且不改变精确停止准则       |

### 用周期模型预测分卡何时值得

令 $T_j(N)=F_j+NU_j+W_j$。$j$ 为调度方案，$F_j$ 包含收集、检查、模型恢复与交接，$U_j$ 为相同保留工作量下的热单步更新，$N$ 为 reuse 次数，$W_j$ 为生产权重同步与其余数据通路。首次统计溢价并入 $F_j$；当前只测得前两项，尚未测得 $W_j$。

若分卡方案 $d$ 收集更快、更新更慢，即 $U_d>U_s$，则相对共享方案 $s$，它仅在

$$
N < \frac{F_s-F_d+W_s-W_d}{U_d-U_s}
$$

时更快。分子非正时，增加 reuse 不会帮助分卡。应用方法是先用阶段测量预测交叉点，再用独立 reuse 运行验证；动态停止改变保留量，必须重测 $F,U$，不能直接套用无停止斜率。显存容量还构成独立的可行性约束。

![图 10:30B teacher，reuse 次数改变时的周期投影](../data/gpu-scheduling/reuse-model-30b.png)

**图 10 说明。** 横轴为 reuse 次数，纵轴为阶段加法模型投影的热周期秒数，三条线分别为 actor8/6/4。输入来自相同 batch48×2048 的无停止测量，包含首次 teacher 激活。八卡线同时有更低截距与斜率，本组未出现支持永久分卡的交叉点。**曲线不是各 reuse 次数的实测结果**，也未计早期 head H2D、冷构造与生产同步。[模型系数](../data/gpu-scheduling/reuse-model.json)保存来源与成本边界，[4B 投影](../data/gpu-scheduling/reuse-model-4b.png)采用相同坐标和定义。

### 检查间隔怎样纳入成本

一个仅用于建立直觉的局部模型：距离边界约 $L$ tokens，每次检查固定成本 $c$，多生成一 token 的边际成本 $g$。若边界相对检查网格近似均匀，间隔 $h$ 的额外成本约为 $cL/h+gh/2$，平衡点为 $h\approx\sqrt{2cL/g}$。$L$ 需预测，$c,g$ 随并发、KV、teacher 与 collective 变化，因而这不是实际系统最优性定理；要检验的是实时成本估计是否比仅根据预算速率预测更省时，且停止仍由精确累计规则决定。

论文的最终判据应是**在质量约束下，缩短达到目标精度的墙钟**。需要同时展示：保留/废弃 token、阶段与通信/空闲分解、reuse 和 teacher 大小的收益交叉点、精度随墙钟变化。学习实验须固定 prompts、初始权重和评估协议，分别报告等更新、等 token、等墙钟；使用多个 seed，并分开选择配置与最终验证的数据。信号和执行优化做因子消融，避免把 Graph、批处理或省 D2H 的收益归于停止信号。若 R 只相当于更短长度，或某种分卡始终无收益，应由对照如实揭示。

## 证据与复算入口

配置、冻结源码及 hash、逐卡采样、失败与 guardian 回收收据保存在`runs/gpu-scheduling-20261129/`；图由`实验分析工具` (`ff7b2ecd0:examples/mirroropd/benchmarks/gpu_scheduling/README.md`) 生成。运行完成、数值验收通过、假设得到支持是三种不同状态。失败和容量限制保留，未完成 case 不填估计值；新增结果更新所属结论，自动进度区只展示已落盘计数及完成后的比较图。

原生主线的阶段 profile 和生成长尾另见[训练性能](../../../infra/performance/full-vocab/training.md)。性能脚手架的实际 actor 墙钟保存在`actor-exit.json`，热更新及上下卡保存在`actor/summary.json`；`actor_non_update_wall_seconds`含启动、上下卡及步间记录，不全称为启动成本。
