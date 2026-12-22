# 师生前缀一致长度：定义、JustRL 与三来源对照

师生前缀一致长度（Teacher–Student Prefix Agreement Length）衡量一条响应上的累计 log 密度差在多长的前缀内尚未超过给定阈值。本页统一维护定义、R1←JustRL 长训练和 Qwen3 三种 rollout 来源的观测。它是离线诊断；这些训练没有按该指标截断响应。

- [指标定义](#指标定义)：三种规则、触发 token 与未越界样本的处理。
- [Teacher 惊讶度与截断](teacher-surprisal.md)：Qwen3 32k 完整轨迹的 H/e/d/C/A/B、阈值长度与 teacher 信号风险。
- [R1←JustRL](#r1justrl480-次更新的前缀一致长度)：完整 30 outer 的长度、阈值与 batch 内分散。
- [Qwen3 三来源](#qwen3三种-rollout-来源)：current、initial、teacher 的 outer 对齐和同 batch 分布。

## 指标定义

令 $\delta_j=\log q(y_j\mid h_j)-\log p_k(y_j\mid h_j)$，其中 $q$ 为 teacher，$p_k$ 为当前 inner 的学生。比较三种严格越界条件：

| 条件             | 信号                                      | 是否允许正负抵消 |
| ---------------- | ----------------------------------------- | ---------------- |
| 单侧             | $S_n=\sum_{j\le n}\delta_j<-a$            | 是               |
| 双侧             | $\lvert\sum_{j\le n}\delta_j\rvert>a$     | 是               |
| token 绝对值累计 | $A_n=\sum_{j\le n}\lvert\delta_j\rvert>a$ | 否               |

首次越界时保留触发 token；未越界时保留实际响应长度，因此 EOS 与长度上限会影响均值。$A_n$ 单调不减且 $A_n\ge|S_n|$，同一轨迹和阈值下，其保留长度不大于双侧保留长度。$A_n$ 是逐 token 差异的累计量，不是完整 prefix 的 log 密度比，也不是 TV 或 KL。

图中 retained tokens 指离线模拟的保留响应 token 数，不包含 prompt。例如第 800 个 token 首次越界，则保留长度为 800；若完整响应 1200 tokens 且始终未越界，则保留 1200。训练实际仍使用完整 rollout，未执行此截断。

## R1←JustRL：480 次更新的前缀一致长度

学生为 DeepSeek-R1-Distill-Qwen-1.5B，教师为 JustRL-DeepSeek-1.5B；从初始学生训练，unweighted full-vocab reverse KL，batch64、reuse16、480 次实际更新。固定 initial256 与教师生成的 teacher64 两组评估完整覆盖 update0..480。此模型对与下文的 Qwen3 来源实验不同，不能按绝对 RKL 直接排序。

![JustRL 三种规则的阈值敏感性与 batch 内分散](figures/justrl-prefix-agreement.png)

三个面板分别为单侧、双侧和 token 绝对差累计，纵轴为对数 token 数；每个面板比较 a=1、4、16，淡色带为 a=4 的 64 条响应 P25–P75，表示 batch 内离散而非均值置信区间。统一只取 outer1–30 的 inner0，即更新前 0、16、…、464；没有把 inner 曲线混入。阈值越大，一致长度越长，同阈值的 A 规则不允许正负抵消。

![JustRL 双 bank RKL 与 a4 长度参照](figures/justrl-agreement.png)

参照图左侧展示 update0 基线及每次更新后的固定 bank RKL；右侧只展示各 outer 的更新前 inner0，阈值 a=4，使用 native-support teacher/current-student action logprob。日志 step=k 中的 prefix_agreement 指标描述第 k 次更新前的模型（固定 bank RKL 则描述更新后模型），绘图已扣除这一坐标偏移。单侧、双侧及累计绝对差定义沿用本页。

按相同 outer 起点比较，a=4 的双侧均值从 outer1 的 68 增到 outer30 的 1833 tokens，累计绝对差从 38 增到 148；单侧为 70→1833。outer30 双侧越界比例为 55/64，累计绝对差为 64/64，完整响应均长为 5593 tokens（outer1 为 6227）。因此有符号规则增长远快于绝对差规则，不能仅用前者推断逐 token 已接近一致。

Initial bank RKL 从 0.097022 降至 0.002340（−97.59%），teacher bank 从 0.081036 降至 0.001862（−97.70%）。最后一次更新前，单侧／双侧／累计绝对差的一致长度均值分别为 2394／2350／179 tokens；首次更新前为 70／68／38 tokens。这三个终态数来自 inner15，不与右图 outer 起点混为一个时刻。

有符号累计差的一致长度增长更快，说明局部正负差存在抵消；累计绝对差仍会较早越界。该指标不是 TV，也不直接证明准确率改善。每个 outer 重新采样，长度增长同时受到题目、生成轨迹与模型变化影响；未越界样本按实际响应长度计入，存在 EOS 和长度上限删失。训练没有动态截断。

图的逐 outer 均值、越界比例、完整响应均长与源日志 SHA256 保存于 [justrl-agreement.json](data/justrl-agreement.json)。

来源：`runs/r1-justrl-unweighted-reuse16-480u-20261128-bsud-quicksilver-glrm-7/reuse8/metrics.jsonl`。生成器：`python examples/mirroropd/docs/experiments/rollout-policy/prefix-stopping/plot_justrl.py`。

## Qwen3：三种 rollout 来源

学生 Qwen3-1.7B，教师 Qwen3-4B-Instruct-2507；各分支从初始学生开始，unweighted full-vocab reverse KL、batch64、reuse16、160 次实际更新（10 outer）。每个 outer 新生成完整 rollout，离线计算停止位置，训练不实际截断。相同 seed、prompt 流与优化配方不意味着不同来源生成相同响应。

current 历史采集仅包含各 outer 的 inner0，以采样时 behavior 作为当时学生的代理；不能恢复历史后续 inner。teacher、initial 分支在每次更新前采集 current student 的真实打分，覆盖每个 outer 的 inner0–15；未采集旧批次更新后的 inner16。主图使用 native teacher/student action log-prob，另存共同合法 token 支持下的打分供复核。阈值 256、512 沿用探索性分析选择，不是已验证的训练停止标准。

### Outer 对齐的来源比较

![三来源按 outer 对齐的越界长度](figures/sources-by-outer.png)

主对比图横轴仅使用 outer，三个面板分别比较单侧、双侧和 token 绝对值累计；统一取每个 outer 新 rollout 的 inner0，避免把 current 的 inner0 与其他来源的后续 inner 混合。颜色表示 rollout 来源，实线阈值 256、虚线 512。initial 无完整数据时明确标记缺失，不绘制推测曲线。后续采集和重画时自动更新此图。

![Current 来源的三种越界长度](figures/current-prefix-stopping.png)

current 已完成 160 次更新。最后一批为 outer10、采样前 update144：阈值 256 时，单侧和双侧平均保留 939 tokens，token 绝对值累计保留 759；阈值 512 时分别为 1849 与 1443。去掉正负抵消后，更早越界符合上述路径不等式。早期长度增长，后期增速放缓；单训练 seed 和变化的 prompt 批次尚不能证明稳定平台。

![Teacher 来源的三种越界长度](figures/teacher-prefix-stopping.png)

teacher 已采集全部 160 个更新前状态。更新后的单来源图仅展示各 outer 的 inner0，最新路径为 outer10（更新前 144）：阈值 256 时，单侧平均保留 3847 tokens、双侧 851、token 绝对值累计 705；阈值 512 时分别为 3847、1513、1258。单侧不触发时等于完整响应均长，不表示分布偏移小。teacher source 的轨迹多向正方向累计，因此必须与双侧和 token 绝对值累计共同解读。

![Initial 来源的三种越界长度](figures/initial-prefix-stopping.png)

initial 与 teacher 均已完整采集 160 个更新前状态，并通过每状态 64 条响应的核验。initial 图同样仅使用各 outer 的 inner0，已覆盖 outer1–10，最新路径为 outer10（更新前 144）。单来源图左上角展示该来源最新完整 outer 的 64 条累计密度差路径，其他三个面板展示三种停止规则的平均保留长度。每个 inner 的完整数值仍保存在 `summary.json` 中。以上信号只描述密度差，尚未验证真实截断后的准确率或墙钟收益。

initial 的双侧阈值 256 平均保留长度在 outer1–3 为 674、708、912 tokens，outer10 为 1026；outer10 的 token 绝对值累计规则为 671 tokens。outer10 两种规则分别有 35/64 与 56/64 条响应越界，均值也受未越界响应实际结束长度影响。

为减弱单批波动，比较最后三个 outer 与最初三个 outer 的平均保留长度：阈值 256 的双侧规则下，current 增长 21.9%、initial 增长 29.3%、teacher 增长 5.5%；token 绝对值累计规则下分别增长 22.2%、11.9%、3.1%。current 的增长在两种规则下一致，后期较缓；initial 的 signed 规则增长明显高于不允许抵消的规则，不能仅据前者认定更接近 teacher。teacher 整体以波动为主，未显示与 current 相同的早期增长。单 seed、不同 prompt 批次不能确认统计平台或来源优劣。

额外固定看响应前 512 tokens，仅纳入长度至少 512 的响应：outer1 到 outer10，current 的平均累计绝对差异 $A_{512}$ 为 281.9→205.7，平均 $S_{512}$ 为 −229.5→−163.7；initial 分别为 267.7→214.7 与 −214.2→−131.2；teacher 分别为 199.0→213.1 与 160.1→172.7。initial 的 $\sum_i|S_{512,i}|/\sum_i A_{512,i}$ 从 0.800 降到 0.611，而 current 为 0.814→0.796，支持 initial 上正负抵消增强的解释。各组纳入 60–64 条响应，存在长度筛选和 prompt 差异；此比较不是配对因果估计。数值保存在来源实验根目录 `fixed-depth512-analysis.json`。

理想匹配采样分布与打分策略时，teacher 来源上 $\mathbb E_q S_n=\mathrm{KL}(P_{q,n}\Vert P_{p,n})$，current 来源上 $\mathbb E_p S_n=-\mathrm{KL}(P_{p,n}\Vert P_{q,n})$；二者漂移方向相反。固定 initial 来源上则为 $\mathbb E_{p_0}\log(P_q/P_p)$，通常不是某一个非负 KL。因此 teacher 的单侧负阈值不触发不表示接近，initial 的 signed 差异缩小也可能来自抵消；native 打分、生成支持及变长终止还需另行核对，不能把本图数值直接当作上述总体 KL。

outer10 的完整响应均长为 current 4677、teacher 3847、initial 1812 tokens；双侧阈值 256 分别保留总响应 token 的 20.1%、22.1%、56.6%，token 绝对值累计规则分别保留 16.2%、18.3%、37.0%。这是离线响应 token 数的潜在削减量，不是墙钟收益，也未证明截断后的训练质量。动态停止后续应同时比较密度比与不允许抵消的信号，并验证准确率，而非把较长保留长度视为更优。

### 同 batch 分散与复算

![同一 batch 内各条响应的保留长度](figures/within-batch-spread.png)

同 batch 图取三来源都有完整采集的 outer10、inner0，每个来源各 64 条响应。横轴按原始响应长度排序，同一来源三个面板保持响应身份顺序；灰线为原始长度，橙色为阈值 256，蓝色为 512，圆点表示越界，叉号表示实际响应结束前未越界。不同响应对应不同 prompt，不能把它解释成同一道题的重复采样方差。

阈值 256 的双侧规则下，current 保留长度 P10/中位数/P90 为 530/892/1388 tokens，teacher 为 467/790/1309，均有 57/64 条越界。token 绝对值累计规则下分别为 420/708/1143（60/64 越界）与 398/617/1154（58/64 越界）。因此同一 batch 内的保留长度差异明显，P90 约为 P10 的 2.6–2.9 倍；统计包含未越界响应的实际长度，并非仅对越界时间作分位数估计。teacher 单侧规则 0/64 越界，其分散程度全部来自原始响应长度，不能作为截断差异证据。

此图由历史脚本 `prefix_batch_spread.py` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/prefix_batch_spread.py`) 生成，分位数与越界计数保存于来源实验根目录的 `within-batch-spread.json`（该脚本及 `.venv-tim` 已随 Wave 4 退役，仅作为 `ff7b2ecd0` 历史基线记录）。

另提供五个阶段的同 batch 分布：[outer1](figures/within-batch-spread-outer01.png)、[outer3](figures/within-batch-spread-outer03.png)、[outer5](figures/within-batch-spread-outer05.png)、[outer7](figures/within-batch-spread-outer07.png)、[outer10](figures/within-batch-spread-outer10.png)。均取新 rollout 的 inner0，分别对应更新前 0、32、64、96、144；纵轴统一，便于比较。不同 outer 使用不同 prompt/响应，横轴相同名次不代表同一条轨迹；某来源未采集到完整 batch 时明确标记缺失。

这次五阶段快照中，双侧阈值 256 的 current 中位保留长度依次为 562、716、810、808、892 tokens，teacher 为 814、695、850、782、790。current 整体上升但并非严格单调，teacher 未显示一致上升趋势；跨响应的分散在各阶段均存在。initial 的五组图已补齐，outer10 的 P10/中位数/P90 为 587/897/1563 tokens，35/64 条响应越界；token 绝对值累计规则下为 422/593/954，56/64 条越界。

历史复算命令（基于已退役的 `ff7b2ecd0` 基线环境 `.venv-tim` 与 `studies.reuse_budget`）：

```bash
# 历史基线命令（ff7b2ecd0；对应脚本已退役，当前仓库仅保留归档图表与数据）：
# .venv-tim/bin/python -m examples.mirroropd.research.studies.reuse_budget.prefix_batch_spread --outers 1 3 5 7 10
```

数值保存为来源实验根目录的 `within-batch-spread-by-outer.json`，每组图同时导出 PNG 与 PDF。

历史分析入口为 `teacher_student_sources.py` (`ff7b2ecd0:examples/mirroropd/research/studies/reuse_budget/teacher_student_sources.py`)，原始采集与完整数值保留在实验归档目录：

- current：`teacher-behavior-unweighted-reuse16-320u-20261127-bsud-quicksilver-glrm-7/unweighted_reuse16_teacher_behavior/`。
- teacher、initial：`teacher-student-sources-reuse16-320u-20261127-bsud-quicksilver-glrm-7/` 下相应分支目录。
- 每个分支的 `teacher-student-analysis/summary.json` 保存图中所有完整状态及阈值 32、128、256、512 的数值。目录名保留最初 320 预算，实际目标已改为 160。

历史绘图命令（基于 `ff7b2ecd0` 基线）：

```bash
# 历史基线命令（ff7b2ecd0）：
# .venv-tim/bin/python -m examples.mirroropd.research.studies.reuse_budget.teacher_student_sources plot \
#   --root runs/teacher-behavior-unweighted-reuse16-320u-20261127-bsud-quicksilver-glrm-7
# .venv-tim/bin/python -m examples.mirroropd.research.studies.reuse_budget.teacher_student_sources plot \
#   --root runs/teacher-student-sources-reuse16-320u-20261127-bsud-quicksilver-glrm-7 \
#   --arm teacher_reuse16_teacher_student
```

将最后一个参数替换为 `initial_reuse16_teacher_student` 可刷新 initial 图；需要已有完整 64 条采集。相关的总体来源对照见[Rollout 来源入口](../README.md)。
