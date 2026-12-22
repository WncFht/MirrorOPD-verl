# OPD 与 SFT 的正确率平台

[独立研究笔记 PDF](outcome-response.pdf)与 [LaTeX 源文件](outcome-response.tex)讨论更强的教师为什么可能教出分数更低的学生。第 1、2 节看能力平台，第 3 至 8 节推导条件监督和任务响应，第 9 至 11 节核对旧指标与跨域证据，第 12 至 14 节给出实验和数据边界。假说仍需跨家族验证，真实训练不满足自由序列自然梯度的假设。

## OPD 吸收了哪些解题步骤

[第三份研究笔记](content.pdf)与 [LaTeX 源码](content.tex)把平均正确率、逐题强项和解答开头的计算分开。在两批在线 R1 历史回答中，即使四方都答对，跟不同教师学习的学生也更常与各自教师写出相同的整数等式。统一部分英文写法、匹配回答长度后，640 步的区间包含零。局部等式不能识别整套算法。[外部研究对照](../../literature/opd/2026-12-16-OPD学习内容与迁移证据.md)和[论文定位表](../data/outcome-response/content/works.csv)给出证据与分歧。

- [输入索引](../data/outcome-response/content/sources.csv)对应 59 份历史回答，合计 162,480 答。固定 64 步、在线 480 步和另批 640 步使用各自原始评测。与第二份笔记的历史回答重合。raw 中保留题目哈希或编号、判题字段、长度与提取结果，不包含回答全文。
- [真实配对与交换配对](../data/outcome-response/content/swap.csv)中的 own_swap 为同题真实配对减交换配对，other_q 为同基准不同题的相应差，net 为前者减后者。各任务等权，独立采样编号配对。[按任务拆分](../data/outcome-response/content/swap_tasks.csv)与[逐题删除区间](../data/outcome-response/content/calibration.csv)使用 0 到 1 尺度的相似度做差，正文乘以 100。length 单独采用以 2 为底的长度对数内积。teacher_repeat 与 student_repeat 各用同一对模型的不同回答估计可重复差异，ratio 是 net 除以 teacher_repeat 的线性投影系数，minus_strict 为相对严格成败斜率的配对差。
- [五位教师排列](../data/outcome-response/content/assignment.csv)及[匹配矩阵](../data/outcome-response/content/matching.csv)记录固定前缀对照。inclusive 统一常见英文和符号，verified 仅用符号，first3 仅保留前 1,024 词元中至多三个题面和标准答案未出现过的不同数字串。arithmetic1024 仅匹配算式片段，可能截取到相邻项，filtered 保留部分加乘除，均不保证等式正确。tools 为 16 类方法提及。
- [四个不同采样编号](../data/outcome-response/content/distinct.csv)及[组内共用编号](../data/outcome-response/content/controls.csv)均只比较同题，未扣异题项。后者两个学生共享一个编号，两位教师共享另一个编号。前者的 correct_close_lengths 指四方都正确且学生之间、教师之间的长度之比分别不超过 1.25。retained 是按原任务和题目权重计的保留质量。条件选择只作敏感性检查。
- [作答时限与对应](../data/outcome-response/content/deadline.csv)、[逐模型正确率](../data/outcome-response/content/success.csv)与 [8K 相对全程的配对差](../data/outcome-response/content/early_minus_full.csv)对原始生成重计分。[斜率图](../data/outcome-response/content/contrast.png)与[时限图](../data/outcome-response/content/deadlines.png)由这些表绘制。[AIME24 例题](../data/outcome-response/content/example.csv)、[逐次记录](../data/outcome-response/content/example_slots.csv)和[符号与英文写法](../data/outcome-response/content/notation.csv)均为事后抽查。

从 examples/mirroropd/docs 执行下列命令可复算。若直接从存档回答重新提取特征，在第一条 Python 命令增加 --extract 并将 raw 指向新的输出目录。编译在本页目录执行 `tectonic content.tex`。

```bash
export OPENBLAS_NUM_THREADS=1
scripts=../research/studies/teacher_transfer/plateau
raw=../../../../mirroropd_store/analyses/opd-content-20261216/raw
work=$(mktemp -d)
python3 "$scripts/transfer_content.py" --raw "$raw" --out "$work"
python3 "$scripts/content_controls.py" --raw "$raw" --out "$work"
python3 "$scripts/content_budget.py" --raw "$raw" --out "$work"
python3 "$scripts/content_checks.py" --out "$work"
MPLBACKEND=Agg PYTHONPATH=../../../../dotfiles/.agents/skills/figure-viz/assets/mpl python3 "$scripts/content_figure.py" --out "$work"
```

## 师生配对、评测协议与重加权检验

[第二份研究笔记](projection.pdf)及 [LaTeX 源码](projection.tex)在同一策略偏移预算下推导 RL、OPD 与 SFT 的公共上界，检验只改变成功赔率、只调整 wait 和逐词温度三个假说。[R1 轨迹](../data/outcome-response/projection/wait.png)使用原有三项数学评测，与下述新协议分开。新协议尚未用于 GPU 推理。

### 配对与权重

[42 对师生](../data/outcome-response/projection/pairs42.csv)共 [50 个输入条件](../data/outcome-response/projection/conditions50.csv)。Qwen3-1.7B 的思考、非思考和两种 2507 模板分别计行。旧表排除了三个 Polaris 条件，余下 47 行里 41 行以 u320 为主。新确认独立重放的 R1 学 DeepCoder 与旧表排除的 Qwen 学 Polaris-4B 都有 u320 权重，横向可测 43 个条件，涵盖 36 对师生。固定前缀实验训练池 320 题，batch16、reuse16、H1024。u640 和 u1280 涉及重访，不能按同量新题解释。

- [94 个固定前缀导出](../data/outcome-response/projection/fixed94.csv)包含不同步数、备用分支和附录对照。46 个 u320 导出中的额外三份为 e3 的另一分支与两种模式的 RLVR-GSM8K。后两者沿用[附录定位](../../experiments/teacher-transfer/appendix/qwen3-rlvr-gsm8k.md)。
- [u160 原生快照](../data/outcome-response/projection/native160.csv)按应用更新步数、训练配置及八分片文件身份核对。列表涉及 runs、research-evidence 与外部模型库中收集到的 793 个 actor 路径。49 个 u160 目录中一份为硬链接副本。另列[可直接找到源回执的 u160 HF 导出](../data/outcome-response/projection/u160.csv)和[在线轨迹](../data/outcome-response/projection/online_checkpoints.csv)，它们与原生快照有重叠。
- [几何实验 17 个检查点](../data/outcome-response/projection/geometry17.csv)是单独的在线实验。[原始模型清单](../data/outcome-response/projection/versions.csv)含模型 revision 与子目录。Qwen3-4B 两个 2507 版本的索引汇总字节均比张量载荷多 655360。已核对各分片的张量键、偏移和实际大小，保留该差异待加载复核。
- [R1 的固定前缀 RKL](../data/outcome-response/projection/r1_heldout.csv)含 u160。两条在线实验的权重每 48 步保存，u144 和 u192 是独立时刻。文件检查没有加载权重或启动训练。

### 八项评测

本节给出本轮确定的协议，后文的四域历史口径用于回顾旧表。[采样数](../data/outcome-response/projection/tasks.csv)沿用 12 月 Math5 n32 和 OOD3。MATH-500 每题 4 答，AMC23 和 AIME24/25/26 每题 32 答，LCBv5 每题 10 答，GPQA-Diamond 每题 4 答，IFEval 每题 1 答。1,648 题共 10,283 答。先按题平均再按任务汇总。主表报自然结束且判对，附原判分、终止原因、可解析率、长度与支持的 pass@k。数学五项等权，跨域分别报告。

[协议配置](../data/outcome-response/projection/protocol.json)使用温度 1、top-p 0.95、top-k 关闭、seed 42，重复停止沿用原配置。预留 4096 提示，主档最多生成 32768，IFEval 为 8192。旧通用评测池默认窗口只有 32768。新主档须在显式离线配置中设 max_model_len 为 36864。12 个受教师上下文限制的 u320 条件将学生、教师和终点同时改用 28672 回答上限，总窗口 32768。跨档比较统一按 28672 内成功另报。不得将旧 24576 回答直接计作 32K。

[模板检查](../data/outcome-response/projection/templates.csv)、[词表映射](../data/outcome-response/projection/vocab.csv)和[加载器检查](../data/outcome-response/projection/loader_check.csv)覆盖七种实际输入条件。每个条件按共同学生输入比较三方，2507 控制按对应教师模板。Llama 使用原 off 系统消息及固定日期。共用模板的教师分数不能替代原生能力。首次生成前应验证模板、答案通道、真实停止符及评分器。已编码题表位于共享工作区 mirroropd_store/analyses/opd-projection-20261216/profiles。每个输入目录的 benchmarks 子目录含两份题表。

[配对表](../data/outcome-response/projection/triplets.csv)通过 eval_id 指向[去重清单](../data/outcome-response/projection/candidate_inputs.csv)。43 个固定前缀条件共 95 个模型与协议组合。加上长程和两条 R1 在线轨迹的指定读出后为 122 个组合。此表只列候选范围。

### 统计解释

- [用词和成绩](../data/outcome-response/projection/wait_rates.csv)、[同题匹配矩](../data/outcome-response/projection/wait_tests.csv)、[学生差异及区间](../data/outcome-response/projection/behavior.csv)以 0 到 1 记录概率。early 是回答开头 2048 字符出现英文独立单词 wait 的比例。per_k 是先算每条回答的每千 token 词频再做宏平均。online480 为 Math3，online640 和 fixed64 为不同批次的 Math5。判分、温度和截断设置不跨面板合并。
- [逐前缀投影](../data/outcome-response/projection/temperature.csv)以 residual 记录未解释比例，解释比例等于一减该值。[教师拟合检验](../data/outcome-response/projection/oracle.csv)以 nat/位置记录最优参照损失减实际损失。正值表示模型拟合教师优于每个前缀独立调温并自由改变[标记词](../data/outcome-response/projection/markers.json)概率的最优参照。数据仅覆盖 30 题，不能据此估算新增能力。

## 历史评测与比较设计

主问题是相同训练预算下，教师的逐题优势在多大程度上转化为学生自己的成功概率。其次是何时停止增长，以及改动是否只影响格式、长度或采样稳定性。建议按下表分配评测。尚未提交新作业。

| 比较                                              | 要控制什么                                                                                                                                                                 | 对应数据                                                                                                                                                         |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R1-1.5B 固定前缀，初始、六位教师、六个 320 步学生 | 统一解码、原生模板、判分和题表。按域分别比较，包含 MiniMath 弱教师和 DeepCoder 代码教师。64 与 320 步部分为重放，按预算对照                                                | [13 个模型](../data/outcome-response/r1-panel.csv)、[固定状态协议](../../experiments/teacher-transfer/protocols/fixed-state.md)                                  |
| 同一初始化随预算的变化                            | 先对 NT-SFT、NT-OPD、T-E3、两条 Llama 测初始、教师及 320、640、1280 步，保留其余五条验证。每条链的前后权重身份已核对，固定前缀重复训练与在线刷新分别报告                   | [十条续训链](../data/outcome-response/longitudinal.csv)、[47 个条件](../data/outcome-response/fixed47.csv)、[权重清单](../data/outcome-response/checkpoints.csv) |
| 只改变来源或监督目标                              | 对同一师生配对分别比较教师前缀硬标签 CE、教师前缀软 FKL、学生前缀教师条件抽样 CE、学生前缀 FKL 与 RKL。分别匹配题、token 和实际位移，报告计算成本                          | [历史 R1](../../experiments/rollout-policy/r1-sources.md)、[历史 Qwen](../../experiments/rollout-policy/qwen-sources.md)                                         |
| 完整监督与局部纠正                                | 对同题随机选预先划定的位置，分别由学生独立完成、教师接手一步、接手连续一段和教师完整解答，后续交回学生。使用共同总长度预算和匹配的随机位置对照。再用留出题验证真实参数更新 | [推导及可否定的预测](outcome-response.pdf)                                                                                                                       |

数学按五项等权，另列各项。跨域用 LCBv5 测试通过率、GPQA-Diamond 选择题正确率和 IFEval 整题严格通过率。四域不混成一个排名。历史记录采用[四域题表](../../experiments/teacher-transfer/protocols/online-four-domain.md)的题数和采样数，每模型 6703 答。新增比较按上方八项协议。若要与十月 Math5 直接对比，须单独匹配每题 4 答、温度 0.7、top-p 0.9、上限 31744 的原协议。注意[题面重合](../../settings/数据设置.md)，另报去重结果。

主表列固定预算下平均单次成功率及原判分，附自然结束且判对、截断、可解析率、平均长度和每千 token 成功数。报告按题配对区间。时间窗口不能以差异不显著判定等效。针对不同域，额外在独立开发题上测长度与格式。对数学和代码固定一个分层面板，初始学生的分组采样与评分采样分开，建议每题另取 16 次评分，比较 avg@16 和 pass@1、4、16，并用同一批回答统计按时成功。原始题表需要重新按各模型的模板和分词器编码。当前通用题表含 Qwen 格式的 prompt_ids，不可直接传给 R1 或 Llama。

## 使用复算表

- [逐教师和分层准确率](../data/outcome-response/scores.csv)、[配对差和差中差](../data/outcome-response/contrasts.csv)、[逐项留出](../data/outcome-response/omit-task.csv)与[逐题投影](../data/outcome-response/projection.csv)使用百分数、百分点或乘 100 的矩。J、P、Q 分别为 JustRL、Polaris、Qwen 4B，后缀 S、T、S0 分别为当前学生、教师及冻结初始学生来源。混合来源记号见历史报告。source-effect 为 S 减 T。raw 为原评分，strict 还要求自然结束，strict8 仅计原回答中不超过 8192 token 且自然结束的正确回答。投影的分母在重抽中出现非正数时留空。
- [训练窗口](../data/outcome-response/windows.csv)和[窗口变化](../data/outcome-response/window-changes.csv)中 variance_x100 为题内成功方差乘 100。[320 步开发集](../data/outcome-response/dapo320.csv)与 640 步终点题库不同。
- [八项得分](../data/outcome-response/domains.csv)中的比率为 0 至 1，GPQA 的 parsed 按显式答案规则复算。[八项配对差](../data/outcome-response/domain-contrasts.csv)为百分点。跨分支的同题编号共同重抽，未估计训练或教师抽样方差。
- [梯度相干度](../data/outcome-response/coherence.csv)、[CKA](../data/outcome-response/cka.csv)、[配对几何](../data/outcome-response/geometry.csv)和[秩相关](../data/outcome-response/geometry-associations.csv)诊断学习过程。几何分析的结果变量是固定题库 RKL 降幅或残差。
- 归档表包含[谱与向量交换](../data/outcome-response/spectrum-versus-frames.csv)、[拟合方向余弦上限](../data/outcome-response/historical_span_capture.csv)、[FP32 小样本](../data/outcome-response/gradient-transfer-fp32-subsample.csv)、[吸收](../data/outcome-response/model-absorption.csv)和[小模型结果](../data/outcome-response/toy-summary.csv)。

## 复算

在 examples/mirroropd/docs 运行下列命令。原始记录依赖共享工作区。源码位于`研究目录` (`ff7b2ecd0:examples/mirroropd/research/studies/teacher_transfer/plateau/`)。绘图使用 figure-viz 的 fvstyle 模块。编译在本页目录执行 `tectonic outcome-response.tex`，使用同目录的矢量图。

```bash
export OPENBLAS_NUM_THREADS=1
scripts=../research/studies/teacher_transfer/plateau
work=$(mktemp -d)
python3 "$scripts/extract_response.py" --out "$work/inputs"
python3 "$scripts/outcome_response.py" --inputs "$work/inputs" --out "$work/tables"
python3 "$scripts/response_domains.py" --inputs "$work/inputs" --out "$work/tables" --extract
python3 "$scripts/response_projection.py" --inputs "$work/inputs" --out "$work/tables"
python3 "$scripts/response_identities.py"
python3 "$scripts/response_checkpoints.py" --out "$work/tables"
MPLBACKEND=Agg PYTHONPATH=../../../../dotfiles/.agents/skills/figure-viz/assets/mpl python3 "$scripts/response_figure.py" --out "$work/tables"
```

清单的路径相对共享工作区。HF 只校验分片、张量名、偏移和大小，FSDP 只校验模型分片计数及大小。readout_match 指相同分支、步数且固定评分文件逐字节一致。scores 只表示对应位置找到历史评分，空值表示未纳入该项检查。不能由导出文件推断优化器状态可恢复。
