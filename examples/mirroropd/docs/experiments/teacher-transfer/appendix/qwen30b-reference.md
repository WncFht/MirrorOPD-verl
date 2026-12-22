# Qwen3-30B-A3B-Instruct-2507：原生模板验证与配对检查

核对日期：2026-10-28。原生模板五集 10,080 条回答、旧前缀 AIME25 对照 480 条回答均已完成，服务和判分失败数为 0。该评测使用冻结教师，不包含 E54 续训。

模型本身可以正常生成，原生模板下数学正确率高、长度触顶少。E54 使用的 Base 空思考段并非该 MoE checkpoint 的原生前缀；配对检查观察到角色起始符泄漏和空答，不能称为完全无影响。但旧前缀下的独立 teacher 生成也没有出现 E54 student 那种大规模长度膨胀，模板与蒸馏动态的交互仍需短程训练对照。

## 1. 模板与模型核验

官方模型卡说明该版本仅支持 non-thinking，使用自带 chat template 即可，`enable_thinking=False` 不再必需。它与早期同时支持 thinking/non-thinking 的 Qwen3 不是同一模板合同。[^model]

原生输入末尾为：

```text
<|im_start|>assistant\n
```

E54 实际采用 Base tokenizer 并设置 `enable_thinking=False`，末尾多出：

```text
<think>\n\n</think>\n\n
```

额外部分为 4 个 token：`[151667,271,151668,271]`。训练 teacher 接收 student 的 token 前缀，不会再次自动套用自己的模板，因此在 MoE 的 tokenizer 上单独设置该开关并不能消除训练输入里已经存在的四个 token。

核验结果：

- 630 道题的原生 tokenizer 渲染与项目 token builder 完全一致；最长提示 799 token，没有提示截断。
- 对 30B 自己的 tokenizer，传入或省略 `enable_thinking=False` 的结果逐题相同；Base 模板则多出上述四个 token。
- 八卡原生 vLLM 与 HF 在 17 个固定前缀上的贪心下一 token 均一致。这是选定位置的交叉核验，不是全分布或 shared-sync FSDP 等价性证明。
- 两个 EOS ID 的强制停止检查均通过。正式原生验证的 10,065 条非截断回答全部以 151645 结束；未观察到 EOS 后继续生成。
- 原生验证没有生成 think 标记、额外角色起始符或空白回答。

## 2. 评测与资源设置

使用本项目完整五集与数学判分器，题目及答案处理见[数学验证协议](../../../settings/验证设置.md)。原生模板每题 16 次、共 630 题；对照只复测全部 30 道 AIME25，每题 16 次。回答 seed 按原五集的稳定题号及 sample index 推导，AIME25 两臂逐条一致。

| 参数                    | 设置                                                             |
| ----------------------- | ---------------------------------------------------------------- |
| 模型                    | 本地 Qwen3-30B-A3B-Instruct-2507，BF16，冻结                     |
| 硬件与拓扑              | 8 张 H800，TP2 × DP4                                             |
| 每副本 / 客户端并发     | 64 / 256                                                         |
| 显存预算 / token budget | 0.88 / 8,192                                                     |
| 总上下文 / 最大回答     | 32,768 / 31,744 token                                            |
| 温度 / top-p / top-k    | 0.7 / 0.9 / -1                                                   |
| 重复 / presence penalty | 1.0 / 0.0                                                        |
| 引擎                    | vLLM，CUDA Graph，prefix cache                                   |
| 判分与聚合              | 项目数学 scorer、同一 evaluation_metrics；不新增另一套准确率定义 |

官方建议的采样为 top-p=0.8、top-k=20 等；这里为与项目验证比较，保留既有采样和问题文本，也没有追加新的数学系统提示。这是本项目协议的 teacher 参考，不是官方模型卡成绩的逐项复现。[^model]

## 3. 原生模板完整结果

Mean 为每题 16 次回答的平均正确率；pass@16 和 majority@16 的含义沿用项目实现。长度单位为千 token，触顶率按实际 finish_reason=length 计算。

| 数据集   |   Mean | pass@16 | majority@16 | 平均长度 | p95 长度 | 触顶率 |
| -------- | -----: | ------: | ----------: | -------: | -------: | -----: |
| MATH-500 | 96.85% |  99.20% |      98.10% |    1.51k |    6.71k |  0.11% |
| AMC23    | 95.78% | 100.00% |      97.50% |    3.07k |    8.37k |  0.31% |
| AIME24   | 74.79% |  86.67% |      85.00% |    6.04k |   11.38k |  0.00% |
| AIME25   | 63.33% |  83.33% |      70.00% |    6.56k |   12.11k |  0.63% |
| AIME26   | 75.42% |  90.00% |      86.67% |    6.07k |   11.32k |  0.21% |

总计 15/10,080 条回答触顶，约 0.15%；不存在服务失败或丢失样本。各集可解析 boxed 格式率为 98.88%、99.69%、100%、99.38%、99.79%。平均重复 8-gram 比例为 9.81%、13.74%、17.25%、17.18%、17.35%；正常数学格式也会贡献重复窗口，这不是循环回答率。

这些结果支持“checkpoint 与原生推理路径能正常回答并结束”。它们不等价于 E54 的 teacher 在 student 生成的每个前缀上都能提供有效监督。

## 4. AIME25：只改变四个提示 token 的配对检查

两臂使用同一模型、同一题目、对应相同 seed、相同解码参数与资源设置。原生臂来自上述完整验证；旧前缀臂只增加 Base 的四个空思考段 token。服务批次组成不同，不承诺跨批形状逐 token 数值一致。

| 指标                          | 原生模板 | 旧 Base 空思考段 |
| ----------------------------- | -------: | ---------------: |
| Mean accuracy                 |   63.33% |           59.38% |
| pass@16                       |   83.33% |           86.67% |
| majority@16                   |   70.00% |           70.00% |
| 平均长度                      |    6.56k |            6.73k |
| p95 长度                      |   12.11k |           12.96k |
| 长度触顶                      |    3/480 |            4/480 |
| 可解析 boxed 格式             |   99.38% |           96.04% |
| 回答生成额外 `<\|im_start\|>` |    0/480 |           33/480 |
| 空白回答                      |    0/480 |           15/480 |

原生减旧前缀的正确率差为 +3.96 个百分点，按 30 道题配对 bootstrap 的 95% 区间为 [-1.25,+11.46]；平均长度差为 -173 token，区间约 [-554,+170]。这些区间不是训练 seed 方差，当前不足以声称稳定的准确率增益或长度改善。

但回答边界的副作用是直接观察：33 条角色标记泄漏来自 8 道题，均发生在第一个生成 token。其中 14 条实际只有 `<|im_start|>\n<|endoftext|>`，去除特殊 token 后是空答；另有 1 条空答直接结束。空答按错误计入，未过滤，也没有被算作服务失败。

### HF 独立确认边界问题

对出现空答的 `AIME25:18`，在 HF 中只改变这四个提示 token，使用冻结的同一权重：旧前缀在第一个预测位置给 `<|im_start|>` 约 37.72% 概率、总 EOS 约 9.05%；原生前缀给 `<|im_start|>` 约 3.65×10⁻²⁰，最高概率 token 是正常回答开头 `We`。这里是采样温度和 top-p 变换之前的原始分布。

该反事实不经过并行 vLLM 服务或 prefix cache，支持问题来自非原生前缀对模型回答边界的影响。它确认了一个具体模板副作用，而不是证明全部 E54 长度问题都由这一因素造成。

## 5. 对 E54 的含义与最小后续对照

MoE 本身没有表现出普遍不能结束或无法解题的现象。旧 Base 前缀确实非原生，并可诱发边界异常；然而旧前缀下 teacher 的 AIME25 平均长度仍为 6.73k、触顶仅 0.83%，远未出现 E54 student 的大量长输出。不能把独立 teacher 评测当作训练反馈机制的因果证明，也不能据此完全排除模板与学习动态的交互。

CPU 渲染核验表明，Base 的 `chat_template_kwargs={enable_thinking: null}` 在这 630 道题上可产生与 30B 原生模板相同的 prompt IDs；这是 E54 配对可执行的候选协议，不是已经证明有效的训练修复。

不全局删除 Qwen3 的空思考段：E41/E39 的 hybrid teacher 及 E43 的后训练 student 有不同的 thinking/non-thinking 合同。改变共同前缀也会改变 Base student 的初始行为，需要实际对照。

独立的生产评分核验已确认：E54 旧源码把 teacher RoPE 频率舍入为 BF16，训练端分布因此偏离原生 HF；只恢复原始频率后，四卡、36 个选定位置的平均 KL 从 0.00990 降至 5.12×10⁻¹²。保持模板、修正 RoPE 的五步短训仍复现快速长度膨胀，说明这一数值修复不足以解决训练退化。延长到第 15 步后，固定题目上有部分长度恢复，但未回到早期完成效率；reuse4 对照未改善相同更新预算的结果。工程证据与动态诊断统一见[E54 长度诊断](../../../archive/engineering/model-compatibility/2026-10-29-E54长度膨胀诊断.md#62-旧加载流程的-rope-误差)。

训练题目的长度另见[训练 cap 测量](../../../archive/engineering/model-compatibility/2026-10-29-E54长度膨胀诊断.md#4-teacher-长度与冻结续写)：原生 teacher 在 320 道随机训练题上均长 4.00k、P95 为 9.77k，约 21% 超过 7,168。真实训练 cap 对照也已完成：DAPO 子集有改善迹象，MATH 未同步改善，尚不能将长 cap 作为修复；结果与限制统一见该报告。

## 6. 性能、停止恢复与证据

原生验证生成及判分约 34.25 分钟，约 11.20k 有效 response token/s；活跃生成采样期八卡平均利用率 95.07%，采样到的单卡峰值 72.02 GiB，KV 峰值 21.59%、p95 19.85%，抢占为 0。AIME25 对照生成及判分约 7.16 分钟，抢占同样为 0。64 并发在本配置中稳定，但未做更高并发的最优性搜索。

原生任务在全部回答和分数落盘后，遇到 CPU 判分池嵌套 worker 的退出等待；仅清理已空闲的子进程后完成汇总，未重采样或改变分数。评估脚本已增加显式 finalizer，并通过真实 fallback 判分及退出测试。上述生成时间取全部回答判分完成时刻；包含收尾的评估时间另存为约 39.76 分钟，不能把退出等待当作模型推理耗时。

两个任务均正常退出，监督程序在结束和异常路径都配置了独立恢复守护；最终重新核对了物理 GPU 4–7 的四个占用 worker 及心跳。E54 训练保持停止。

- [完整结果 CSV](../../../../../../../wandb-logs/MirrorOPD-verl/analysis/qwen30b-native-fivebench-20261028/results.csv)、[配对差值与区间](../../../../../../../wandb-logs/MirrorOPD-verl/analysis/qwen30b-native-fivebench-20261028/paired-template.json)。
- [原生资源统计](../../../../../../../wandb-logs/MirrorOPD-verl/analysis/qwen30b-native-fivebench-20261028/native-resources.json)、[旧前缀资源统计](../../../../../../../wandb-logs/MirrorOPD-verl/analysis/qwen30b-native-fivebench-20261028/legacy-resources.json)。
- [角色标记样本](../../../../../../../wandb-logs/MirrorOPD-verl/analysis/qwen30b-native-fivebench-20261028/role-marker-audit.json)、[HF 边界探针](../../../../../../../wandb-logs/MirrorOPD-verl/analysis/qwen30b-native-fivebench-20261028/boundary-probe/result.json)、[候选共同前缀核验](../../../../../../../wandb-logs/MirrorOPD-verl/analysis/qwen30b-native-fivebench-20261028/shared-prefix-candidate.json)。
- `评测源码` (`ff7b2ecd0:examples/mirroropd/research/studies/teacher_transfer/qwen_teachers/evaluate_qwen_moe.py`)、`完整性核验与汇总源码` (`ff7b2ecd0:examples/mirroropd/research/studies/teacher_transfer/qwen_teachers/summarize_qwen_moe_validation.py`)。数据目录保留两臂完整压缩回答及原始 IDs、配置、GPU/vLLM 遥测和恢复记录。

W&B 原生验证与配对检查分别保留独立 run，不与 E54 训练混合。[^native][^legacy]

## 7. 与 Semi-OPD 和 TOP-D 的可比范围

### Teacher 成绩

Semi-OPD 论文 Table 1 在 Qwen3-4B non-thinking 配对下单列了同一个 30B-Instruct-2507 teacher。三项 AIME 成绩与本项目同量级；我们没有测其第四项 HMMT Feb26，不能比较四集平均值。[^semi]

| 数据集 | Semi-OPD 论文 teacher | 本项目原生 teacher | 本项目减论文 |
| ------ | --------------------: | -----------------: | -----------: |
| AIME24 |                72.90% |             74.79% |     +1.89 pp |
| AIME25 |                62.00% |             63.33% |     +1.33 pp |
| AIME26 |                72.80% |             75.42% |     +2.62 pp |

TOP-D 的主表和附录未单列 teacher 独立评测分数；表头 Teacher Model 指监督模型，下面是 student 成绩，不能拿来与本项目 teacher 相减。其 Base-1.7B 配对的标准 OPD 在 AIME24/25/26 为 8.96%/7.50%/5.94%，TOP-D 为 20.31%/17.71%/13.75%；E54 最后完整验证分别为 7.92%/5.42%/4.17%。预算、目标和评测不同，这只是结果定位，不是同协议复现。[^topd]

### Response cap 与采样

| 设置                  | Semi-OPD 论文                                      | TOP-D 论文 | E54 / 本项目 teacher 验证 |
| --------------------- | -------------------------------------------------- | ---------- | ------------------------- |
| 训练 response cap     | non-thinking 主对照 4,096；Table 1 标准 OPD 16,384 | 16,384     | E54 7,168                 |
| 验证 response cap     | 32k，Nemotron 40k                                  | 16,384     | 31,744                    |
| AIME 聚合             | avg@32                                             | avg@32     | avg@16                    |
| 验证温度 / top-p      | 1.0 / 1.0                                          | 1.0 / 0.7  | 0.7 / 0.9                 |
| 每批 prompts × 回答数 | 128 × 1                                            | 512 × 8    | E54 64 × 1                |

表内论文设置分别来自 Semi-OPD Appendix A 与 TOP-D Appendix D。[^semi][^topd] 因采样、次数和 cap 不同，当前只能说 teacher 性能没有明显掉档；严格对齐还需统一题目文本、判分、模板和采样协议。上限不代表模型应该生成到该长度；Semi-OPD 图中的 teacher 长度参考取训练题目的 128 条生成，并使用训练 cap，不能直接与本项目 AIME 验证的约 6k 平均长度比较。[^semi]

### Template 与更新次数

Semi-OPD 明确要求每个配对的两种方法共用模板、thinking 模式及训练／验证模式，但没有给出逐字序列化模板或明确的 `enable_thinking` 调用；不能据此认定其 Qwen 输入包含或不包含四个空思考段 token。该论文相关 1.7B student 为后训练模型，也不能替代 E54 的 Base 对照。[^semi]

TOP-D 作者公开代码的 Base 配方使用 student tokenizer 统一 teacher/reference 的 token 语义，`apply_chat_template_kwargs` 默认为空，入口没有强制 `enable_thinking=False`。[^topd-code] 结合本地 Base 模板核验，可推断这个公开默认调用不会追加 E54 的四个 token；这不是对论文所有原始运行模板的逐字证明，数据中题目措辞也未做全量比对。该 release 的单机默认 batch 为 128×8、验证 avg@16，与论文的 512×8、avg@32 不同，复现时必须选择明确协议。

TOP-D 论文将 512 prompts 分为 16 个不同的 32-prompt minibatch，执行一轮；E54 reuse16 对同一批 64 条轨迹反复更新 16 次，两者的数据复用含义不同。[^topd] 此外，论文的 sampled-token 优化目标不能直接等同于本项目 full-vocab reverse-KL。先验对照应保持目标和更新预算清楚，再解释性能或长度差异。

### 参考文献

[^model]: Qwen Team. _Qwen3-30B-A3B-Instruct-2507 Model Card_. 官方模型说明，2026-10-28 核对本地文件及官方页面；包含 non-thinking 模板和推荐采样设置。[官方模型卡](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507)。

[^native]: MirrorOPD-verl. _Qwen3-30B-A3B-Instruct-2507 native five-benchmark validation_. 2026，10,080 条正式回答。[W&B](https://wandb.ai/wncfht/MirrorOPD-verl/runs/gunjfq88)。

[^legacy]: MirrorOPD-verl. _Qwen3-30B-A3B-Instruct-2507 legacy empty-think AIME25 validation_. 2026，480 条配对回答。[W&B](https://wandb.ai/wncfht/MirrorOPD-verl/runs/7a2kqznf)。

[^semi]: Siyan Zhao 等。_When Do We Need On-Policy Distillation? Distilling on Offline Student Rollouts Is Often Better_. arXiv:2610.11291v1，2026。Table 1、Appendix A/B。[论文](https://arxiv.org/html/2610.11291v1)。

[^topd]: Zhengpeng Xie 等。_Trust Region Policy Distillation_. arXiv:2607.04751v2，2026。Table 3、§5.1、Appendix D。[论文](https://arxiv.org/html/2607.04751v2)。

[^topd-code]: xie-lab-ml. _TOP-D public release_. 2026，核对 commit `9a2716cba22cab508825ad3be3f78327bb8139e5` 的 Base common launcher、data legacy config、agent loop 和 chat-template helper。[固定版本配方](https://github.com/xie-lab-ml/TOP-D/blob/9a2716cba22cab508825ad3be3f78327bb8139e5/recipe/opd/run_qwen3_1p7b_base_qwen3_teacher_dapo17k_common.sh)、[发布说明](https://github.com/xie-lab-ml/TOP-D/tree/9a2716cba22cab508825ad3be3f78327bb8139e5)。
