# Agent Note: 以 compact 梯度效用选择非连续监督位置

Status: proposed

选择：先在冻结轨迹上校准输出头梯度 sketch，再接入 detached token loss mask；保留完整 causal context，避免逐 token backward、整词表梯度落盘与新建一套训练器。依据见[文献调研](../../../../docs/literature/learning-signal/token-gradient-selection.md)和[数学建模](../../../../docs/theory/token-gradient-mask.md)。本提案尚未实现训练功能、未测 Qwen 对齐质量或 GPU 性能。

这独立于[在线 signal 停止](2026-11-29-Signal停止与Chunk资源边界.md)：后者决定哪些请求继续生成，本提案只决定完整轨迹上哪些位置接受监督，不替代其 request/KV/版本和 GPU 生命周期合同。与[Prefix 加权](2026-11-20-Prefix加权统一接入.md)共用逐位置权重思路，但不能复用物理截短输入的 prefix view；两份提案互不完整取代。

## 当前源码给出的入口和限制

- `verl/trainer/distillation/numerics.py` 的 `mirror_logits_rows`、`centered_vjp` 已给出当前 MDPO 的 RKL logit 梯度。新的特征必须使用同一归一化、target、支持集和数值路径，不能拿 CE 的 p−q 代替。
- `verl/workers/engine/fsdp/transformer_impl.py` 的 `_full_vocab_output` 从 loss mask 取预测行，并严格核对 `teacher_positions`；这提供选择监督行的入口，但也意味着新 mask 改变后必须同时重索引 teacher hidden/positions。当前不能宣称稀疏 mask 已可直接运行。
- `verl/trainer/distillation/prefix_selection.py` 的 prefix view 实际切短 input/response/position IDs，且要求连续 response。非连续 mask 不能调用这条裁剪路径；response mask 保留原始有效回答范围，loss mask 单独表达监督。
- `_train_full_vocab` 已有 full-vocab state weights/归约入口。要核对 skip rows、全局分母、实际更新计数及指标，不能仅在统计后乘个 mask，仍对所有行做昂贵 head backward。

这些是本次源码走读事实；本次没有更改这些文件来实现 token mask。

## 先实现测量，不把 proxy 当真值

复用已保存的完整 token IDs、teacher hidden、prompt 身份和对应 student checkpoint，保持当前 HF/behavior 身份说明。现有 P/Z/R/KL/Top16 标量不足以恢复参数对齐；新特征需要模型重评分。

在小样本上获得输出头精确分数，并用 CPU/小模型 full-parameter JVP 或中心差分验证参照。不能在实际 FSDP 权重上未经恢复验收进行原地扰动。跨 prompt 分 fold，候选和参考共享投影种子；同 prompt 的多个回答不跨 fold。测 sketch 维数、种子、头与 backbone 对齐误差，以及 exact ranking 的 sign/rank/selected-set agreement。

候选 fast path 在现有分块 scorer 中累计 projected residual 和 projected hidden，只输出 compact features 和标量，teacher hidden 继续复用既有缓存。行 RKL 未完整归约前，用理论页的两个累加量延迟中心化，不额外物化 N×V 概率或逐 token 参数梯度。FP32 归约和 rank 间 reference sum/count 需要明确；特征可分块写 CPU，但不预先承诺无传输开销。

全局 K 应按 logical optimizer batch 定义，而非 microbatch。每 rank 只提交 local top-K 候选分数和稳定 global position ID，合并后按 score、trajectory ID、position 打破并列，广播选择结果；top-K 容量与通信仍需计入成本。可选分位数近似属于不同误差路径，不能静默替换精确预算。

## 训练合同

冻结选择 mask 后使用普通 token-mean RKL，首轮固定 K。prompt/padding 永不参与选择；保留完整输入与 position IDs。teacher hidden、teacher positions 和 student loss rows 用同一 stable index 重建。单 rank 空选择仍保持 collective 一致；全局空 batch 跳过 AdamW，包括 decay 和 applied-update 计数。

第一轮与已有 reuse16 对齐，每 outer 选择一次；记录 mask age，抽样审计 inner0 与后续更新的符号翻转，再决定是否值得刷新。保存 student/teacher revision、outer、inner、optimizer_step_before、target、reference 定义、fold IDs、投影种子/维数、归约和选择预算。selection schema 独立于 prefix schema：至少包括 retained count、最晚选择位置、分桶覆盖和监督间隔，不把它压成单一 prefix length。

不要从输出头 sketch 声称 Adam-aware；若后续加入 Adam 预条件，需要单独给出其近似对象和实际位移核验。绑权 embedding 也需标明 output 分支特征并不包含输入分支。

## 真实备选与代价

全参数逐 token backward 最直观，但长期训练成本不可接受；只用于小模型基准。全参数 JVP 理论上一次得到所有方向导数，但 FlashAttention、自定义 fused head 和 FSDP 的 forward AD 尚未验证，暂不作为生产依赖。head 精确内积省去 backbone per-token backward，仍有大矩阵和二次 head 扫描成本；compact 双侧 sketch 可减少存储与通信，但引入排序误差且只反映输出头空间。

先用范数/excess-loss/Top16 等标量更便宜，但没有参数方向信息，应保留为基线，而不把它们重命名为 alignment。任意 loss mask 通常保留 backbone 的大部分计算；若目标是显著 rollout 加速，需要独立的在线停止或请求采样设计，不能从本提案中推断。

## 可观察验收

1. CPU RKL 导数、解析头梯度、JVP/差分和分块 sketch 恒等式通过；相应脚本和理论定义一致。
2. 小模型 GPU：全保留与原 full 的 loss、gradient 和 applied updates 一致；非连续 mask 与手算参考一致；多 microbatch、DP/序列并行、空 rank/global empty、teacher alignment 和恢复重跑覆盖。这里列的是后续实现验收，当前未通过。
3. 冻结真实 Qwen batch：记录头/full-parameter 和 sketch/exact 的差异，以及相同 K 的 mask 分布；若排序/符号无法稳定，先改估计器，不启动长 sweep。
4. 小规模训练对比 Full、R512、随机同量、随机位置分布匹配、norm-only 和 alignment。使用相同 actual optimizer updates，分别报告相同 token 预算和墙钟；记录选择、评分、head、backbone、rollout 和总 outer 成本，剔除重复计时。
5. 任务正确率、固定 heldout RKL、逐 bench 评测 cap、自然结束状态和 EOS 校准共同报告；选择参考不用最终 heldout。没有这些观察，不声称解决长度失控或优于已有截断。
