# Power25/reuse16 的 16K 与 96K token budget 测速

学生 Qwen3-1.7B、教师 Qwen3-4B-Instruct-2507，full-vocab reverse KL，Power25 未归一化，batch64、8 卡、每卡 8 条响应。每条件 4 个 outer，每批 16 次更新；首 outer 预热，后三个 outer 纳入统计。

只改变 actor token budget：16384 与 98304；每卡配置上限为 90112 tokens。96K 必须核验全部 8 卡每次更新恰好 1 个 microbatch，否则不报告成功。关闭 heldout、任务评估和 checkpoint 保存；通过普通 4-outer 循环结束，共核验 64 次成功更新。旧尝试在配置校验处失败，不是 OOM。

两条件独立训练，使用相同 seed、prompt 顺序和计算路径；模型轨迹可能分叉，不是同一批固定响应的严格配对测速。首个 update 与后续 15 个分开统计。worker 计时包含同步后的前反向、优化器和梯度通信；RPC 是 driver 观察到的端到端 update 耗时。

执行产物：仓库根目录 `runs/power25-token-budget-rerun-20261127-bsud-quicksilver-glrm-7`。

## 执行状态

两条件训练均正常退出，测量证据已完整核验。原队列任务在生成报告时因训练环境缺少 matplotlib 而失败；使用 CPU 分析环境重新生成报告，无需重跑训练。原队列 failed 收据保留，恢复记录见运行目录的 `postprocess-recovery.json`。

## 测量结果

| Budget | Rollout 秒 | 首 update RPC 秒 | 后续 update RPC 秒 | Rollout/后续update | 峰值 allocated GiB |
| ------ | ---------: | ---------------: | -----------------: | -----------------: | -----------------: |
| 16384  |      88.43 |             5.65 |               5.64 |              15.69 |              12.07 |
| 98304  |      89.70 |             5.98 |               6.19 |              14.49 |              21.09 |

![Rollout 与 update 成本](full-vocab/figures/token-budget-timing.png)

16K/96K 的后续 update RPC 耗时比为 0.911；大于 1 表示 96K 较快。这包含不同自然响应带来的工作量差异，不单独归因于 microbatch 数量。

纳入统计的响应平均长度分别为 4155.8 与 4353.6 tokens；96K 长 4.76%。16K 在四个 outer 的每卡 microbatch 数依次为 1、2、3、3；96K 全程为 1。减少 microbatch 未在本次自然轨迹比较中带来端到端加速，不能据此判定同一批响应下也没有收益。

| Budget | 首 update worker 秒 | 后续 update worker 秒 | 峰值 reserved GiB |
| ------ | ------------------: | --------------------: | ----------------: |
| 16384  |                4.23 |                  4.26 |             13.45 |
| 98304  |                4.17 |                  4.34 |             23.38 |

worker 耗时取每次更新最慢 rank，再在对应更新集合求均值；显存为 actor worker PyTorch allocated/reserved 峰值，不等于整卡含 vLLM、教师与其他分配的峰值。两条件各 64 次实际 optimizer 更新，无跳步，已记录的 loss 与梯度范数均有限。

## 阶段耗时与长尾

| Budget | Outer | Teacher forward 秒 | Teacher transfer 秒 | Weight sync 秒 | 请求最短/均值/最长秒 |
| ------ | ----: | -----------------: | ------------------: | -------------: | -------------------- |
| 16384  |     2 |               2.04 |                0.89 |           1.04 | 1.87/38.99/85.60     |
| 16384  |     3 |               1.66 |                0.87 |           1.28 | 3.61/52.09/88.68     |
| 16384  |     4 |               1.66 |                0.87 |           1.13 | 1.62/48.32/87.52     |
| 98304  |     2 |               1.58 |                0.89 |           1.16 | 2.12/42.28/86.30     |
| 98304  |     3 |               1.74 |                0.99 |           1.15 | 4.18/52.06/88.12     |
| 98304  |     4 |               1.84 |                0.94 |           1.09 | 2.84/53.72/88.43     |

全量逐 rank microbatch 计数、64 次 worker 最大耗时、allocated/reserved 峰值与逐 outer 阶段耗时保存在 `summary.json`。请求仅报告实际记录的 min/mean/max，不推测p95/p99；同步通信包含在worker更新耗时中，不能把weight sync 当成梯度通信独立耗时。

## 结果分析与下一步

96K 后续 update RPC 较 16K 慢 9.8%，但 worker 内部耗时只增加 1.9%。两条件 RPC 均值减去最慢 rank worker 均值的差分别为 1.38 和 1.85 秒。这说明端到端差异并非都出现在已计时的前反向和优化器区间；差值可能包含 RPC、数据搬运、参数 offload 与调度等待，现有计时无法继续归因，也不能把它全部称为通信。

单 microbatch 主要减少拆批、重复调用等开销，不会消除有效 token 所需的计算；较长响应还会增加 attention 工作量，不能仅按总 token 数线性校正。两条件只测三个稳态 outer，且没有固定相同响应，因此目前支持的结论是 96K 可运行、显存成本更高，本次自然轨迹下没有观察到加速；尚不足以确定同工作量下的 microbatch 收益或统计显著性。

对 reuse16，rollout 虽然约等于 15 次单独 update，16 次 update 累加后也占据接近一半的总成本。按实测 rollout 加一次首 update 及 15 次后续 update 的简化模型：

| Budget | Rollout+16 次 update 秒 | 每次 update 摊销秒 | Rollout 占比 | 同成本假设下 reuse1→16 吞吐倍率 |
| ------ | ----------------------: | -----------------: | -----------: | ------------------------------: |
| 16384  |                  178.65 |              11.17 |        49.5% |                            8.43 |
| 98304  |                  188.54 |              11.78 |        47.6% |                            8.12 |

这个倍率是复用已测阶段成本的估算，不是另跑 online 基线的测速，亦不表示达到相同精度的加速。简化模型不额外包含 teacher、weight sync 等 outer 阶段；这些阶段已在上表单独报告，rollout pipeline 本身已含采样长尾。提高 reuse 后，update 成本会成为更大的优化目标。

下一项能识别原因的测速应固定同一批真实 rollout、teacher payload 和模型/optimizer 起点，两种 budget 采用相同计时边界并交替执行，分别记录前向、反向、optimizer、offload 和 RPC 等待。先核验更新前 logprob 与有效 token 一致，再比较多次预热后的分布；本报告不自动追加 GPU 任务。
