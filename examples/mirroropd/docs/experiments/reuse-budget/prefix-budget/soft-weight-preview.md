# P / R 指数权重：完整旧轨迹上的离线预览

[专题入口](README.md) · [信号定义与离线等量比较](signal-comparison.md) · [实际软权重训练结果](reweight-analysis.md)

图中的轨迹来源是 JustRL 初始离线批与 Qwen full5 诊断；它们用来理解参数曲线，不能替代 R512 训练后的逐 outer 实测。

## Teacher-P 指数软权重：B512 的逐回答预览

P 对照不选择训练 prefix，而是对完整 response 的原 OPD token loss 乘上冻结软权重。定义实际 token 的成本与排除当前 token 的累计量：

\[
c_t=[-\log q_t(y_t)-H(q_t)]_+,\qquad P_{t-1}=\sum_{i<t}c_i,\qquad
w_t=\exp(-P_{t-1}/512),\qquad
L=\frac{\sum_{t\in\mathrm{valid}}\operatorname{stopgrad}(w_t)\ell_t^{\mathrm{OPD}}}{N_{\mathrm{valid}}}.
\]

首个 response token 权重为 1，当前 token 的异常从下一个位置开始降低权重；权重不会因后续正常 token 恢复。不除以权重总和、不设权重下限，也不再次给 advantage 加权。这里两组历史配置的 OPD 均为全词表 RKL，直接复用其逐行 loss 和梯度权重路径。完整生成、完整上下文和原 response mask 均保留，EOS 若实际生成也使用同一规则，并未额外提高结束监督。

![JustRL 与 Qwen 的 B512 原始逐回答权重曲线](figures/teacher-excess/teacher-excess-b512-weights.png)

每条线是一条实际回答，横轴是绝对 token 位置，没有按 token 或回答求均值。上排是权重，下排直接计算 `−P_previous/(512 ln 10)`，用于显示极小权重的数量级，不是给权重加 epsilon 后取对数。JustRL 使用前述初始 48 条轨迹，Qwen 使用独立 full5 的五批各 64 条轨迹；Qwen 的 outer 编号表示该诊断运行的采集时点，不是软权重训练已完成的 outer。

| 轨迹来源      | 末 token 权重中位数 | 末 token 权重最小值 | 权重总量 / 原 token 数 | 末权重 <0.01 的回答 |
| ------------- | ------------------: | ------------------: | ---------------------: | ------------------: |
| JustRL 初始批 |             0.00215 |            2.75e−11 |                 17.32% |               30/48 |
| Qwen outer1   |             0.26325 |             0.00311 |                 47.05% |                1/64 |
| Qwen outer2   |             0.08824 |             1.00e−9 |                 20.21% |               21/64 |
| Qwen outer3   |             0.12136 |             5.05e−8 |                 23.07% |               21/64 |
| Qwen outer4   |             0.08963 |             5.75e−6 |                 24.78% |               16/64 |
| Qwen outer5   |             0.11585 |             2.55e−5 |                 25.77% |               21/64 |

**B512 会产生明显的长度偏置，长回答尾部可能被强烈降权。** P 没有扣除 teacher 的正常采样背景，因此即使局部偏移不持续增大，权重也会随累计成本下降。这个 B512 不能解释为 R512 的等强度软化；它们累计的原语不同。`sum(w)/N` 是 loss 的权重总量比例，不是保留 token 比例、ESS、实际梯度缩小倍数或时间收益；完整上下文的 backbone 与 rollout 成本依然存在。未归一化时，质量筛选效应与整体优化强度变化同时存在，解释结果需结合权重总量、梯度与实际更新读数。

实现入口为 `full_vocab.teacher_excess_budget: 512`，默认 `null`。每批已有 teacher forward 额外做一次分块 head 归约，保存 response-layout FP32 权重；reuse16 期间固定，heldout 不加权。执行边界、等价计算和性能核验见[Teacher excess 软权重](../../../archive/engineering/architecture-snapshots/prefix-execution.md#teacher-excess-软权重保持完整上下文)。两组沿用的 pair 为 JustRL 与 Qwen3-4B-Instruct-2507 pair，均从原始 student、新 optimizer 启动，沿用 batch64、reuse16、10 outer/160 更新、lr1e−6、seed42、训练 response cap16384 和每次更新的固定 initial256+teacher64 readout；不续训已有 checkpoint。两库 panel SHA256 分别保持 `cee95fa52acb26b31d20036d556713bd3c95d966c0fee609adcc3f50a72abf7b` 与 `87abc87c75e21f4e77503b28a6bf7d72b0e5abf172087d8da13057042c6a35ff`。

这些数值全部是旧完整路径上的 P 离线预览，P 没有对应训练结果；已完成的是后文的 R 软权重训练。新训练后的 on-policy 路径会改变，不能把预览的尾部权重当作未来各批的固定预测。[预览逐回答证据](data/teacher-excess/teacher-excess-b512-weights.json)保存源文件 SHA256、末端权重分布及逐回答权重总量。

## 扣背景预期异常 R：B512 软权重

已完成的训练采用 R 指数权重；前面的 P 保留为同一批轨迹的离线对照。令 teacher 分布为 $q_i$，真实 rollout 分布为 $r_i$，在实际 prefix 上定义

\[
u_i(v)=[-\log q_i(v)-H(q_i)]_+,\quad
c_i=\left[\mathbb E_{r_i}u_i-\mathbb E_{q_i}u_i\right]_+,\quad
w_t=\exp\left(-\sum_{i<t}c_i/512\right).
\]

先在整个词表内求两分布的期望差，再取正，不能换成逐 token 取正后的期望差。首 token 权重为 1，当前成本只影响后续位置；完整上下文、有效 token 分母、冻结 reuse16 和不归一化规则与 P 相同。$r_i=q_i$ 时 R 为零；这是相较 P 扣除正常采样背景的性质，不是 teacher 监督可靠性或无偏梯度的保证。持续微小正偏移仍会累计，偏向 teacher 常见 token 的另一方向失配也可能不收费。

![同一路径上的 P 与 R 指数权重](figures/teacher-excess/teacher-excess-r-b512-weights.png)

每条彩线为一条回答的 R 权重，灰线为相同输入轨迹的 P 对照；上下排分别为权重和直接计算的 log10 权重，轴自适应，不平滑、不对路径或 token 求平均。输入仍为 JustRL 初始 48 条与 Qwen full5 每批 64 条，不能解释为软权重训练后的轨迹。

| 轨迹来源      | P 末权重中位数 | R 末权重中位数 | R 末权重最小值 | R 权重总量 / 原 token 数 |
| ------------- | -------------: | -------------: | -------------: | -----------------------: |
| JustRL 初始批 |        0.00215 |        0.10161 |        4.21e−5 |                   35.82% |
| Qwen outer1   |        0.26325 |        0.33356 |        0.01045 |                   52.00% |
| Qwen outer2   |        0.08824 |        0.16756 |        2.90e−8 |                   24.77% |
| Qwen outer3   |        0.12136 |        0.20132 |        2.05e−6 |                   28.11% |
| Qwen outer4   |        0.08963 |        0.17517 |        9.13e−5 |                   31.13% |
| Qwen outer5   |        0.11585 |        0.18745 |       0.000611 |                   31.91% |

R 在这些输入上比 P 衰减更温和，JustRL 的差异尤其明显；这不是逐位置必然满足 $R\le P$ 的定理，实际 token 的抽样会使二者交叉。Qwen 长回答的极小末权重仍存在，B512 没有消除所有长度效应。表中的权重总量只描述目标缩放，不代表删 token 或梯度范数。

设置 `full_vocab.teacher_excess_budget: 512`、`teacher_excess_signal: r`。R 必须取得 rollout 分布的全词表期望；当前训练实现只支持单一 current 模型、更新前新鲜完整轨迹、温度 1、top-p 1、无 top-k/min-p 截断及无 repetition penalty，并保留各自历史 forward 与 rollout 的非法 token mask。Qwen 使用 vLLM-aligned；JustRL 的 Qwen2 使用 native，现有 aligned 实现只支持 Qwen3，因此 JustRL 的 R 是更新前 native 分布对真实 rollout 分布的近似，不能视为精确行为期望。两组原设置满足上述采样条件；不支持的变换明确拒绝，不把未经变换的 student 冒充真实 $r_i$。训练前读取 teacher hidden，额外进行一次 student 只读前向和两侧分块 head 投影，复用已有 paired Triton 归约。每批保存权重、总成本、末权重、权重总量与重算 action logprob 的偏差；后续 16 次更新不重算。aligned 重算与实际 vLLM 仍可能存在数值差异，action logprob 误差不等价于全词表逐位一致，因此记录 `behavior_verified: false`，不把旧诊断数据称作精确行为概率。

本轮两组 R512 与前述固定 heldout、10 outer/160 更新、原初始化和优化器设置一致。CUDA 验证已通过，JustRL R 软权重已完成 160 次更新，最终 initial256 / teacher64 RKL 为 0.00588 / 0.00500；Qwen 也已完成 160 次更新，最终两 bank RKL 为 0.27775 / 0.31347；优于 full，但落后于 R512、R1024 硬截断和 Top16。与 full、各预算硬截断及 Qwen Top16 的[相同 outer heldout RKL 对照](reweight-outer-comparison.md)单独列出两个 bank，只使用实际观测的 outer 末读数，并附可刷新生成器。预览的输入 hash 与逐回答数据见[R 证据](data/teacher-excess/teacher-excess-r-b512-weights.json)；P 预览独立保留。

## 复算

P 与 R 两种预览命令、输入哈希和绘图源码见[复算与证据](signal-comparison.md#复算与证据)。只读取已保存数组，不重新生成或训练。
