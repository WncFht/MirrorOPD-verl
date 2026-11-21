# 从 REINFORCE-Zero 到 Full-vocab OPD：TIM、修正与代码改造

**建议先完成两侧 forward 对齐，再研究 reuse 的刷新频率；当前不要直接打开通用 rollout IS / TIS。** 共同算子原型已经在保存的真实历史上消除了已测执行差异，但可训练的 backward 和 full-vocab head 尚待集成。

本文按概念、实验、代码和改造顺序展开。[50 outer 训练与 heldout](training-heldout.md)解释训练收益；[研究代码](../../../../research/studies/execution_consistency/README.md)提供复算入口。

## 1. REINFORCE-Zero 在做什么

语言模型强化学习通常分成两个系统：**rollout 引擎负责生成答案，learner 负责根据这些答案更新参数**。生成一次长答案很慢，所以异步系统会让两者并行：learner 更新时，rollout 可能还在使用之前的参数。

这会产生两种不同的差异。

| 差异                     | 通俗解释                                 | 即使参数一样也会有吗 | 对应办法                           |
| ------------------------ | ---------------------------------------- | -------------------: | ---------------------------------- |
| 权重版本漂移，weight lag | 答案由旧模型生成，现在用新模型学习       |                   否 | 重要性采样、控制版本滞后、刷新数据 |
| 训练/推理失配，TIM       | 同一模型交给两套浮点程序，算出的概率不同 |               **会** | 两侧执行一致性，TII                |

令 $k$ 是当前 learner 版本，$v$ 是生成数据时的版本，$\mu_v$ 是实际生成引擎的条件动作分布。在固定历史和动作上：

$$
\log\frac{\pi_{\theta_k}}{\mu_v}
=
\underbrace{\log\frac{\pi_{\theta_k}}{\pi_{\theta_v}}}_{\text{权重版本漂移}}
+
\underbrace{\log\frac{\pi_{\theta_v}}{\mu_v}}_{\text{同权重执行失配}}.
$$

REINFORCE-Zero 的核心配方是：**先用 TII 消除第二项，再用普通、未截断的 token-level IS 处理剩余版本差异。** Zero 指的是同权重执行失配为零，不是学习率为零或没有策略更新。

TII 有两个组成部分：引擎内部使用 batch-invariant 算子，让一个请求的数值不随邻居和执行形状改变；训练侧再匹配这些算子的 forward。只让程序每次重复运行得到相同结果，还不够：两个程序可以分别稳定，却稳定地产生不同的概率。

### 为什么同一套参数会算出不同的数

浮点数运算有舍入。先加再舍入、分段求和后再合并、将多个运算融合后只舍入一次，结果可能不同。BF16 下这些差异更明显。矩阵乘、RMSNorm、attention 和 RoPE 都可能参与；差异经过多层网络，最后体现为 token 概率不同。

因此，TII 需要匹配实际执行算子、精度和舍入位置，而不只是数学公式一致。REINFORCE-Zero 提供的一致性流程来自 Molt；参考文档针对 vLLM 0.28，我们安装的是 0.18，本轮使用并验证了本机实际 kernel。

### IS、TIS、PPO clipping 各是什么

重要性采样 IS 是“按新旧分布的概率比重加权”。在某个固定历史上，令旧行为分布为 $q$、目标分布为 $p$：

$$
\mathbb E_{a\sim q}\left[\frac{p(a)}{q(a)}g(a)\right]
=\mathbb E_{a\sim p}[g(a)].
$$

例如某动作在旧分布概率为 0.1、在目标分布为 0.2，它在旧样本中出现得偏少，权重应为 2。这个恒等式要求支持集适当覆盖；概率比很大时，有限样本的方差也可能很大。

- **IS**：使用原始概率比。
- **TIS**：截断重要性权重，例如 $\min(w,c)$，以引入偏差换取较低方差。
- **PPO clipping**：按 advantage 符号构造 clipped surrogate；与简单截断权重并非完全同一件事。
- **Score centering**：修正 score 的均值漂移；一般不能恢复完整的目标协方差，也不等于 IS。

REINFORCE-Zero 用同一道题多条答案的组内平均 reward 作 baseline：$A_i=R_i-\bar R$，优化

$$
\widehat{\mathcal L}
=-\frac{1}{B}\sum_i\frac{1}{T_i}\sum_t
A_i\frac{\pi_\theta(a_{it}\mid h_{it})}{\mu_i(a_{it}\mid h_{it})}.
$$

advantage 和行为概率固定，对 learner 分子求导。其主配方不使用 ratio clipping 或样本拒绝。论文强调：**IS 的条件动作均值校正成立，不代表更新方差就能控制住；先对齐 kernel 能减少执行失配造成的权重尖峰。** 这也不是“token IS 已完整校正所有历史访问分布”的声明。

来源：[算法说明](https://github.com/hijkzzz/REINFORCE-Zero/blob/main/ALGORITHM.md)、[项目说明](https://github.com/hijkzzz/REINFORCE-Zero)。

## 2. 我们的 5% ESS 说明了什么

我们在 checkpoint 30 生成的 rollout 31 上、没有执行本批更新之前，复现了 **4096-prefix ESS = 5.17%**。与此同时，逐 token ESS 仍有 **99.873%**。

令

$$
d_{i,t}=\log p_\theta(a_{i,t}\mid h_{i,t})-\log\mu_\theta(a_{i,t}\mid h_{i,t}),
\qquad w_{i,H}=\exp\left(\sum_{t=0}^{H-1}d_{i,t}\right).
$$

我们计算的相对 ESS 为

$$
\frac{\mathrm{ESS}_H}{N_H}
=\frac{(\sum_iw_{i,H})^2}{N_H\sum_iw_{i,H}^2}.
$$

每个位置只有小差异，但几千个 log-ratio 相加后，轨迹权重会高度集中。此次 31 条长轨迹的绝对 ESS 约 **1.60**，最大一条占归一化权重 **78.36%**。**5% 不是 token 正确率，也不是 RKL；它描述这批历史的重要性权重集中程度。**

代码和实验已经确认了两个执行差异来源：

1. 相同真实 hidden 输入第一层 RMSNorm，HF eager 与实际 vLLM compiled 算子有 **26.92% 的 BF16 元素不同**。因此差异可以在 attention 之前产生。
2. 默认 vLLM 的 decode 自身随 batch 组成改变结果；单请求和原 batch 对照的 128 个 token 中，**39.84% 的 logprob 位模式不同**。只关闭 compile 没有解决。

我们随后对齐了 norm、packed QKV/gate-up、activation、RoPE、paged attention、head 和 scorer：

| checkpoint 30，同一批保存历史         | logprob 不同的 token 比例 | 4096-prefix ESS |
| ------------------------------------- | ------------------------: | --------------: |
| 原 learner vs 历史 rollout            |                  存在差异 |       **5.17%** |
| 原 learner vs 新 compiled prefill     |                    69.40% |       **6.09%** |
| 原 learner vs 新 BI prefill，仅改引擎 |                    69.33% |       **7.75%** |
| 共同算子 learner vs 新 BI prefill     |                    **0%** |        **100%** |

最后一行覆盖 **64 条历史、278,042 个 token**；另外 **3,968 个实际强制 decode token** 也与共同算子 learner 逐位相同。BI 引擎的重复、反序和已测单请求对照均通过。

这些结果说明，**两侧共同对齐是已经得到实验支持的修复方向**。100% 比较的是新的共同执行路径，不能理解为旧行为 logprob 已被追溯修好。新引擎加载后的参数已逐项核对；旧 rollout 当时没有逐项 dump refit 权重，因此历史 5.17% 的每一部分不能全部追溯分摊到某个 kernel。

另一个问题仍在：固定历史上，checkpoint 29→30 的 16 次更新已有 4096-prefix ESS **2.00%**，30→31 为 **5.32%**。这是权重更新本身的漂移，TII 不会将它消除。

### 实验条件与其他对照

checkpoint 29、30、31 对应更新后的权重，分别配对 rollout 30、31、32；每批 64 条历史，4096-prefix 的存活样本数分别为 50、31、40。同权重 prefix ESS 分别为 11.18%、5.17%、14.56%。原 learner 的重复评分逐位一致，反序且改变 packed token budget 16384→8192 的对照也未解释低 ESS。

原生 full-vocab 支持集与 tokenizer 合法 ID 支持集的差异很小；旧 probe 的 FP32 operands 与原生投影的 prefix ESS 约为 99.99998%。单独将 head 输出舍入 BF16，rollout 31 的 ESS 也只有约 10.29%。只替换 compiled norm 得到 21.99%，只替换 RoPE cache 为 9.13%，两者合用为 14.29%，均未完整对齐。

BI 引擎中，prefill/decode、decode 重复和单请求对照的位差异均为零；默认 compiled 分别为 1.285%、1.361%、39.844%，eager 为 27.041%、4.032%、32.813%。decode 采用 31 条长历史，在 offset 0/128/1024/4096 各强制续写 32 token；单请求对照包含其中一条历史的四个窗口。当前结果覆盖 TP1 forward，未验收 FSDP/backward、完整词表逐项概率或连续 4096 步 decode。

![同权重差异随 prefix 累积](figures/tim-accumulation.png)

精选数据见 [kernel 对照](data/kernel-controls.json)、[norm 对照](data/same-input-norm.json)、[同权重与更新漂移](data/tim-summary.json)和[累积分析](data/tim-deep-analysis.json)。

## 3. 为什么 full-vocab OPD 不能直接照搬 token IS

REINFORCE-Zero 的更新使用采样动作上的 advantage 和 score；我们的当前位置目标已经完整枚举词表：

$$
f_\theta(h_t)
=D_{\mathrm{KL}}\bigl(p_\theta(\cdot\mid h_t)\Vert T(\cdot\mid h_t)\bigr)
=\sum_a p_\theta(a\mid h_t)\log\frac{p_\theta(a\mid h_t)}{T(a\mid h_t)}.
$$

这里要分开两层随机性：**到达哪个历史是采样的；在这个历史上计算所有动作的 KL 是枚举的。** Full-vocab 消除了当前位置动作求和的采样误差，没有消除历史分布差异。

当前 `future.mode=none` 的更新，大意是在 rollout 提供的历史上平均 $\nabla_\theta f_\theta(h_t)$。如果想把历史采样从 $d_\mu$ 改为当前策略的访问分布，对固定位置的局部梯度需要严格 prefix 比：

$$
W_t=\prod_{j<t}\frac{p_\theta(a_j\mid h_j)}{\mu(a_j\mid h_j)},
\qquad
\mathbb E_{h_t\sim d_\mu}
\left[\operatorname{stopgrad}(W_t)\nabla_\theta f_\theta(h_t)\right].
$$

**不能仅乘当前位置 $p_\theta(a_t\mid h_t)/\mu(a_t\mid h_t)$，也不能把整条回答的权重广播给每个位置当作严格 prefix 修正。** prefix 权重应在当前位置动作之前结束；位置 0 的权重为 1。EOS、生存条件、截断以及 token-mean 的归一化也需要明确处理。

低 ESS 正说明这种长 prefix 权重的方差风险。先修复 TIM，再减少旧历史滞后，通常比立刻对 reuse 16 加上长连乘更值得优先验证。若之后仍需要 prefix 修正，可以比较 raw、截断和归一化版本，但要分别报告偏差选择、ESS 与梯度集中程度。

### `future.mode` 又是什么

它处理的是“现在选的动作，会影响未来走到哪些历史，以及未来的 KL”，和 IS 的换分布不是同一件事。

以未归一化的序列 KL 总和为例，若目标是

$$
J(\theta)=\mathbb E_{\tau\sim p_\theta}\left[\sum_t f_\theta(h_t)\right],
$$

其梯度除了局部项，还有未来 credit：

$$
\nabla J
=\mathbb E\left[
\sum_t\nabla f_\theta(h_t)
+\sum_j\nabla\log p_\theta(a_j\mid h_j)
\sum_{t>j}f_\theta(h_t)
\right].
$$

代码的 `future` 分支实现严格后缀 cost 配合 sampled-action score 的机制；`sum`、`mean`、discounted 版本对应不同 credit 约定。上式用于解释机制，不将所有模式及当前 token-mean reduction 都视为同一个序列目标。**`future=none` 是当前局部更新的算法选择；打开 future 不会自动修复 TIM 或完成 off-policy 校正。**

## 4. 顺着实际代码看，改造应该放在哪里

当前训练链条如下：

```text
FSDP 模型构建：patched HF backbone + precision adapter + full-vocab adapter
    → _full_vocab_output：对齐预测位置，取学生 / 教师 hidden
    → _train_full_vocab：构建 PackedReduction，调用被 FSDP 包装的 head
    → full_vocab_objective_result：选择 RKL / mirror / future 执行路径
    → head 投影 + 分块全词表 KL + VJP
    → distillation_loss：做全局 reduction 和 loss scaling
```

| 代码入口                                                                                                                                                                                                            | 当前行为                                                     | 建议的改造点                                                                                                 |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| [`main_ppo.py`](../../../../../../verl/trainer/main_ppo.py)、[`constants_ppo.py`](../../../../../../verl/trainer/constants_ppo.py)                                                                                  | `rollout.full_determinism` 会传播 `VLLM_BATCH_INVARIANT=1`   | 已有环境传播可复用；需要统一、明确的 aligned-forward 配置，并保证 learner 在 CUDA 初始化前初始化共同数值环境 |
| [`transformer_impl.py`](../../../../../../verl/workers/engine/fsdp/transformer_impl.py) 的模型构建                                                                                                                  | 安装 HF packed patch、precision/full-vocab adapter           | 在这里接入可训练共同算子 adapter，保留原参数、FSDP hooks 和 activation checkpoint 语义                       |
| [`full_vocab.py` 模型 adapter](../../../../../../verl/models/transformers/full_vocab.py)                                                                                                                            | 将 backbone hidden 交给 head callback                        | 保留接口，让诊断评分与真实训练使用相同的学生 forward                                                         |
| [`linear.py`](../../../../../../verl/utils/linear.py)、[`rows.py`](../../../../../../verl/trainer/distillation/rows.py)、[`full_vocab_triton.py`](../../../../../../verl/trainer/distillation/full_vocab_triton.py) | BF16 operands、FP32 logits，独立 KL reduction                | 统一学生 head 输出精度、有效词表与归一化；同时验证实际 RKL 和 sampled logprob                                |
| [`full_vocab.py` 目标分派](../../../../../../verl/trainer/distillation/full_vocab.py)、[`reduction.py`](../../../../../../verl/trainer/distillation/reduction.py)                                                   | row weights 目前用于回答长度 reduction，没有行为 prefix 字段 | 若研究历史修正，在此显式接入与行坐标一致的 detached prefix weights                                           |
| [`vjp.py`](../../../../../../verl/trainer/distillation/vjp.py)、[`reverse_vocab.py`](../../../../../../verl/trainer/distillation/reverse_vocab.py)                                                                  | 分块计算并预存/重算局部梯度；future 增加后缀 credit          | 保证权重同时作用于 loss 和真实 VJP；future 与 off-policy 组合应单独推导                                      |
| [`losses.py`](../../../../../../verl/trainer/distillation/losses.py) 的 hidden 分支                                                                                                                                 | 直接读取 `FullVocabOutput.objective_sum` 并缩放              | 这里已是聚合结果，不能在此简单乘一个 sampled-token ratio 完成逐历史修正                                      |
| [`config.py`](../../../../../../verl/utils/config.py)                                                                                                                                                               | mirror 明确拒绝通用 IS、RS、bypass 和 score centering        | 保留现有限制；若新增 prefix 模式，应有独立语义和校验，不能只删除校验                                         |

**一个容易混淆的已有开关：** 项目已经有 `rollout.full_determinism`，它能设置 BI 环境，但没有把 HF backbone 自动替换为共同算子 learner。本轮“只改引擎”一行也证明，它不能被视为完整 TII 开关。

### 共同算子原型怎样变成可训练代码

[`learner.py`](../../../../research/studies/execution_consistency/learner.py) 已验证共同 forward，但它在 `no_grad` 下拼接 detached 权重。训练版应使用 FSDP 管理的实时参数，给实际推理 forward kernel 配套可验证的 backward；packed QKV/gate-up 梯度需要回到原参数，attention 的反向需要正确的缩放、mask 和中间状态。

**head 是一个明确的设计选择：** 原 full-vocab 投影输出 FP32 logits，通过对齐的原型使用 vLLM 的 BF16 logits。优先验证保留现有 FP32 head、让 rollout 同样执行这条 head/scorer 路线，能否保持一致；若采用 BF16 logits，则将它作为显式训练数值变更，并同步检查 full-vocab RKL 和梯度。两条路线尚未完成训练闭环，不能把已验证的 BF16 forward 结果直接外推给 FP32 方案。

共同 forward / backward 的验证至少包括：全词表概率与支持集、真实 sampled-action logprob、独立参考梯度、一次 optimizer 更新后的再次同步，以及 packed 多序列、FSDP、activation checkpoint 下的同权重检查。

## 5. 现在到底开不开“修正”

| 机制                                                       | 当前建议                  | 理由                                                       |
| ---------------------------------------------------------- | ------------------------- | ---------------------------------------------------------- |
| 引擎 batch invariance + learner 共同 forward               | **优先接入并验证**        | 已有真实历史上位差异为零的证据                             |
| 通用 `algorithm.rollout_correction.rollout_is=token` / TIS | **当前不开**              | 现代码拒绝，且它校正采样动作，不等于 full-vocab 的历史修正 |
| 通用 `rollout_is=sequence`                                 | **当前不开**              | 整条序列权重与每个位置的严格 prefix 权重不同               |
| full-vocab 专用 prefix correction                          | **第二阶段做独立消融**    | 需要真实行为概率、正确的行映射、权重/梯度实现和方差控制    |
| `future.mode`                                              | **TIM 验证阶段保持 none** | 它改变梯度目标；之后单独研究 future credit                 |
| 更频繁生成新 rollout，减少 reuse                           | **对齐后优先比较**        | 直接减少旧历史滞后，不引入长 prefix 连乘                   |

原运行的配置是 `rollout_is=null`、`rollout_rs=null`、`bypass_mode=false`、`score_centering=false`。当前 mirror 的配置校验明确不支持这些通用修正；full-vocab loss hidden 分支也没有读取 `rollout_is_weights`。

建议按以下顺序推进，保持每个实验能解释：

1. **完成可训练 TII。** 保留当前 full-vocab RKL 与 `future=none`；新 rollout 在 inner 0 逐位对齐，执行一次更新和同步后再验证。
2. **测 reuse 轨迹。** 同批 inner 0/1/2/4/8/16 记录执行差异、真实更新漂移、prefix ESS、训练 RKL 与 heldout RKL，比较更短 reuse 的收益/吞吐。
3. **再研究校正。** 固定已对齐实现，分别比较局部更新、prefix 加权局部更新和 future credit；不要一次同时更改三项。

实验指标见 [SwanLab](https://swanlab.cn/@wnc/MirrorOPD-verl/runs/228plrrw)。原始评分、恢复 checkpoint 与冻结训练源码保留在运行资产中；本目录只维护正文、绘图表和精选结果。
