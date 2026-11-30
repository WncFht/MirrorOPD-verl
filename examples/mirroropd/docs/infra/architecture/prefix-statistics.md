# Paired prefix 统计与预算状态

当前实现从首次更新前的 full-vocab head 计算 teacher 熵、方差，以及 student/teacher 对正 excess 的期望。它复用训练的两个 logits 投影，保存每位置标量并输出少量合并指标；不额外采样 teacher，不做 CPU 模型回放。主线另支持完整生成后按 `training_prefix_budget` 裁剪训练 view，接线与成本见[执行架构](prefix-execution.md#完整生成后的训练-prefix)；在线 chunk rollout 尚未接入。后续资源取舍见 [设计记录](../../../.agents/notes/proposed/architecture/2026-11-29-Signal停止与Chunk资源边界.md)，公开源码比较见 [调研](../../literature/infra/signal-stopping.md)。

## 启用与适用范围

配置 `distillation.distillation_loss.full_vocab.prefix_statistics=true`。当前只接受 CUDA FSDP/FSDP2、SP1、native 等宽词表、teacher-only reverse KL、`precompute` 或 `precompute_fused`、无 termination coarsening / future credit、完整连续 response 和一个全 batch optimizer minibatch。生成要求 temperature=1、top_p=1、无 top_k；不支持的组合直接报错，不自动换成近似统计。

Trainer 绑定 outer、首次更新前的 optimizer step、模型路径和 sampling contract。Worker 在 fresh rollout 的首个 minibatch 收集一次；reuse 后续更新不重复计算或上传。完整产物位于 `trainer.default_local_dir/prefix-statistics/outer-*/rank-*`，按实际 TQ sample key 区分相同 token 内容的不同轨迹。

**这份统计的 student 是首次更新前重算的模型分布，产物标记 `current_pre_update_recomputed`、`behavior_verified=false`。** 对齐的模型版本与采样配置仍不足以证明 HF 与 vLLM 全词表分布逐位相同。动作 logprob 差值是诊断，不能替代全分布校验；不得据此直接宣称 student 行为分布下的鞅或预算保证已经验收。

## 计算与所有权

设 teacher logits 为 $z_q$、$\mu_q=\mathbb E_q z_q$，则

$$
H=\log Z_q-\mu_q,\qquad u(v)=[\mu_q-z_q(v)]_+.
$$

[paired_statistics](../../../../../verl/trainer/distillation/prefix_statistics.py) 返回八列：teacher/student action logprob、$H$、varentropy、$a=\mathbb E_pu$、$b=\mathbb E_qu$、$\Delta=\mathbb E_{p-q}u$、$\operatorname{Var}_p(u)$。$\Delta$ 直接归约，不从两个接近总量相减；$\rho=\Delta_+$，$R=\sum\rho$。现有 $d=|e|$ 不重命名为 $\rho$。

CUDA kernel 两轮读取同一 logits：第一轮归约归一化与 teacher 矩，第二轮计算正 excess 期望。主词表运算为 FP32，仅小差值与行/块合并按需使用 FP64；sampling variance 使用块内中心矩合并，避免尖锐分布的二阶矩消减。无整轨迹 logits、dense FP64 概率数组或逐 token host 同步。Collector 把各块健康标记延迟到 microbatch 末一起检查；公共直接调用会在返回前检查。

`PrefixStatisticsCollector(..., compute_rkl=True)` 可额外取得每位置 `rkl`。CUDA 在第二轮词表读取中复用归一化概率和 log-ratio，不再调用独立的 KL 归约；八列统计及其顺序不变。默认不开启，训练 loss/VJP 不消费这个 detached 诊断。Collector 的 `finish()` 仍先检查全块健康，调用方应在它成功后读取 `rkl`。计算使用传入的 student 分布；如果该统计视图经过 sampling mask，诊断也对应 mask 后的分布。

row kernel 在已有投影之后调用 collector；不改变 logits、loss、VJP 或 FSDP wrapped-head hooks。生成非法 token mask 只作用于 student 统计视图，不改变 native teacher 分布或训练目标。NaN/+inf、空分布、非法 action 或 student support 超出 teacher support 会失败；不偷偷加概率下限。teacher 不可能的已观测 token 可记录 -inf，但停止状态拒绝非有限输入。

Engine 只负责位置与 head 接线及 detached 观测发出；数值观测归约位于 distillation。TrainingWorker 用 `prefix_observation_scope` 绑定一次 train_batch 的 writer，并在返回前关闭；engine 不再创建或持有 writer。Collector 只归约标量。[PrefixStatisticsWriter](../../../../../verl/trainer/evaluation/prefix_statistics.py) 复用 ArtifactStore：每 microbatch 一份不可变 Parquet/manifest，只承诺本 shard 完成，不声称整个 outer 已齐备。一个后台写线程，至多一个待完成写入；下一个 microbatch 施加背压，worker 返回前 flush，异常不得被吞掉。模型计算全部在 GPU，CPU 仅处理紧凑传输、编码与 IO。

## Chunk 可复用状态

[PrefixBudgetState](../../../../../verl/trainer/distillation/prefix_budget.py) 接收 `[tokens,8]` 统计和 `offset/measure`，输出 retain mask 与累计 $R,P,G,\sum(u-a)$。measure 由调用方绑定 trajectory、模型版本及采样契约。它检查 chunk 连续位置、身份和有限性；重复、乱序、缺口或换版本在修改状态前失败。状态不拥有请求、KV cache 或 GPU lease。

越界 token 排除，$R_{i-1}+\rho_i\le B$ 才保留。状态记录 `retained_cost`、`retained_tokens`、`stopped`；触发后不会恢复。已评分但被丢弃位置仍可进入诊断曲线，不能混入训练成本。此接口可用于完整轨迹离线模拟及未来在线 checkpoint；观测开关本身不修改 loss mask；显式设置 `training_prefix_budget` 时，主线复用该状态选择固定的每 outer 训练 view。实验 scorer 与冻结批训练 mask 也共用该状态；新 benchmark plan 写入 `positive_expected_fp64_v1` 合同，独立 NumPy 参考保留用于验算。

## SwanLab 与本地产物

新增 producer 名称统一为 `distill/prefix_budget/`。已有 Observation 按真实 token 数跨 microbatch/rank 合并，终值分位数合并实际轨迹样本，不取 rank 分位数平均。

| 面板内容     | 默认字段                                                               |
| ------------ | ---------------------------------------------------------------------- |
| Teacher 分布 | `entropy`、`varentropy` 的 token mean                                  |
| 期望偏离     | `expected_student`、`expected_teacher`、`expected_delta` 的 token mean |
| 路径终值     | `R_p50/R_p90`、`P_p50/P_p90`，每轨迹终值的分位数                       |
| 波动与执行   | `sampling_variance`、`recomputed_action_logprob_mae`、`scored_tokens`  |

若 `trainer.swanlab_metrics` 使用白名单，需显式加入上述字段。例如将 `distill/prefix_budget/entropy` 映射为 `prefix/teacher/H`、`R_p50` 映射为 `prefix/budget/R_p50`。源数据留本地，云端通过[选择适配器](metrics.md)分组；新字段不绕过使用者的白名单。配置、模型版本和 budget 候选作为 config 保存，不为每个 budget 派生几十条在线曲线。

Parquet 保存上述八个原始标量、rollout action logprob、完整 token IDs、TQ key 和 trajectory hash；累计 $P,R,G$ 可离线恢复，不重复保存全部累计曲线。当前配对统计只有 action 前 T 个状态；最后一个 token 后的 T+1 不确定性仍由已有 teacher-statistics 接口承担，不能错位替代。

## GPU 验证与性能边界

入口：[benchmark_prefix_budget.py](../../../benchmarks/full_vocab/benchmark_prefix_budget.py)。H800、Torch 2.13/cu130、256 行、词表 151936、Qwen head 宽 2048/2560；计时含 warmup，CUDA events 测量，单次小实验不代表端到端训练速度。

| 工作           | 原型 / 参考                  | 优化后                             |
| -------------- | ---------------------------- | ---------------------------------- |
| 配对统计归约   | 初版约 3.75 ms               | 约 0.67 ms，约 5.6×                |
| 统计 workspace | dense Torch FP64 约 2671 MiB | tiled 约 2.38 MiB，不含已有 logits |
| 两个 head + KL | 约 1.21 ms                   | 加配对统计约 1.86 ms               |

优化消除了大词表 FP64 exp 和 dense 数组；保留相对坐标、接近分布的 expm1 差值及中心矩。不能称为零成本：首次更新的 head 阶段增加约 0.65 ms/256 行，本测试约 54%；reuse16 后续更新不重复。backbone、teacher transfer、D2H 与写盘必须在真实训练中另测。

随机、相同、接近相同、尖锐、mask 和 logit 平移用 GPU FP64 独立参考校验；真实 Qwen3-1.7B/4B 在已保存轨迹的前 256 个位置验证，八字段最大绝对误差约 $1.69\times10^{-5}$。真实 pair 探针包含 prompt 位置，不用于轨迹分布或截断效果结论。CUDA precompute 开关统计前后的 loss 与 hidden/head 梯度逐位一致；whole/chunk budget 决策通过等价测试。原始 JSON 在 `runs/prefix-budget-infra-gpu-20261129/`，不作为活动代码来源。

本验证没有运行完整八卡 FSDP 训练，也没有部署 online signal stop；不由算子正确推出 behavior 分布完全一致、teacher 可指导性或训练收益。
