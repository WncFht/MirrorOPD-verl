# Teacher 超额惊讶度读出

本接口只读已有轨迹，不生成回答、不启动队列、不改变训练目标。当前支持已安装 full-vocab adapter 的 shared-sync FSDP teacher；调用方先通过原有 rollout 生命周期停驻生成。默认训练不启用此路径。

## 计算与边界

[teacher_statistics](../distillation/surprisal.py) 接收 hidden、已物化的完整 LM head 和 action IDs，返回自然对数 action logprob、精确全词表熵 H 与 varentropy。它复用现有 FP32-output projection，按 token × vocabulary 分块，每个 tile 只投影一次；max-relative 矩与跨 tile 加权中心矩合并避免大公共 logit 偏移的消减误差。块内矩使用 FP32（FP64 输入保留 FP64），每行累加器使用 FP64。算法覆盖完整词表，仍有浮点舍入和极小概率下溢，不能称为实数精确计算。

工作区为 O(token_chunk × vocab_chunk)，不是 O(整个回答长度 × vocab)。默认 128×8192 时单个 FP32 tile 为 4 MiB，实际峰值还包含几个同尺寸临时量、head 和 backbone。精确熵仍需要遍历完整 head；不会因为输出只有三个数就省掉词表投影 FLOPs。当前是有界 PyTorch 实现，尚未经过该路径的 GPU profiling；分块大小是可调预算，不是经过实测的最优值。

分布是 **temperature=1、无 top-p/top-k、无 legal-token 重归一化的完整输出 head**，含 head 中所有输出行。它与 rollout 的 legal-support 分布可能不同；需要比较时应另立分布身份，不能共用此产物。adapter 仅接受已有支持的无 bias、无 softcap／额外 logit scaling 模型。FSDP 必须在 wrapped head callback 内取得完整权重，不能直接读取未物化分片。

## 调用与存储

[capture_teacher_statistics](surprisal.py) 复用原有 teacher worker、TQ、推理平衡及只读生命周期。actor 只做状态保护，不做 student forward。示意调用：

```python
from verl.trainer.evaluation.surprisal import (
    TeacherStatisticsBudget,
    capture_teacher_statistics,
    surprisal_metrics,
)

# 在已有 readout callback 中，调用方负责 park / 后续恢复 rollout。
store = capture_teacher_statistics(
    trainer,
    trajectory_rows,  # 可迭代：id, prompt_ids, response_ids, response_mask
    output=new_output_directory,
    teacher_identity={
        "model": model_content_identity,
        "tokenizer": tokenizer_content_identity,
        "forward": resolved_teacher_numerical_profile,
    },
    budget=TeacherStatisticsBudget(),
)
manifest = store.manifest(complete=True)
rows = (
    row
    for name in manifest["files"]
    for row in store.iter_rows(name)
)
metrics = surprisal_metrics(rows)  # 返回 eval/teacher_surprisal/* 标量，交给既有 logger
```

身份由调用方绑定模型／tokenizer 内容及实际 forward 数值设置，不能只填可变化的路径。执行块大小单独记录，不作为科学协议。新目录拒绝覆盖；异常保留 active manifest，只有 RPC、清理和只读保护完成后才发布 complete。未确认远端停止时 fail-stop，不清理其 partition，也不切换到下一模型。

Parquet 使用现有 ArtifactStore 的 zstd、不可覆盖 shard 和 hash manifest。每条轨迹存三个 FP32 数组、原 response mask、轨迹 ID 和 prompt/response/mask 内容 hash，不重复保存 logits、hidden 或 token IDs。原轨迹产物应保留，以 hash 对应；当前 readout 不实现断点续跑或自动拼接历史产物。

长度为 T 的回答保存 T 个 action logprob，以及 **T+1 个 H 和 variance**。状态 i 预测 action i，状态 T 是读完最后一个 token 后的分布。每 token 原始浮点存储约 12 字节，一百万 token 约 12 MB，另加 mask／结构和压缩开销。prompt token 的预测状态不存。

## 指标

[prefix_scores](surprisal.py) 在 CPU FP64 上由基础数组计算 e、s、r、d、C、A、B、U；κ、σ 下限和窗口通过 PrefixScoreConfig 配置。原始数组可复用于不同阈值，不用重新跑 teacher。H=0 时 r 未定义，保留 NaN；零概率 action 保留 +inf 惊讶度，不用 epsilon 改变 q。

所有实际 response token 都打分，包括 mask=0 的位置，以免跳过中间 token 后误把前缀片段接起来。token 指标汇总使用原 mask；包含 masked/tool token 的轨迹不纳入 prefix alarm 汇总，基础数组仍完整保留。`surprisal_metrics` 返回 H、varentropy、surprisal、e/s/r/d 的 token 加权均值、序列等权均值、p50/p90/p99 和有限值覆盖，以及完整路径 C/A/B/U 的末尾统计。不把逐 token 数组上传 SwanLab；不完整或非有限覆盖不静默丢弃后再算均值。

B 保存历史异常，不能表示恢复，也不能无校准跨长度排序；e 的单 token 值不是 KL。U 取 H[1:] 的末尾窗口，与 action 使用的 H[:-1] 明确分开。

## 验证

CPU 测试见 [test_teacher_surprisal_on_cpu.py](../../../tests/trainer/distillation/test_teacher_surprisal_on_cpu.py)：独立 dense FP64 参考、logit 公共偏移、uniform／尖锐／零概率分布、tile 尾块、最终状态对齐、默认 teacher hidden 路径、Parquet roundtrip、mask 指标与远端失败 fail-stop，另覆盖训练回调的身份隔离和同 outer 只计算一次。

已验证 H800 上的分块统计及 8 rank shared-sync 真实训练读出，覆盖 64 条、108,588 个回答 token 和全部末尾状态，并从 SwanLab 云端读回聚合指标。该次读出耗时约 3.23 秒；这不是其他模型、长度或设备的吞吐保证。512×32768 在该设备的算子探针中快于默认 128×8192，预算仍由调用方配置。Parquet 离线检查应使用与训练一致的依赖环境；已遇到 PyArrow 19 读取 PyArrow 24 生成的嵌套列 histogram 元数据时报错。

研究训练回调 [TrainingSurprisalReadout](../../../examples/mirroropd/research/studies/rkl_optimizers/training_surprisal.py) 显式接入该接口。同 outer 的 teacher 和轨迹固定，因此只在新 rollout 后计算并保存一次，再随 inner 记录来源坐标。默认训练与 accuracy 队列仍不自动启用此路径。
