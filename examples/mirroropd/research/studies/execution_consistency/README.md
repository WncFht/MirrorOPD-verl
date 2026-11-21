# 训练与推理一致性诊断

在固定参数、token 和 mask 上比较 learner 与 vLLM，区分执行失配和真实更新漂移。结果与改造方向见 [TIM 报告](../../../docs/infra/numerics/train-inference/README.md)，训练效果见 [training / heldout](../../../docs/infra/numerics/train-inference/training-heldout.md)。

## 输入与离线复算

统一从仓库根目录运行，显式指定完成的训练目录和诊断输出目录：

```bash
python -m examples.mirroropd.research execution_consistency --help

# 只读取已保存的诊断分数，不使用 GPU。
OMP_NUM_THREADS=2 .venv-tim/bin/python -m examples.mirroropd.research execution_consistency \
  metrics --run runs/tim-full-vocab-50outer-20261121 --output runs/tim-posttrain-20261121
OMP_NUM_THREADS=2 .venv-tim/bin/python -m examples.mirroropd.research execution_consistency \
  analyze --run runs/tim-full-vocab-50outer-20261121 --output runs/tim-posttrain-20261121
OMP_NUM_THREADS=2 .venv-tim/bin/python -m examples.mirroropd.research execution_consistency \
  training --run runs/tim-full-vocab-50outer-20261121 --output runs/tim-posttrain-20261121
```

`--run` 包含 `checkpoints/global_step_*/actor`、`rollouts/outer-*.pt`、`evaluation`、`heldout-metrics.jsonl` 和训练日志。`--output` 存放 `direct-checkpoint-*` 分数及 `kernel-investigation/` 下的引擎/共同算子分数。两者均为执行资产，Git 中只保留正文引用的精选 JSON 和 PNG。

`metrics` 汇总 checkpoint 29/30/31 的相同权重、head 对照和更新漂移；`accumulation` 分析位置与 prefix 累积并绘图；`analyze` 对比各引擎和 learner 分数；`training` 复算本次 50 outer、每批 16 次更新、固定 514 题面板的统计。后两项训练坐标固定为本次协议，扩展其他预算时应明确修改分析范围。

## GPU 诊断路径

这些命令不会管理 GPU 或停止任何进程。先通过集群资源管理取得卡，在完成或失败后恢复指定占用；运行时遵守已有的 GPU lease。下面只展示 workload 本身，不能代替资源生命周期管理。

1. `native --checkpoint 30`：合并 FSDP shard，按原 packed HF 路径重评分。`--world-size` 默认 8；重评分包含 rollout 30/31/32。
2. `export --checkpoint 30`：CPU 导出 BF16 模型；默认写到 `kernel-investigation/checkpoint30-bf16`。
3. `engine --arm compiled`、`engine --arm eager`、`engine --arm bi`：分别在新进程启动真实 vLLM，执行 prefill 重复/反序、强制 decode 重复/单请求对照。固定 TP1、TRITON attention、temperature=1、top-p=1、top-k=-1；要求 64 条完整历史。
4. `learner`：共同算子的只读 HF 副本；`norms`：相同输入 norm 和单因素对照；`operators --attention`：逐步组合实际 vLLM 算子。
5. `analyze`：检查 FP32 位差异并计算 prefix ESS。decode 短窗口不推算 4096-prefix ESS。

所有命令带上与离线示例相同的 `--run` 和 `--output`；模型可由 `--model` 显式指定，rollout 默认为 checkpoint + 1。引擎 worker 必须能导入本包；spawn 以及本地 `apply_model` 审计需要当前 vLLM 的本地可信 callback 序列化配置。首次使用前核对安装版本，本轮验证环境为 Torch 2.10、Transformers 5.12、vLLM 0.18、H800。

## 维护边界

`inputs` 负责保存轨迹与生成版本，`native` / `head` 保留原训练路径和 head 对照，`engine` / `forced_tokens` 测真实生成 kernel，`learner` / `attention` 调用共同算子，`metrics` 负责 FP32 位比较与稳定 ESS。输入身份检查只保留一项轨迹摘要；参数核对直接比较实际 tensor，不生成逐参数哈希清单。

`learner` 是 forward 定位原型，使用 detached packed 权重和 BF16 logits。后续训练实现应进入 `verl` 的模型/engine 层，并验证梯度、FSDP hooks、实际 full-vocab head 和下一次更新；不要将原型当作可训练 adapter。

生成分数和临时导出模型写入指定输出目录；正式结论和精选图表更新既有报告，不在输出目录新建平行报告或脚本副本。

## 后续训练沿用的回调

`callbacks.SparseCheckpoints` 与 `callbacks.DetailedReadout` 保留本次 8 卡、514 题协议中的稀疏保存、每 outer 分来源 RKL 和行为概率捕获。输出位置从 checkpoint/evaluation 配置推导，不再依赖脚本所在目录。续训的新配置可以将原 `run_callbacks.*` 类名改为完整包路径；历史运行配置保持冻结。若改变卡数、面板大小、训练终点或保存坐标，应先调整这两类中的对应协议常数。
