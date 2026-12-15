# 训练与推理一致性诊断

在固定参数、token 和 mask 上比较 learner 与 vLLM，区分执行失配和真实更新漂移。结果与改造方向见 [TIM 报告](../../../../docs/infra/numerics/train-inference/README.md)，训练效果见 [training / heldout](../../../../docs/infra/numerics/train-inference/training-heldout.md)。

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

以下早期原型和原始测量使用 vLLM 0.18；它们用于解释算子来源，不是当前环境安装指南。当前生产验证统一使用 `.venv-vllm028`、Torch 2.13/cu130、vLLM 0.28，入口见[生产接入验证](#生产接入验证)。更换环境后重跑旧探针属于新测量。

这些命令不会管理 GPU 或停止任何进程。先通过集群资源管理取得卡，在完成或失败后恢复指定占用；运行时遵守已有的 GPU lease。下面只展示 workload 本身，不能代替资源生命周期管理。

1. `native --checkpoint 30`：合并 FSDP shard，按原 packed HF 路径重评分。`--world-size` 默认 8；重评分包含 rollout 30/31/32。
2. `export --checkpoint 30`：CPU 导出 BF16 模型；默认写到 `kernel-investigation/checkpoint30-bf16`。
3. `engine --arm compiled`、`engine --arm eager`、`engine --arm bi`：分别在新进程启动真实 vLLM，执行 prefill 重复/反序、强制 decode 重复/单请求对照。固定 TP1、TRITON attention、temperature=1、top-p=1、top-k=-1；要求 64 条完整历史。
4. `learner`：共同算子的只读 HF 副本；`norms`：相同输入 norm 和单因素对照；`operators --attention`：逐步组合实际 vLLM 算子。
5. `analyze`：检查 FP32 位差异并计算 prefix ESS。decode 短窗口不推算 4096-prefix ESS。

所有命令带上与离线示例相同的 `--run` 和 `--output`；模型可由 `--model` 显式指定，rollout 默认为 checkpoint + 1。引擎 worker 必须能导入本包；spawn 以及本地 `apply_model` 审计需要当前 vLLM 的本地可信 callback 序列化配置。首次使用前核对安装版本，该组历史验证环境为 Torch 2.10、Transformers 5.12、vLLM 0.18、H800。

## 维护边界

`inputs` 负责保存轨迹与生成版本，`native` / `head` 保留原训练路径和 head 对照，`engine` / `forced_tokens` 测真实生成 kernel，`learner` / `attention` 调用共同算子，`metrics` 负责 FP32 位比较与稳定 ESS。输入身份检查只保留一项轨迹摘要；参数核对直接比较实际 tensor，不生成逐参数哈希清单。

`learner` 是只读 forward 定位原型。`trainable.install` 是后续可训练 Qwen3 adapter，保留 Parameter 与 state-dict 名称，使用 vLLM forward 和原生 VJP；研究入口仍可独立安装；生产配置使用 `verl.models.transformers.vllm_aligned`，见下文验证入口。

生成分数和临时导出模型写入指定输出目录；正式结论和精选图表更新既有报告，不在输出目录新建平行报告或脚本副本。

## 后续训练沿用的回调

`callbacks.SparseCheckpoints` 与 `callbacks.DetailedReadout` 保留本次 8 卡、514 题协议中的稀疏保存、每 outer 分来源 RKL 和行为概率捕获。输出位置从 checkpoint/evaluation 配置推导，不再依赖脚本所在目录。续训的新配置可以将原 `run_callbacks.*` 类名改为完整包路径；历史运行配置保持冻结。若改变卡数、面板大小、训练终点或保存坐标，应先调整这两类中的对应协议常数。

## 可训练一致性验证

本节早期可训练探针沿用 Torch 2.10 / Transformers 5.12 / vLLM 0.18 的历史环境；下文 0.28 生产入口独立验收。早期完整 BI 探针在进程启动前设置 `VLLM_BATCH_INVARIANT=1`、`CUBLAS_WORKSPACE_CONFIG=:16:8` 和 `CUBLASLT_WORKSPACE_SIZE=1`；`runtime_probe` 和当前 `fsdp_probe` 使用显式学生 kernel 与最小 Hopper 设置，不执行全局 BI 初始化。`TIM_DEBUG_VJP=1` 可定位非有限梯度，会在每个算子同步 GPU，不用于性能测量。

- `vjp_probe`：RMSNorm、SiLU、RoPE、GQA attention 对独立 FP64 数学参考的梯度核验。
- `teacher_probe`：从 `training-input.pt` 在独立、BI 关闭的进程计算有限教师 hidden/head，生成 `frozen-teacher.pt`，供训练探针共同读取。该命令直接从保存 rollout 构造固定短批输入；先运行它，再运行 `training_probe`。
- `training_probe`：原 checkpoint 30、固定的原教师读出、两条保存历史各前 128 个响应 token；FP32 master、BF16 compute、activation checkpoint、原 FP32 full-vocab head，执行两次 AdamW 更新，导出一次 BF16 快照用于 refit。
- `serving_probe`：读取上一步的输入、更新前后评分和快照，实际 vLLM prefill / forced decode 对比 BF16 和 FP32 两种 head，逐张量检查 refit。需要本机可信 callback 序列化配置 `VLLM_ALLOW_INSECURE_SERIALIZATION=1`。
- `fsdp_probe`：直接调用生产 `apply_fsdp2` 包装 decoder、embedding/head 和 root，经现有 full-vocab model/head callback 验证 packed 输入、activation checkpoint、梯度和 optimizer state，并比较未分片 forward。读取 `training_probe` 的固定输入、教师和更新前评分；每 rank 使用同一输入以隔离执行差异。
- `runtime_probe`：分别启动原生、最小 Hopper 设置、全局 BI 三个新进程；每个进程内教师占 GPU1、学生占 GPU0，比较教师 hidden 与学生 hidden／动作评分。最小设置还在安装、执行学生后重测教师。
- `native_head_probe`：独立 vLLM 0.28 环境中的原生 `LogitsProcessor` 投影测试，使用真实 ModelConfig 与非量化 head 方法，检查 1／2／33 行 FP32 输出与原位权重修改；它不启动完整 LLM 服务，不代替 refit 闭环。
- `benchmark`：两个独立进程分别测原 packed HF 路径与 aligned 路径的 forward/backward 成本。BF16 compute 参数、固定合成教师目标、两次 warmup、五次计时；不包含 optimizer、通信或 rollout，不等于完整 outer 的速度。
- `ablation`：前两卡轮流运行八组新进程，固定 checkpoint 30／rollout 31 的 64 条历史，每条截至前 4097 个响应位置；完整对齐为参考，逐项撤掉运行环境、norm、融合投影、SiLU、RoPE 或 attention。保存 FP32／BF16 head 分数、ESS、两种长度的 forward/backward 时间与峰值显存。计时 2 次 warmup＋7 次取中位数；没有教师／optimizer／通信／生成。
- `ablation_serving`：同一输出目录读取上述完整对齐分数，启动真实 BI vLLM＋FP32 head，验证长历史 prefill 和实际 forced decode；`publish` 在该目录发布模块消融至 SwanLab。

模块消融默认按 tokenizer 支持集评分。定位末位差异时，`TIM_ABLATION_CHILD=aligned TIM_ABLATION_SCORE_ONLY=1` 运行 `ablation`，额外保存完整模型词表分数到 `ablation-aligned-support.pt`；随后 `TIM_HEAD_SUPPORT_ANALYZE=1` 运行 `ablation_serving`，只在 CPU 对照已保存的真实引擎 prefill／decode。当前 151,936 项模型词表比 tokenizer 多 267 项，正式 sampled logprob 应与真实引擎采用相同支持集。引擎验收显式使用 spawn，避免加载 CPU 输入后 fork 的初始化阻塞。

单进程命令仍使用 `python -m examples.mirroropd.research execution_consistency <command> --run ... --output ...`。两 rank 的入口为：

```bash
.venv-tim/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 \
  --module examples.mirroropd.research execution_consistency fsdp_probe \
  --run runs/tim-full-vocab-50outer-20261121 --output runs/tim-trainable-20261122
```

通过 `hq submit --resource gpus/nvidia=2 --cpus 12 --pin taskset python -m gpu_guard run --log runs/tim-probe/worker.log -- <command>` 申请两卡。先按`../cluster_tools/gpu_guard/README.md`（路径相对训练仓库根目录）安装并启动守护进程。HQ 选择两张已分配设备；其余卡继续执行已有任务或保持旧占用，结束时清理自有子进程并验证指定旧脚本恢复整个分配。

架构探针沿用同一 `--run`，输出到 `runs/tim-architecture-20261122`。`runtime_probe` 使用 `--model runs/tim-trainable-20261122/kernel-investigation/checkpoint30-bf16`；FSDP 输入沿用上一组训练探针输出。`publish` 根据该目录的 `runtime-comparison.json` 发布共置／FSDP 指标到 SwanLab。

原生 head 探针不依赖旧研究环境，直接运行独立模块；同样用上述 guardian wrapper 管理 GPU：

```bash
TIM_MODEL="$PWD/runs/tim-trainable-20261122/kernel-investigation/checkpoint30-bf16" \
TIM_HEAD_REPORT="$PWD/runs/tim-architecture-20261122/native-head.json" \
.venv-vllm028/bin/python -m examples.mirroropd.research.studies.execution_consistency.native_head_probe
```

## vLLM 0.28 环境验收

新环境使用仓库锁文件的 FSDP＋vLLM extras，CUDA 13 的进程级兼容库和安装方法归[部署说明](../../../../../../meituan/README.md#python-与-vllm-028-环境)。先用 `make native-check NATIVE_ENV=.venv-vllm028` 与 `uv --no-config pip check --python .venv-vllm028/bin/python` 核对依赖和扩展，再申请两卡运行：

```bash
hq --server-dir "$HQ_SERVER_DIR" submit --resource gpus/nvidia=2 --cpus 12 --pin taskset \
  .venv-vllm028/bin/python -m gpu_guard run --log runs/tim-probe/worker.log -- \
  .venv-vllm028/bin/python -m examples.mirroropd.research.studies.execution_consistency.environment_probe \
  --model runs/tim-trainable-20261122/kernel-investigation/checkpoint30-bf16 \
  --output runs/tim-architecture-20261122/environment
```

该命令要求父进程已按部署说明导出 `LD_LIBRARY_PATH`。两个新子进程依次执行两卡 NCCL all-reduce／FlashAttention 反向，以及真实 BI vLLM TP1 eager 生成；后者使用 0.28 默认 V2 runner、原生 FP32 head、两条短 prompt、每条最多 8 token，并检查 sampled logprob 有限。`native_head_probe` 另核验原生投影与权重原位修改。它们验证新环境可执行，不测训练质量或生产 trainer 的恢复闭环。

## 生产接入验证

在 `.venv-vllm028` 环境中执行。GPU 任务通过 HyperQueue 原生提交取得所需卡，退出后由 guardian 恢复指定旧脚本占用全部八卡；下面是传给 wrapper 的 workload：

```bash
.venv-vllm028/bin/python -m examples.mirroropd.research.studies.execution_consistency.production_probe \
  --model <本地Qwen3目录> --output runs/tim-production/smoke --graphs

# 复用生成轨迹，验证生产 apply_fsdp2、AC、KL、AdamW 和保存恢复。
.venv-vllm028/bin/torchrun --standalone --nproc_per_node=2 \
  -m examples.mirroropd.research.studies.execution_consistency.production_probe \
  --model <同一模型目录> --output runs/tim-production/smoke --phase learner
```

`production_probe` 先在真实 V2 引擎生成两条 256-token 轨迹，再经生产 adapter 与 root/head callback 评分，要求 512 个动作概率逐位一致。随后执行一次 synthetic full-vocab KL 更新、保存/恢复 model+optimizer，导出更新后参数，通过 sleep/wake/refit 验证新参数评分。`--graphs` 验证生产的 `mode=0`、FULL CUDA Graph 与原生 custom ops；省略时测 eager。两条轨迹的 ESS 是闭环检查；长 prefix 的统计结论仍来自原历史轨迹。`--debug` 才保存逐层输出。

`campaign --output <新目录> prepare --original <原50outer目录>` 复用原科学设置和 514 题面板，发布 `setting-differences.json`，重新构建与执行身份相符的 bootstrap banks。`launch` 向独立 GPU 队列提交八卡任务，并启动独立监控进程；监控每 20 分钟向当前 Codex thread 排入巡检消息，supervisor 退出后仍会核验占用恢复。`run` 依次执行 bootstrap 与正式训练；`inspect` 检查指标及 checkpoint；`hook` 可单独检查队列连通性。执行产物均在输出目录，代码与说明维护在本包。

## 正式训练的长历史 TIM / weight lag

`lag_probe` 读取已保存的完整 64 条 rollout 历史，CPU 合并 checkpoint 29/30/31，在独立 GPU 副本上使用生产 adapter 和 V2 action readout 评分。它比较 checkpoint 29 / rollout 30、30 / 31、31 / 32 的 inner 0，再固定 rollout 30/31 比较 16、32 次真实更新后的漂移；另在 checkpoint 30 / rollout 31 上保留参数、轨迹和 readout，仅换回原生 HF backbone。没有重跑 optimizer，也没有 inner 1/2/4/8 的中间状态。

下面的命令从仓库根执行，环境兼容库和 BLAS 合同与生产运行一致。HQ 分配两卡，guardian 只交接该分配，成功或失败退出后恢复旧脚本全八卡：

```bash
export LD_LIBRARY_PATH="$PWD/.venv-vllm028/cuda-compat/usr/local/cuda-13.0/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  hq --server-dir "$HQ_SERVER_DIR" submit --resource gpus/nvidia=2 --cpus 12 --pin taskset \
  .venv-vllm028/bin/python -m gpu_guard run --log runs/tim-probe/worker.log -- \
  .venv-vllm028/bin/python -u -m examples.mirroropd.research.studies.execution_consistency.lag_probe \
  --run runs/tim-aligned-full-vocab-50outer-20261122 --output runs/tim-aligned-lag-20261122

# CPU 重算权重、ESS 和图；绘图使用已有含 matplotlib 的分析环境。
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv-tim/bin/python \
  -m examples.mirroropd.research.studies.execution_consistency.lag_probe \
  --run runs/tim-aligned-full-vocab-50outer-20261122 --output runs/tim-aligned-lag-20261122 \
  --summarize --plot

# CPU 发布已完成的汇总到 SwanLab。
OMP_NUM_THREADS=2 .venv-vllm028/bin/python -m examples.mirroropd.research execution_consistency \
  publish --run runs/tim-aligned-full-vocab-50outer-20261122 --output runs/tim-aligned-lag-20261122
```

评分产物为 `aligned-checkpoint*-rollout*.pt` 和 `native-checkpoint30-rollout31.pt`；`summary.json` 保存同权重 TIM、endpoint lag、严格动作前 prefix 权重、上界截断和双边截断的 ESS、权重尺度与集中度。原 run 的比较读取 `runs/tim-posttrain-20261121/tim-summary.json`，缺少该文件时仍能复算新 run。`--summarize` 不使用 GPU；`--plot` 额外要求 matplotlib。只在完整评分文件保存后跳过已完成的 checkpoint/rollout；复用输出目录时必须保持 run、实现与配置不变。

这组离线回放没有给训练添加 IS；结果与修正语义统一维护在 [TIM 报告](../../../../docs/infra/numerics/train-inference/README.md#对齐以后weight-lag-可以准确计算但长-prefix-修正仍会退化)。
