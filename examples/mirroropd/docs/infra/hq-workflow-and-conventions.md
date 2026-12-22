# HyperQueue 队列编排与防 Slop 工程规范

本文为 MirrorOPD-verl 在本地多卡集群上使用 HyperQueue（HQ）与 `gpu_guard` 的唯一操作手册，也是对话压缩（compaction）后恢复上下文的快速查阅基准。

## 1. 架构边界与防 Slop 铁律

1. **不魔改 HQ 调度内核**：集群运行已打 `consumer-wakeup.patch` 的 `hyperqueue-v0.27.0-consumer-wakeup-1`；所有实验编排、pre-flight 校验、多卡打包与幂等续跑统一收敛在 [hq.py](../../launchers/hq.py) 与 [runtime.py](../../launchers/runtime.py)。
2. **禁止新建一次性提交脚本**：严禁再手写 `submit_*.py` 复制 `_toml_env` / `_task_block` / `hq job submit-file`。所有新实验必须通过 [hq.py](../../launchers/hq.py) 的 `submit` / `resume` 提交，或编写纯声明式 `jobs.toml`。
3. **严格单向依赖 DAG**：`paths.py` & `assets/` ← `launchers/` ← `research/` & `benchmarks/`，`tools/maintenance/` 独立依赖 `paths.py`。`launchers/` 绝不反向 import `tools/` 或 `research/`（由 `tests/examples/test_architecture_on_cpu.py` 强制门禁）。
4. **外部存储唯一事实源**：所有模型、ckpt、日志与评测产物落在 `MIRROROPD_STORE`（默认工作区同级 `mirroropd_store/`），源码仓库内不留运行时产物（详见 [外部存储与代码架构规范](architecture/workspace-and-codebase-layout.md)）。
5. **TOML 零明文密钥**：严禁把 `SWANLAB_API_KEY` 写入 `workflow.toml` 或源码；由 [runtime.py](../../launchers/runtime.py) 在任务启动时通过 `paths.load_swanlab_key` 注入。正式实验强制 SwanLab online，`--tmp` 试跑强制禁用 SwanLab。

## 2. 集群拓扑与资源配额

当前 `hq worker list` 实测节点拓扑如下（提交资源声明必须匹配以下上限）：

| Worker   | 定位            | CPU 上限         | GPU 上限          | 内存上限      | 典型任务                                   |
| :------- | :-------------- | :--------------- | :---------------- | :------------ | :----------------------------------------- |
| Worker 5 | 主计算节点      | `2x72`（144 核） | `gpus/nvidia = 8` | `1843.20 GiB` | 8 卡训练、`--eval-gpus 8` / `4` 评测生成   |
| Worker 6 | 独立 CPU/Grader | `12` 核          | `0`               | `64.00 GiB`   | `export`（≤12 核）、`eval_score`（≤12 核） |

- **CPU 任务核数硬限制**：`export_cpus` 与 `score_cpus` 必须 `<= 12`，这样可调度到 Worker 6 与 Worker 5 上的下一轮 8 卡训练并行，不抢占计算资源。
- **多卡离线评测** 使用 eval_pool.py（`../../launchers/eval_pool.py`）。每张卡启动独立生成进程，按剩余样本动态领取任务。多检查点可共用一次 GPU 申请，空闲进程提前转到下一个模型。独立 CPU 判分可与下一轮生成重叠。
- **单一调度权威**：GPU 任务默认通过 `gpu_guard run` 包装（hq.py（`../../launchers/hq.py`）默认开启，可用 `--no-gpu-guard` 关闭）；禁止混用 `gpu_occupy` 与 HQ 抢占同一批设备。

## 3. 标准操作手册（Compaction 后即看即用）

### 3.1 提交前无副作用校验（Dry-Run）

`--dry-run` 会执行完整 pre-flight 校验（正整数 `steps`、`eval_gpus ∈ {1,2,4,8}`、`export/score_cpus <= 12`、`ppo_max_token_len_per_gpu >= max_prompt + max_response`、续训 `update_budget.total >= saved_total`、路径存在性），并把生成的 TOML 打印到标准输出，**不创建任何目录或文件**：

```bash
export HQ_SERVER_DIR=/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/cluster_tools/state/bsud-quicksilver-glrm-7/hq
python3 -m examples.mirroropd.launchers.hq submit \
  --name my-exp --steps 80,160,240 --config-yaml /path/to/config.yaml --eval-gpus 8 --dry-run
```

### 3.2 正式提交与批量 `jobs.toml`

单实验提交（去掉 `--dry-run`）：

```bash
python3 -m examples.mirroropd.launchers.hq submit \
  --name my-exp --steps 80,160,240 --config-yaml /path/to/config.yaml --eval-gpus 8
```

多实验批量队列只需维护一个纯声明式 `jobs.toml`（零 Python 样板代码）：

```toml
[[job]]
name = "rkl-ema-tau0p15-u240"
steps = [80, 160, 240]
mode = "train_eval"
suite = "all"
eval_gpus = 8
priority = -10
config_yaml = "/mnt/.../mirroropd_store/models/rkl-ema-tau0p15-u240/config.yaml"

[[job]]
name = "rkl-s0-7k-u160"
steps = [80, 160]
mode = "eval_only"
suite = "all"
eval_gpus = 8
```

执行批量提交：

```bash
python3 -m examples.mirroropd.launchers.hq submit --jobs-toml jobs.toml --dry-run
python3 -m examples.mirroropd.launchers.hq submit --jobs-toml jobs.toml
```

### 3.3 一站式状态与故障查看

合并输出 HQ 队列状态、`gpu_guard` 每卡显存/利用率/回收状态以及失败任务报错：

```bash
python3 -m examples.mirroropd.launchers.hq status
python3 -m examples.mirroropd.launchers.hq status 519 520
```

### 3.4 断点续跑与跳过已完成节点（Auto-Resume）

当某一步（例如 `u240`）导出或评测中断时，直接运行 `resume`：系统自动检查 `ckpts/` 与 `evals/*/summary.json`，跳过已完成的 `export` 和 `eval`，只提交缺失的节点：

```bash
python3 -m examples.mirroropd.launchers.hq resume \
  --name my-exp --steps 80,160,240 --suite all --eval-gpus 8 --dry-run
```

### 3.5 多 Checkpoint 无栅栏弹性评测池（`eval-pool`）

查询多检查点产物可用 `python3 -m examples.mirroropd.launchers.hq status --eval-targets targets.json`。文件是包含 `name`、`step`、`suite` 和可选 `tmp` 的 JSON 对象列表。状态读取轻量进度记录，区分生成、评分和完成。已完成 token 数不含仍在解码的长回答。

当一次需要评测多个 checkpoint 或多套 benchmark 时，使用 eval_pool.py（`../../launchers/eval_pool.py`）将全部目标合并提交为 **1 个原子 8-GPU HQ 任务**。各卡动态领取尚未生成的请求，处理完本卡已经领取的全部请求后即可切换至下一个检查点。其他卡仍在解码时无需等待它们。已经进入单卡队列的请求不能跨卡搬移，最后一轮仍可能出现长尾。

```bash
python3 -m examples.mirroropd.launchers.hq eval-pool \
  --target exp1:80:/path/to/u80/hf:all \
  --target exp1:160:/path/to/u160/hf:all \
  --target exp2:80:/path/to/exp2/u80/hf:all --dry-run
```

[评测池](../../launchers/eval_pool.py)对含 24,576 token 及以上回答上限的套件，默认单次最多领 32 条，每卡最多 128 条活跃序列、160 条排队及活跃请求合计。之前的 512 条窗口容易在最后几张卡的队列里积压长答。新上限限制预领量，不改变采样种子、回答上限、判题协议和 KV 精度。进度数字只在回答结束后增加，排查停滞还应核对引擎的实时生成速率、活跃请求及启动日志。

恢复时先核对模型、题单和协议指纹，再核对已保存回答的题号、采样号和 ID。只有评分、完成计数、指标和摘要一致时才跳过评分。未写完的末行可备份修复，文件内部的损坏或相同槽位的冲突记录必须报错。研究用的`单词分支` (`ff7b2ecd0:examples/mirroropd/research/studies/coherence_plateau/decision_forks.py`) 与`交叉续写` (`ff7b2ecd0:examples/mirroropd/research/studies/coherence_plateau/prefix_handoff.py`) 另用`单写者分片恢复` (`ff7b2ecd0:examples/mirroropd/research/studies/coherence_plateau/shard_resume.py`)，按原卡、原分片最多自动重试一次，不重做已经返回的请求。

**12 月 16 日八卡运行记录。** 作业 587 使用原配置，588 使用上述新配置。六份评测各 10,283 答，逐条核对样本、种子、协议及评分，合计 61,698 答。吞吐按每个检查点首次领题到发布的时间计算，单位为输出 token/s。不同检查点可并行，不能将各自用时相加估算总墙钟时间。

| 步数 | 587 输出 token | 588 输出 token | 587 吞吐 | 588 吞吐 |   变化 |
| ---- | -------------: | -------------: | -------: | -------: | -----: |
| u80  |     85,508,764 |     84,980,222 |   20,544 |   24,629 | +19.9% |
| u160 |     78,341,628 |     85,239,946 |   18,392 |   23,603 | +28.3% |
| u32  |     97,679,440 |    133,069,631 |   18,501 |   20,173 |  +9.0% |

587 与 588 分别评测 RKL 1e−5 和 2e−5，权重与回答长度均不同，表中的变化不能归因于调度。u32 的单次评测从约 5,280 秒增至 6,596 秒，长回答仍会延迟最后一批完成。

## 4. 晚绑定运行入口与按 Step 独立 DAG

- **为何不再受「TOML 冻结」困扰**：HQ 提交的任务命令统一调用 [runtime.py](../../launchers/runtime.py)。科学参数与 GPU 数量在提交时冻结；而节点本地 `/tmp/venv-vllm028` 同步切换、`RAY_enable_worker_prestart=1`、`VLLM_PLUGINS=mirroropd_fusion` 自动识别以及 `SWANLAB_API_KEY` 注入全部在任务**真正拿到卡启动那一刻**解析。
- **按 Checkpoint 拆分独立 DAG**：当 `steps = [80, 160, 240]` 时，[hq.py](../../launchers/hq.py) 为每个 step 生成独立的 `export_u<s> -> eval_generate_u<s> -> eval_score_u<s>` 链条。即使 `u240` 缺失导致其自身失败，也不会 `ABORT` `u80` 和 `u160` 的评测。

## 5. 常见故障排查速查表

| 现象                                                    | 根因                                                   | 处理方式                                                                               |
| :------------------------------------------------------ | :----------------------------------------------------- | :------------------------------------------------------------------------------------- |
| `Reuse checkpoint budget or optimizer progress differs` | 续训 `update_budget.total` 小于原 ckpt                 | 修改 `config.yaml` 中 `trainer.update_budget.total` 并跑 `hq.py submit --dry-run` 验证 |
| `AssertionError: max_token_len < max_seq_len`           | `ppo_max_token_len_per_gpu` 未覆盖 `prompt + response` | `hq.py submit` pre-flight 会直接拦截；调大至 `>= max_prompt + max_response`            |
| `MirrorOPDFusionForCausalLM not supported`              | `VLLM_PLUGINS` 未设为 `mirroropd_fusion`               | 使用 [runtime.py](../../launchers/runtime.py) 启动，会自动读取 `config.json` 注入      |
| 某卡 `gpu_guard` 长期 `reclaiming` 或阻塞               | 外部进程占卡                                           | `hq.py status` 查看占卡状态，确认无残留外部进程                                        |
| `eval_score` 抢占 8 卡 Worker 5                         | `score_cpus > 12` 无法落到 Worker 6                    | 保持 `score_cpus <= 12`（默认 `12`）                                                   |
