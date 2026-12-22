# 共享训练的运行环境与资源

本页维护 MirrorOPD 共享训练（`shared_sync`）的当前推荐执行配置、资源分配与启动恢复合同。符号遵循[统一约定](../../theory/符号约定.md)。

- **默认执行模式**：公共领域配方默认 `shared_sync`（8 个 student TP1 副本生成整批回答 → 释放推理状态 → 冻结 teacher 复用同一 8 卡池做 FSDP2 前向并卸载 → actor 更新 student → 同步 8 个推理副本；验证复用同池），通用 verl 配置仍默认 `standalone`（4+4 回退路径）。
- **Python 与 vLLM 0.28 环境**：见[部署说明](../../../../../meituan/README.md#python-与-vllm-028-环境)。本机默认验证环境为 `.venv-vllm028`，运行时显式设置 `PYTHON_BIN` 与对应 `LD_LIBRARY_PATH`。

## 标准训练执行配置

新运行推荐原生 `FLASH_ATTN`（actor 的 `forward_implementation=native`）、`routing_policy=least_inflight` 和 full-vocab `precompute_fused`。`robust_prox` 使用 Triton FP32、词表块 `B=4096`；这里的 B 是词表归约块，不是 token chunk 或训练 batch。显式核对实际 launcher 的 resolved config，历史预设和冻结运行不随文档建议回写。

```yaml
actor_rollout_ref:
  actor:
    fsdp_config:
      forward_implementation: native
  rollout:
    routing_policy: least_inflight
    engine_kwargs:
      vllm:
        attention_config:
          backend: FLASH_ATTN
```

Head-loss 的具体 backend 与 token chunk 按目标配置，普通 `precompute`、`precompute_fused` 和 legacy streaming 分开解释。最新 `robust_prox` 融合与 native/aligned attention 成本见[算子测量](../performance/full-vocab/operators.md)，完整训练参考见[五组八卡 outer 对照](../performance/full-vocab/training.md#paired-outer-20261207)。微基准的加速比不直接换算为 outer 加速。

## 学生与 vLLM 的执行对齐

TII 是明确需要严格训练／推理逐位一致时的历史复现或诊断选项：`forward_implementation=vllm_aligned`、`TRITON_ATTN`、`head_dtype=float32`，并由执行配置派生 batch-invariant 算子和 V2 action readout。它额外约束模型、采样、并行与 kernel，不作为标准训练默认值。

Hopper dense Qwen3、FSDP2/SP1、vLLM 0.28 TP1 的历史对齐验收、CPU 初始化 RoPE 缺陷及修复边界统一见[训练／推理一致性](../numerics/train-inference/README.md)。该页保留 50 outer／800 次更新、checkpoint 29–31 的 950,622 动作回放及短闭环证据；这些局部验收不能扩展为所有模型或完整恢复场景的保证。Native 执行不承诺 TII 的逐位一致性，不能把两种路径混作同一 TIM 对照。

## 启动与配置

环境和模型数据准备完成后，从仓库根目录经统一启动器 [train.py](../../../launchers/train.py) 或 [hq.py](../../../launchers/hq.py) 运行：

```bash
# 1. 无副作用配置与策略校验（不启动 Ray/GPU、不创建实验目录）
.venv-vllm028/bin/python -m examples.mirroropd.launchers.train run \
  --name my-exp --config-yaml /path/to/config.yaml --dry-run

# 2. 共享八卡正式训练（产物统一写入 $MIRROROPD_STORE/models/my-exp/）
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  .venv-vllm028/bin/python -m examples.mirroropd.launchers.train run \
  --name my-exp --config-yaml /path/to/config.yaml

# 3. --tmp 临时 smoke（内置 sampled / full_rkl / full_fkl / mirror profile）
.venv-vllm028/bin/python -m examples.mirroropd.launchers.train run \
  --name smoke-rkl --tmp --smoke-profile full_rkl --dry-run
```

> 历史提示：旧领域 shell 入口已于 Wave 4 退役并锚定于基线提交 `ff7b2ecd0:examples/mirroropd/`（原 `_run_single_teacher_fsdp2.sh`、`run_math_opd_ablation_fsdp2.sh`、`run_code_deepseek_r1_1_5b_fsdp2.sh`、`run_if_deepseek_r1_1_5b_fsdp2.sh`）。领域预算与训练设置仍在 [训练设置](../../settings/训练设置.md) 维护。

### 验证执行配置与四卡八卡启动

领域默认值与速度/显存 profile 统一见 [训练配方](../../settings/训练设置.md#推理执行配置)，E 系列编号和预算见 [消融预设](../../experiments/learning-signal/sampled-controls.md)。本节只维护资源覆盖与执行方法。

```bash
# 仅做初始模型或 checkpoint 离线评测时，使用统一 eval / eval_pool 入口：
.venv-vllm028/bin/python -m examples.mirroropd.launchers.eval \
  --model /path/to/hf --suite all --name my-exp --step u0 --gpus 8

# 四卡训练通过末尾 Hydra override 调整设备数与低显存推理参数：
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  .venv-vllm028/bin/python -m examples.mirroropd.launchers.train run \
  --name my-exp-4gpu --config-yaml /path/to/config.yaml \
  trainer.n_gpus_per_node=4 \
  actor_rollout_ref.rollout.max_num_seqs=96 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.5
```

`data.val_batch_size` 接受 `null` 或正整数；前者全量提交，后者按窗口提交。Graph capture sizes 根据并发上限生成 2 的幂并包含上限；末尾 Hydra 参数可覆盖现有字段。不要同时维护相互矛盾的环境变量和任务脚本默认值。

| 资源或工作量                                     | 四卡到八卡的迁移规则                     |
| ------------------------------------------------ | ---------------------------------------- |
| `CUDA_VISIBLE_DEVICES`、`STUDENT_GPUS`           | 增加已分配设备及整个 shared 池的大小     |
| `TEACHER_GPUS`                                   | 保持 0；teacher 分时使用共享池           |
| `ROLLOUT_TP`                                     | 保持 1，增加独立副本数                   |
| 单引擎并发、显存比例和调度 token 预算            | 保持选定 profile；全机并发由副本数量推导 |
| 全局训练 batch、每题回答数、更新次数和完整评测量 | 保持所选配方预算，不随卡数翻倍           |
| 每卡 actor/teacher micro-token 预算              | 先保持，按目标设备实测调整               |

八卡增加副本，但长回答仍有串行 decode 依赖，速度不保证翻倍。已完成的四卡条件与质量检查见[完整验证实测](../../archive/engineering/performance/2026-10-22-训练与验证性能实测.md#1-完整验证与参数对照)；目标 A100/A800 八卡的完整周期、refit 峰值和 CPU 判分压力仍需单独验收。配置解析通过不能替代这些 GPU 测量。

### 通用运行合同

默认使用本仓库 `.venv-vllm028/bin/python` 的绝对路径，同时设置 driver 和 Ray worker 的解释器，无需依赖终端是否激活环境。已有其他独立环境可设置 `PYTHON_BIN=/absolute/path/to/python`；环境需具备当前 verl 的 V1/TransferQueue 和 verifier 依赖。上游锁文件环境只在显式设置 `VERL_USE_UV=1` 时启用。正式启动要求显式设置 `CUDA_VISIBLE_DEVICES`，并检查所选领域的数据文件；数学默认对应一个训练 parquet 和三个验证 parquet。

每次正式运行的实际命令、Git commit、解析配置、验证输出与 checkpoint 统一落在 `$MIRROROPD_STORE/models/<exp_name>/`（临时 smoke 加 `--tmp` 落在 `$MIRROROPD_STORE/tmp/<exp_name>/`）；正式运行拒绝已有的非空 checkpoint 目录，`--dry-run` 不创建这些目录。CLI 末尾参数仍是原生 Hydra overrides；改变训练步数时需同步调整 `trainer.total_epochs` 与 `trainer.total_training_steps`。

外部存储与模型目录由 [paths.py](../../../paths.py) 与 [registry.py](../../../assets/registry.py) 统一解析（所有运行时产物落在 `$MIRROROPD_STORE/models/<exp_name>/` 或 `$MIRROROPD_STORE/tmp/<exp_name>/`，源码仓库内不留 `outputs/` 或 `ckpts/`）：

```bash
# 查询模型资产的规范或本地加载路径：
python3 -S -m examples.mirroropd.assets.registry --alias Qwen3-1.7B
```

完整外部存储布局见 [外部存储与代码架构规范](../architecture/workspace-and-codebase-layout.md)。FSDP 恢复使用包含 optimizer／extra state 的完整 checkpoint，不把 actor 的 HF 导出当作完整恢复单元；离线分叉与 HF 导出统一使用 `python -m examples.mirroropd.launchers.train {fork,export}`。

正式运行会将 stdout/stderr 同时显示在终端并保存到 `$MIRROROPD_STORE/models/<exp_name>/train.log`。Python 使用无缓冲输出；训练失败时保留非零退出码。启动时打印日志的完整路径，可用 `tail -f <日志完整路径>` 跟踪。`--dry-run` 不创建日志或实验目录。

通过人工源码包部署、没有 `.git` 的目录同样可以启动；此时 `source_commit.txt` 标记版本不可用，`source_changes.patch` 为空。开发机已有本地 Hope 配置时，可通过 `make opd-submit` 提交单机 8 卡任务；`hope/` 不随源码包同步，完整操作见 [提交说明](../../../../../meituan/README.md#提交-8-卡任务)。

正式科研训练和消融实验使用 SwanLab online，启动后核验上传成功与在线 run 链接；云端失败时不得静默回退为 offline/local/disabled。Smoke test、微基准、单点静态读数和 Infra 性能基准仅使用 `console`／本地 JSON，不上传 SwanLab。历史离线日志保留并可补传，不为切换 tracking 重启健康训练或改动活动冻结源码。

后续训练默认在初始状态与每个 outer 完成后读取 heldout RKL/FKL，不在 inner update 读取；仅显式 inner 诊断例外。保存实际 rollout 的无 padding prompt/response token IDs、mask、可用 behavior log-prob、生成权重版本及过滤前回答。历史运行保持其原设置。离线 checkpoint 生成与判分的执行、计时与吞吐口径见[checkpoint 评测](../performance/checkpoint-evaluation/README.md)。

检查 `trainer.n_gpus_per_node`、teacher 池、TP、验证窗口和 Graph 尺寸时，同时核对[配方预算](../../settings/训练设置.md)。已有同名环境变量会覆盖脚本预设；最终 Hydra 参数优先级最高。

带计数的 checkpoint 恢复例子如下。路径须替换为已保存目录；恢复后的配置和预算应与实验设计一致：

```bash
.venv-vllm028/bin/python -m examples.mirroropd.launchers.train run \
  --name my-exp-resumed --config-yaml /path/to/config.yaml \
  trainer.total_training_steps=200 \
  trainer.resume_mode=resume_path \
  trainer.resume_from_path="$MIRROROPD_STORE/models/my-exp/ckpts/global_step_32"
```

计数恢复与旧 checkpoint 的兼容边界见[实施记录](../../archive/engineering/2026-10-21-优势与更新计数原方案.md#6-日志scheduler-与-checkpoint)。

### 从 565a1fda2 到 5b3ccdd30 的脚本差异

该部分统一见[所属正文](../../archive/engineering/2026-10-22-共享训练入口演变.md#runtime-history-从-565a1fda2-到-5b3ccdd30-的脚本差异)。

### 后续实现与当前配置

该部分统一见[所属正文](../../archive/engineering/2026-10-22-共享训练入口演变.md#runtime-history-后续实现与当前配置)。

### 共享与独立池配置

| 环境变量 / 配置                                   | shared_sync                                          | standalone                                 |
| ------------------------------------------------- | ---------------------------------------------------- | ------------------------------------------ |
| `DISTILLATION_EXECUTION_MODE`                     | 公共配方默认                                         | 显式选择；通用 `DistillationConfig` 的默认 |
| `STUDENT_GPUS` → `trainer.n_gpus_per_node`        | 默认 8，代表整个共享池                               | 默认 4，代表 student 池                    |
| `TEACHER_GPUS` → `distillation.n_gpus_per_node`   | 必须 0，`nnodes=0`，不建独立 teacher 池              | 默认 4，`nnodes=1`                         |
| `ROLLOUT_TP`                                      | 必须 1，默认八个副本                                 | 默认 1，副本数依池大小与并行配置推导       |
| `TEACHER_FSDP_TOKEN_BUDGET`                       | 每卡动态前向预算，取值见训练配方，须容纳完整训练序列 | 不用于 vLLM teacher                        |
| `TEACHER_FSDP_DTYPE`                              | 默认 BF16，同时控制存储与前向参数精度                | 不用于 vLLM teacher                        |
| `PARAM_OFFLOAD` / `OPTIMIZER_OFFLOAD`             | 必须 True                                            | 按原配方配置                               |
| `teacher_models.teacher_model.model_path`         | 唯一冻结 teacher 的来源                              | 独立 teacher 服务的来源                    |
| `TEACHER_TP`、`TEACHER_TOKEN_BUDGET` 等 vLLM 参数 | 不构造 teacher 服务，不据此推导副本                  | 控制独立 teacher 服务                      |

Standalone 的 student 与 teacher 资源相加；默认 4+4，也可通过 `TEACHER_GPUS=1` 配成 4+1。Shared-sync 中 `TEACHER_GPUS=0` 不表示没有 teacher。共享 teacher 的 FSDP world size 从 actor 池派生；不能再把它加到八卡总数上。建议通过环境变量选择模式，让脚本一起派生资源配置；直接追加 Hydra override 修改模式时，也必须提供一致的池和 engine 参数。

## Hope 直连入口

**决策：Hope 直接调用统一训练启动器 `examples.mirroropd.launchers.train run`，不再维护 `hope/mirroropd/run.sh` 或已退役的 `run_*_fsdp2.sh` 壳脚本。**

在开发机本地 `hope/mirroropd/mirroropd.hope` 的 `[roles]` 中配置：

```ini
worker.script = bash -lc 'cd "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-hmart-poistar/fanghaotian/MirrorOPD-verl" && CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" VERL_USE_UV=0 exec "${PYTHON_BIN:-.venv-native/bin/python}" -m examples.mirroropd.launchers.train run --name "${EXP_NAME:?EXP_NAME is required}" --config-yaml "${CONFIG_YAML:?CONFIG_YAML is required}"'
```

这是任务容器内的共享挂载路径，不是本机 `/mnt/tidalfs-bdsz01/...` 路径。已有 `CUDA_VISIBLE_DEVICES` 原样保留，缺省时使用该八卡作业内的逻辑设备 `0..7`；原生模式固定 `VERL_USE_UV=0`。Hope 只维护队列、镜像、资源申请、挂载路径与实验环境变量（`EXP_NAME`、`CONFIG_YAML`、`PYTHON_BIN` 等）。依赖检查用 `make native-check`，资产检查用 `make assets-check`；打包/解包与日志上传统一见 [人工传输说明](../../../../../meituan/README.md)。

## 共享训练调度

图中分开的逻辑角色使用同一组物理八卡。CPU verifier、AgentLoop、TransferQueue（TQ）和 driver 不另申请 GPU；actor 与 teacher 的分片模型彼此独立，vLLM 有自己的推理进程、权重和 KV cache。

```mermaid
sequenceDiagram
    participant D as PPOTrainerSync
    participant A as AgentLoop及CPU verifier
    participant S as Student vLLM 八个TP1副本
    participant Q as TQ与ReplayBuffer
    participant T as Teacher FSDP2 八卡
    participant F as Actor FSDP2 八卡
    D->>F: 初始化actor和optimizer，按配置卸载
    D->>T: reset初始化冻结teacher并卸载
    D->>S: 初始化student服务，sleep
    D->>F: 恢复student checkpoint
    F->>S: on_init_end同步student权重并唤醒
    loop 每个训练step
        D->>Q: 登记pending prompt
        D->>A: 提交生成任务
        par 多回答并发生产
            A->>S: 生成token和rollout log-prob
            S-->>A: 返回完整回答
            A->>A: CPU verifier，不调用teacher RPC
            A->>Q: 写轨迹，完成prompt group
        and Driver等待整批
            D->>Q: ReplayBuffer.sample
            Q-->>D: KVBatchMeta，尚无teacher字段
        end
        D->>S: on_sample_end，sleep并释放推理状态
        D->>D: _balance_batch
        D->>T: to(device)，infer_batch，等待futures完成
        alt full-vocab
            T->>Q: 按sample key写teacher hidden和预测位置
            D->>T: to(cpu)，等待卸载完成
            D->>F: 原actor-call，按需捕获MD anchor
            F->>F: hidden / wrapped head / KL-VJP / optimizer，复用多次
        else sampled
            T->>Q: 写teacher logprobs，发布sampled字段
            D->>T: to(cpu)，等待卸载完成
            D->>F: 按方法准备old logprobs / anchor
            D->>D: 按方法执行advantage / correction
            D->>F: sampled loss，backward，optimizer
        end
        F-->>D: 更新结果，按配置卸载训练状态
        opt 保存到期
            D->>F: 保存student checkpoint
        end
        D->>F: on_step_end，同步更新后的参数
        F->>S: naive权重同步，恢复KV cache
        opt 验证到期或最终步
            D->>A: validate=True，逐窗口提交
            A->>S: 使用全部八个student副本生成
            A->>Q: CPU判分后写验证结果，跳过teacher
            Q-->>D: 汇总并清理验证窗口
        end
        D->>Q: 收集指标后清理训练轨迹
        D->>D: 按outer / optimizer坐标写配置选定的logger
    end
```

生成提交在 `prepare_step()` 中开始；AgentLoopManager 的提交返回不表示回答生成完成，真正交接由 ReplayBuffer/TQ 完成。默认 `gen` timer 包含等齐生成/CPU 判分和 student sleep。共享 teacher 在 `_balance_batch()` 后、old-log-prob 前评分；不会插入 optimizer update 或变更生成版本。

Standalone 的生成与各回答 teacher RPC 可以重叠，ReplayBuffer 返回时 teacher 字段已经齐全；之后沿相同 actor、同步与验证链执行。独立 teacher 在 actor 更新和验证时无新评分工作，验证仍只用 student 四卡。其完整拓扑图见[方案 S0](../../archive/engineering/2026-10-21-调度备选与容量设计.md#s0固定-44同步执行)。

## 代码职责与生命周期

当前模块职责、教师上卡／卸载、评分发布和异常清理统一见[教师评分与资源生命周期](../architecture/teacher.md)。跨模块执行顺序见[架构总览](../architecture/README.md)。本页保留启动配置和运行环境说明。

## 数据契约与因果对齐

TQ 的 `sample_keys/sample_partition`、预测位置、response 布局及 mask 分母统一见[样本身份、张量布局与归一化](../architecture/data-and-loss.md)。Teacher 直接对 student 原始 token 序列评分；sampled 概率协议见[教师走读](../architecture/teacher.md#输入与-sampled-输出协议)。

## Actor 更新调用链

当前调用链、mini/micro-batch、批内复用及 scheduler 推进位置统一见[训练循环](../architecture/training-loop.md)。目标计算分别见[Sampled OPD](../architecture/sampled-opd.md)和[Full-vocab](../architecture/full-vocab.md)，更新事实与恢复见[进度说明](../architecture/progress-checkpoint.md)。

## 当前支持范围

共享路径支持单机、V1 sync、单 teacher、相同 DP world size 的 FSDP2、student TP1 和 single-turn；目标包括原 sampled 路径、sampled MDPO 及 full-vocab OPD/MDPO/BPO，具体目标与能力表见[训练循环](../architecture/training-loop.md)。`vllm_aligned`当前验收 full-vocab 训练和 no-grad 动作评分；普通 sampled 动作 readout 在梯度开启时会拒绝，不能仅切执行选项就将其用于 PPO 反向。Actor 参数与 optimizer offload 开启，teacher 无 optimizer，teacher token budget 至少容纳一条完整训练序列。

共享运行约束由当前配置与模型校验裁决，新增模型的实际范围见[兼容性](../model-compatibility/README.md)。原 2026-10-22 的拒绝清单不作为后续 Qwen3-MoE teacher、MiMo 或 Olmo3 接入的依据；通用 fused 模型开关与 KL 专用 backend 分别解释。

目标环境已观察到共享八卡短训练，见[两次运行对照](../../archive/2026-10-23-历史八卡与One-Shot运行对照.md#4-八卡历史与one-shot对照)；后续重点是完整验证、恢复和固定预算周期成本，具体通过条件与证据见[指标与验收](../../settings/指标口径.md)。上游组件的取舍和论文 baseline 来源仍在[调研记录](../../literature/infra/2026-10-21-上游实现与论文基线.md)，不再重复一份待实施文件清单。

<a id="gpu-任务排队"></a>

## 性能基准的启动与输出

Infra 性能基准通过仓库内独立 `torchrun`／launcher 脚本运行，使用显式分配的 GPU，输出 `console` 和本地 JSON。八卡 outer 对照入口为 [outer_training_8gpu.py](../../../benchmarks/outer_training_8gpu.py)；固定 head／attention 对照由[算子性能](../performance/full-vocab/operators.md)链接。运行前检查 profile、工作量和实际配置，生成与 CPU 判分分别计时。
