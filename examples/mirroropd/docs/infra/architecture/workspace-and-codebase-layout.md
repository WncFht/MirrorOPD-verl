# MirrorOPD 外部存储与代码架构规范

本文定义 MirrorOPD 的长期外部存储布局、单向代码分层与防腐化工程规范，作为训练、评测、机理探针与清理脚本的唯一基准。

## 1. 外部存储架构：`mirroropd_store/`

源码仓库 `MirrorOPD-verl/` 内不存放任何运行时数据、checkpoint、临时日志或评测缓存。所有动态产物统一落在仓库同级工作区 `MIRROROPD_WORKSPACE`（默认 `/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data`）下的 `mirroropd_store/`（环境变量 `MIRROROPD_STORE` 可覆盖），按实体内聚和生命周期分为三个正交目录：

```text
$MIRROROPD_WORKSPACE/
├── model/                          # 只读基础模型资产 (Qwen3-1.7B, Qwen3-4B-Instruct-2507 等)
├── data/
│   └── benchmarks/                 # 唯一权威评测题库 (math5_questions.json, ood3_questions.json)
├── MirrorOPD-verl/                 # 纯源码 Git 仓（代码、测试、文档与正文插图）
└── mirroropd_store/                # 本项目唯一外部数据根（所有 git worktree 共享）
    ├── tmp/                        # ① 临时草稿区：smoke / debug / microbench / 试跑
    │                               #    规则：随时 `rm -rf tmp/*` 零损失；--tmp 默认落盘此处且禁传 SwanLab
    ├── models/                     # ② 模型实体区：1 个模型（含基座 u0 或训练实验）= 1 个自包含目录
    │   ├── <base_model>/
    │   │   └── evals/u0/{math5_n32, ood3}/
    │   └── <exp_name>/
    │       ├── config.yaml         # [常驻 ~10KB] 完整训练配置
    │       ├── meta.json           # [常驻 ~1KB]  6 字段纯文本：name, git_commit, swanlab_url, parent, created_at, model_path
    │       ├── logs/               # [常驻 ~5MB]  train.log, hq.log, metrics.jsonl
    │       ├── rollouts/           # [按需保留]   无 padding 原始轨迹 (token IDs / logprobs / weight_version)
    │       ├── ckpts/              # [重资产]     global_step_<outer>/ 与 u<update> 符号链接 (FSDP 分片与合并 HF 权重)
    │       └── evals/              # [常驻]       u<step>/<suite>/{summary.json, scores.jsonl, meta.json}
    └── analyses/                   # ③ 跨模型机理探针区：交叉分析输出
        └── <analysis_name>/
            ├── results.json        # [常驻] 论文图表直接数据源
            ├── meta.json           # [常驻] 输入模型列表、git_commit、日期
            └── logs/               # [可删]
```

现有迁移评测目录中，部分仅含 `meta.json`、`metrics.json` 和 `scores.jsonl`，属于结果归档，尚未具备上述自包含训练实体与评测恢复能力。缺少 `responses.jsonl`、`inputs.json` 或模型内容身份的归档不能用作 `--seed-from` donor，也不能独立重判；需要回到元数据指向的历史来源。新入口写出完整绑定、响应与摘要，不回写历史冻结配置。

### 1.1 空间回收与轻量备份

- **清理临时垃圾**：`rm -rf $MIRROROPD_STORE/tmp/*`。
- **释放 95%+ 磁盘空间且保留全部论文数据源**：仅删除 `ckpts/`（以及不再需要重判时的 `rollouts/` 和 `responses.jsonl`），`config.yaml`、`meta.json`、`logs/`、`summary.json`、`scores.jsonl` 与 `analyses/*/results.json` 原样保留。
- **单行轻量备份**：

    ```bash
    rsync -av --exclude='ckpts/' --exclude='rollouts/' --exclude='responses.jsonl' \
      "$MIRROROPD_STORE/models" "$MIRROROPD_STORE/analyses" <backup_dir>/
    ```

## 2. 单向代码分层与依赖契约

```text
examples/mirroropd/paths.py & assets/  (Layer 1a：纯标准库路径、凭据与模型注册表，0 上游内部依赖)
        ▲
        │
examples/mirroropd/launchers/          (Layer 1b：唯一生产级入口：策略校验、训练/分叉/导出、标准评测、HQ DAG 编排)
        ▲
        ├── examples/mirroropd/tools/maintenance/ (Layer 1c：纯仓库文档与契约维护，禁止 import launchers/research)
        ├── examples/mirroropd/benchmarks/        (Layer 3a：8 个活跃原生性能与算子验收基准)
        └── examples/mirroropd/research/          (Layer 2 core/runtime/backends + Layer 3b studies，绝不反向被 launchers import)
```

### 2.1 `launchers/` 核心模块结构

| 模块             | 唯一职责                                                                                                                                                                                                                                            |
| :--------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `policy.py`      | 纯 Python 策略校验与 `--tmp` smoke 配置合成（正式实验强制 SwanLab online、白名单 `EvaluationCoordinator` / `PerInnerReadout`、拒绝已退役 `compact_panel`；`--tmp` 强制 console）                                                                    |
| `checkpoints.py` | FSDP2 分片校验、`resolve_checkpoint()`、`publish_checkpoints()`、`fork_checkpoint()`、`export_hf()`（含 `export_source.json` 校验）与 `TRAIN_COMPLETE` 绑定核验                                                                                     |
| `callbacks.py`   | 生产训练回调 `PerInnerReadout`（显式 `heldout_cadence ∈ {"outer", "inner"}` 与步轴映射）                                                                                                                                                            |
| `train.py`       | 统一训练入口 `run` / `fork` / `export`（接受 `--config-yaml` / `--config-json` / `--tmp --smoke-profile`，清理宿主 `RAY_ADDRESS*`、注入运行期密钥、校验全部 checkpoint 并落盘 `TRAIN_COMPLETE`）                                                    |
| `eval.py`        | 唯一标准离线评测（`--suite {math5_n32, ood3, all}`，`--gpus K` 多卡分片，`--seed-from` 槽位复用，权威只读 `is_eval_complete()`）                                                                                                                    |
| `eval_pool.py`   | 原子 8-GPU 无栅栏 work-stealing 评测池（多 ckpt/多题库长连接动态领题、租约围栏、断点续跑、CPU 并行判分）                                                                                                                                            |
| `runtime.py`     | HQ 晚绑定运行入口与本地 venv 同步（同步 `.venv-vllm028` 至节点本地 `/tmp/venv-vllm028`、识别 `VLLM_PLUGINS`、注入 `SWANLAB_API_KEY`、提供标准库 `exclusive_lock`、幂等跳过已完成节点）                                                              |
| `hq.py`          | 统一 HQ 编排与状态 CLI（`submit` / `resume` / `status` / `reprioritize` / `eval-pool`）：无副作用 pre-flight 校验、按 step 拆分独立 DAG、默认 8 卡评测打包、`gpu_guard` 集成（详见 [HQ 队列编排与防 Slop 规范](../hq-workflow-and-conventions.md)） |

### 2.2 `research/studies/` 三大活跃研究域

研究包采用两层结构：Layer 2 公共底座（`core/`、`runtime/`、`backends/`）与 Layer 3 三个活跃研究专题。`python3 -S -m examples.mirroropd.research` 默认列出 14 个精选可执行命令，加 `--all` 列出全部 29 个可发现命令（含 15 个 `offline_fkl.plotting.*` 出图脚本）。八个已完结的 2026-10/11 历史研究域（`teacher_transfer/`、`fixed_transfer/`、`rkl_optimizers/`、`reuse_budget/`、`rollout_sources/`、`learning_signal/`、`feature_learning/`、`weighted_targets/`）已退役并永久锚定于基线提交 `ff7b2ecd0`。

1. `offline_fkl/`：零验证器离线 Full-FKL 预热、P0 四臂配置与原始 rollout 审计、原生算子标定/交叉评估/响应与弦扫描、泛函缩放律预测与出图；
2. `coherence_plateau/`：跨题/单 outer/token 级梯度相干性、批加权杠杆、`G×D×F` 平台解剖与优化器动量重放探针；
3. `diagnostics/`：训练步时与 CUDA decode trace 汇总、policy 运行分析/对比与出图、实验清单与本地 `wandb-logs` 总表刷新。
