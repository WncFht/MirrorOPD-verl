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
examples/mirroropd/paths.py          (纯标准库路径与凭据解析，0 内部依赖)
        ▲
        │
examples/mirroropd/launchers/        (唯一生产级入口：配置合成、训练/分叉/导出、标准评测、HQ DAG 生成)
        ▲
        ├── examples/mirroropd/tools/    (纯运维工具：docs 检查、SwanLab/看板同步、独立日志校验；禁止 import studies)
        └── examples/mirroropd/research/ (科学分析与画图：复用 launchers 协议，绝不反向被 launchers import)
```

### 2.1 `launchers/` 核心模块结构

| 模块                | 唯一职责                                                                                                                                                                                                             |
| :------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `presets.py`        | 不可变 `ModelPair` / `Budget` / `Preset` 数据表，零执行逻辑                                                                                                                                                          |
| `config_builder.py` | 纯 Python 配置合成与 `AGENTS.md` 策略校验（正式实验强制 SwanLab online、outer-only RKL+FKL、raw rollout；`--tmp` 强制 console）                                                                                      |
| `train.py`          | `run_train()`（按需清理宿主 `RAY_ADDRESS*` 并注入运行期密钥）、`fork_checkpoint()`、`export_hf()`                                                                                                                    |
| `eval.py`           | 唯一标准离线评测（`--suite {math5_n32, ood3, all}`，`bf16_fast` 高吞吐默认参数，`--gpus K` 原生多卡分片，`--seed-from` 槽位复用）                                                                                    |
| `eval_pool.py`      | 原子 8-GPU 无栅栏 work-stealing 评测池（多 ckpt/多题库 GSS 动态领题、断点续跑、CPU 并行判分）                                                                                                                        |
| `local_venv.py`     | 将项目 `.venv-vllm028` 同步至节点本地 `/tmp/venv-vllm028` 并提供 `resolve_python()`                                                                                                                                  |
| `run_task.py`       | HQ 晚绑定运行入口：任务启动时解析 `/tmp` venv、自动识别 `VLLM_PLUGINS`、注入 `SWANLAB_API_KEY`、幂等跳过已完成节点                                                                                                   |
| `hq.py`             | 统一 HQ 编排与状态 CLI（`submit` / `resume` / `status`）：无副作用 pre-flight 校验、按 step 拆分独立 DAG、默认 8 卡评测打包、`gpu_guard` 集成（详见 [HQ 队列编排与防 Slop 规范](../hq-workflow-and-conventions.md)） |

### 2.2 `research/studies/` 六大研究域

研究包按以下 6 个研究域组织。`python -m examples.mirroropd.research` 默认列出精选可执行命令；其余带 `__main__` 入口的模块可通过完整研究命令名调用。历史删除的脚本从 Git 历史查阅。

1. `coherence_plateau/`：跨题/单 outer/token 级梯度相干性、`G×D×F` 平台解剖与主报告出图；
2. `learning_signal/`：KL 方向与 `f`-散度变体、weighted targets（TOP-D）、off-policy 修正与归一化；
3. `reuse_budget/`：批内 reuse 效率、prefix 漂移与更新预算分析；
4. `rollout_sources/`：state 覆盖、rollout 来源组合、能力筛选与隐状态分析；
5. `teacher_transfer/`：固定状态迁移、跨批/跨教师吸收动力学、权重谱分析与边界对照；
6. `diagnostics/`：TIM 执行一致性、数值精度、终止长度诊断与总表刷新。
