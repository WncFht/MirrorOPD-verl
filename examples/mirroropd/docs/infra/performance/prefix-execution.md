# Prefix 与 GPU 执行实验导航

本页整理此前 OPD infra 证据的归属、复算代码和适用边界，不另复制实验数字或排队状态。学习效果与截断调参归[训练实验](../../experiments/rollout-policy/gpu-scheduling/training.md)，工程结果的图、条件和负例归[执行测量](../../experiments/rollout-policy/gpu-scheduling/measurements.md)。代码现状见[实现地图](../../archive/engineering/architecture-snapshots/prefix-execution.md)，研究判断见[研究总览](../../experiments/rollout-policy/gpu-scheduling.md)。

## 按问题查此前实验

下表的目录以仓库根为起点；同组失败、重试和恢复结果保持原位。`runs/` 中的源码是当次证据快照，当前可复用实现位于表内的 benchmark 包。目录存在、plan 有配置和 GPU 成功完成不可互相替代。

| 问题 / 实验组                         | 原始证据                                                                                                                                     | 活动代码与正文                                                                                                                                                                                               | 能回答什么、不能推出什么                                                         |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------- |
| 原生 shared-sync 阶段与八卡 bubble    | `runs/opd-bubbles-8gpu-20261129{,-retry1}/`                                                                                                  | `benchmarks/profile/opd_bubbles.py`、`analyze_opd_bubbles.py`；[主线训练性能](full-vocab/training.md#共享八卡的阶段与生成长尾reuse12026-11-29)                                                               | 原始完整流程与长尾；NVML 低利用率不等于精确 kernel bubble                        |
| H/方差/a/b/δ GPU primitive            | `runs/prefix-budget-infra-gpu-20261129/`                                                                                                     | `benchmarks/full_vocab/benchmark_prefix_budget.py`；[统计接口和验收](../architecture/prefix-statistics.md)                                                                                                   | 数值、workspace 和归约成本；不含完整训练                                         |
| Chunk session / hidden 捕获           | `benchmarks/full_vocab/probe_chunk_session.py`、`probe_chunk_lifecycle.py`、`probe_decode_hidden.py` 各自指定输出；后续结果在下列 decoder 组 | [公开接口与本机合同](../../literature/infra/signal-stopping.md#本机-vllm-的续写合同)                                                                                                                         | 请求续接、末 token、offset 与释放；不自动保证采样 RNG 或全分布一致               |
| 放置、Graph、cache、CPU 镜像          | `runs/gpu-scheduling-20261129/` 中 `pilot-*`、`graph-*`、`cache-*`、`replicas`、`frozen-mirror`、`frozen-alias`                              | `benchmarks/gpu_scheduling/run.py`、`harness/{worker,frozen}.py`；[执行结果](../../experiments/rollout-policy/gpu-scheduling/measurements.md#实测结果)                                                       | 共享/分卡/分阶段、Graph、缓存、冻结 teacher 交接的分离成本；不同终态不混排       |
| 首轮 Flash pair 放置矩阵              | 同根 `flash-g1-01` 至 `flash-g4-01`，逐 pair plan 与 manifest                                                                                | `pairs.py`、`campaign.py`、`report.py`；[原矩阵](../../experiments/rollout-policy/gpu-scheduling.md#实际覆盖与完成结果)                                                                                      | 明确完成子集；计划中的 G3/G4 不因别组完成而补计                                  |
| 融合 RKL、评分宽度和更新交接          | `runs/prefix-critical-path-20261130/matrix/`，含 `g2-recovery`、`g2-fixed-cohort`、`g4-fixed-cohort`                                         | `critical_path.py`、`critical_report.py`；[关键路径结果](../../experiments/rollout-policy/gpu-scheduling/measurements.md)                                                                                    | 固定 token 数值与 LR0 生命周期；失败、恢复和数值漂移保留                         |
| Decoder hidden 与 HF 重算             | 同根 `hidden-*`、`decoder-pilot-g3{,-ipc}`、`decoder-matrix/`                                                                                | `gpu_scheduling/{decoder_path,decoder_report}.py`、`full_vocab/hidden_drift_report.py`；[逐阶段结果](../../experiments/rollout-policy/gpu-scheduling/measurements.md#阶段时间与-gpu-占用)                    | 去除重复 student backbone；action logprob 接近不等于真实全词表 behavior 已验收   |
| Hidden transport 与批量对齐           | 同根 `same-gpu-hidden-transport`、`peer-hidden-transport*`、`alignment-*`                                                                    | `full_vocab/probe_hidden_transport.py`、`gpu_scheduling/hidden_alignment.py`、`alignment_report.py`                                                                                                          | CPU/IPC、同卡/跨卡与 gather 的局部成本；不将 microbenchmark 倍数解释为完整加速   |
| 幸存 cohort 与评分重放                | 同根 `cohort-prune-g1`、`score-width-g1`                                                                                                     | `cohort_cache.py`、`cohort_report.py`、`width_report.py`                                                                                                                                                     | 本地 padded cache 生命周期；不代表原生 paged scorer 必有同类缺陷                 |
| Pooling hidden/cache/signal           | 同根 `pooling-cache-*`、`pooling-signal-probe*`                                                                                              | `full_vocab/probe_pooling_cache.py`、`probe_captured_score.py`、`pooling_report.py`；[数值证据](../../experiments/rollout-policy/gpu-scheduling/measurements.md)                                             | 后缀覆盖及配对统计；24 个 cut 对照中仍有 2 个差 1 token，未替换正式评分源        |
| cap2K / cap16K 非零 LR                | 同根 `prefix-training-*`、`training-frozen-cap16k-g1`、`training-natural-cap16k-g3`、`continuation/` 的训练与比较结果                        | `prefix_training.py`、`training_report.py`；[训练实验](../../experiments/rollout-policy/gpu-scheduling/training.md)                                                                                          | 36 个正式 arm、576 次实际更新；冻结单批次，不是多 outer 训练加速                 |
| 统计上传八 rank smoke                 | 同根 `training-telemetry-smoke`                                                                                                              | 同上；[上传协议与实际 smoke](../../experiments/rollout-policy/gpu-scheduling/training.md#信号与上传口径)                                                                                                     | 两次实际更新、checkpoint、冻结信号上传；不加入 16-update 排名                    |
| 长程 checkpoint 与新快照任务评测      | 同根 `continuation/evaluations`                                                                                                              | `launchers/checkpoint_accuracy.py`、`tools/checkpoint_accuracy_observer.py`；[reuse 研究](../../experiments/reuse-budget/README.md)                                                                          | 完成 checkpoint、response/score 覆盖和任务准确率；评测完成不等于对应训练方法更优 |
| 更早的 full-vocab / fusion / 原生训练 | 各正文中冻结的来源路径                                                                                                                       | [Full-vocab 算子](full-vocab/operators.md)、[训练性能](full-vocab/training.md)、[Token fusion](../../archive/engineering/performance/2026-11-01-Token融合热点与并发测量.md)、[token budget](token-budget.md) | 各自协议内的算子、执行、optimizer 与容量证据；不与本轮停止实验直接拼接成速度比   |

表中未写出完整 evidence 路径的独立 probe，需使用正文引用的实际输出或显式 `--output`，不能从脚本名字猜测已运行状态。所有新性能判断先回到有 config、输入身份、完成记录和计时范围的 case。

## 结果如何整理与复用

1. **不搬原始 run。** 历史 manifest、绝对路径、checkpoint 和异步 observer 会引用它们；重新编排正文和 reader 即可。失败、重试与排队计划不删除，不算成功样本。
2. **一个问题一份正文。** 纯 infra 入口归本页，详细条件与图保留现有执行测量正文；信号学习效果归训练正文；代码合同归 architecture；未实施决策归 notes。新的 seed 更新已有报告，不再追加独立故事。
3. **分别验收四种事实。** 数值/停止点一致、进程生命周期完成、optimizer 实际应用、GPU guardian 回收各有独立证据；`exit.json` 不能代替其余三项。
4. **历史依赖冻结版本。** 保留原始 JSON 和冻结 SHA，当前代码不添加兼容 reader；新主线写紧凑 Parquet/manifest。报告必须带源码版本、轨迹身份、EOS/采样合同、保留/生成/评分量和时间范围，不从旧 schema 自动推断缺失事实。
5. **新增实验前先统一调用边界。** 当前重构不改变数字、预算或旧 run 设置。尚未通过数值或停止验收的 pooling/TP 路径继续保留为实验，不通过目录整理升级为默认实现。

## 结构重构的基础 GPU 验收

2026-11-30 在 glrm-7 的 8×H800 上运行。目的为验证重构后的数值、冻结源码、停止状态、真实更新和资源回收，不重新进行 placement 排名或预算调参。新代码按职责放在 `gpu_scheduling/{harness,studies,analysis}`，公共源码冻结沿用 `research/runtime/source.py`，排除依赖缓存；数值预算合同为 `positive_expected_fp64_v1`。运行来源与结果在 `runs/infra-refactor-20261130/`，各 source 快照与 SHA 保留本轮工作区实际使用的 tracked/untracked 源码，不以 Git HEAD 代替运行身份。

用户授权在结构整理后停止 checkpoint 评测。job99 取消前保留的快照含 116 个计划 checkpoint，其中 21 个完整完成，93,203 条 response、65,520 条 score；部分生成结果同样保留。只取消该 job 与匹配 root 的 observer，不重启终态监控。guardian 收据记录八卡回收 23.68 秒，旧评测未重新排队。

首轮 job100 在 CUDA 初始化失败：提交环境漏传本机部署所需的 CUDA 13 用户态驱动库路径，尚未进入模型计算。失败与回收收据保留；补齐现有部署配置后用新目录提交 job101。没有修改宿主驱动或杀死外部 GPU 进程。

### 数值与端到端接线

| 验收                | 输入与范围                                                                                                                        | 结果                                                                                   |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| 配对统计探针        | 256 行、151936 词表，随机/相同/近似/尖锐/mask/平移六类 GPU 分布                                                                   | 独立 FP64 参考与 whole/chunk cut 通过；开启统计前后的 loss 与 hidden/head 梯度逐位一致 |
| CUDA 回归           | paired/fused-RKL、真实 laboratory statistics mode、条件目标                                                                       | 76 项通过                                                                              |
| 冻结源码 collection | DeepSeek-R1-Distill-Qwen-1.5B / JustRL-DeepSeek-1.5B；8 prompts；shared resident-round；cap128、chunk64、temperature1、ignore_eos | canonical worker 子进程从冻结包运行，两个 case 完成并正常退出                          |
| 八卡训练            | 同 pair 既有完整 48×2048 batch；40 训练/8 独立 heldout；FSDP2、LR 1e-6、两次更新                                                  | full 与 budget128 各 applied=2；八个 shard 均验证权重变化，模型 checkpoint 完成        |

配对统计约 0.673 ms/256 行、增量 workspace 2.38 MiB；独立 dense FP64 参考约 11.02 ms、2671 MiB。两个 head+KL 约 1.214 ms，加入配对统计约 1.868 ms。这是相同算子探针的成本，不是训练整体加速比。

### 在线停止接线与浪费

| case   | 实际生成 | 保留 | 已生成但丢弃 | collection wall | activation+collection | NVML 平均 util / 单卡显存峰值 |
| ------ | -------: | ---: | -----------: | --------------: | --------------------: | ----------------------------- |
| 无停止 |     1024 | 1024 |            0 |         6.248 s |               8.097 s | 16.8% / 27.48 GiB             |
| B=1    |      512 |  177 |          335 |         2.815 s |               3.783 s | 21.1% / 27.48 GiB             |

B=1 的保留长度 min/median/max 为 13/21/40，八条都在第一个 64-token chunk 检查后停止。生成量减少一半，但仍有 335 个 token 已生成而未进入保留 prefix，说明检查间隔与预算必须分开调。无停止 case 先运行，含额外冷评分成本；预算 case 复用驻留。这两个耗时不能作为无停止/有停止的公平速度对比，也不能据此推荐 B=1。NVML 每 0.2 秒采样；util 与低活跃比例仅为代理，本轮没有 Nsight kernel-union 测量。具体逐卡图由 `analysis.analyze --root <collection> --output <analysis>` 产生，保存在同根 `collection-analysis/`。

本轮 student 统计由 HF 重算，action logprob 与生成端最大差约 0.251 nats；产物明确 `behavior_verified=false`，不把这个停止点解释成已验收的真实 behavior 理论保证。当前实验只验证公共状态能驱动实验 chunk session；正式 trainer 仍完整 rollout 后评分。

### 冻结批真实训练

| 方案  | 训练 token | applied | 初始→第 2 步 heldout 完整 RKL | 第二次 update wall | 采样单卡显存峰值 |
| ----- | ---------: | ------: | ----------------------------- | -----------------: | ---------------: |
| full  |      81920 |       2 | 0.099479→0.099197             |            1.546 s |        16.47 GiB |
| B=128 |      41167 |       2 | 0.099479→0.099308             |            0.437 s |        10.70 GiB |

两组梯度范数均有限，分别约 1.33 与 1.27。首次更新包含额外初始化，耗时分别 4.150 与 3.743 秒，不能与预热更新混在一起算均值。预算版保留约 50.3% token、输入也实际缩短；两步小实验不能判断质量优势，且不能宣称省掉已经发生的冻结轨迹生成/teacher 评分。SwanLab：[full](https://swanlab.cn/@wnc/prefix-budget-pilot/runs/iup5h2em)、[budget128](https://swanlab.cn/@wnc/prefix-budget-pilot/runs/l1595trs)。job101 全部五个任务成功，逐任务 guardian 收据均确认占卡恢复，最大回收约 23 秒。

另用 job102 运行 `studies.prefix_training --capture-prefix-statistics`，验证本轮迁出的 worker writer。八卡完成两次真实更新与 checkpoint；只在首次更新前记录，16 个 microbatch shard 共含 40 条互不重复轨迹、81920 个 token，各 rank 恰好 5 条。逐 shard manifest 与 Parquet SHA 检查通过，第二次更新未重复写盘；metadata 保留 `current_pre_update_recomputed` 与 `behavior_verified=false`。[统计 smoke](https://swanlab.cn/@wnc/prefix-budget-pilot/runs/hpovmnse) 只验证接线，不与前两组跨进程训练作逐位相同声明。原始验证收据为同根 `capture-smoke-verification.json`。

### 干净 Git 源码的依赖与真实更新复验

完成未提交源码、研究材料和证据归属整理后，以提交 `e753b37a47f588906744a2074abfea7f426e9fe9` 的独立干净 checkout 复验，模块加载路径核对来自该 checkout。输入仍为上述 1.5B pair 的固定 48×2048 batch，40 条训练、8 条 heldout；两组均启用首次更新前的 worker 统计捕获。原始配置、日志与核验收据保存在 `runs/git-closure-20261130/`。这组覆盖评测依赖闭包和真实更新，不新增 placement 或预算优劣结论。

| 验收                 | 实际条件                                                           | 观察                                                                                                                |
| -------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| 干净源码 CPU 合同    | JSONL/恢复、评测 transport、launcher、observer/hook、原生采样诊断  | 32 项通过                                                                                                           |
| CUDA 数值与梯度      | 六类配对分布、whole/chunk cut、条件目标、prefix VJP 与加权 teacher | 76 项 CUDA 回归与两组独立梯度探针通过；开启统计前后 loss/梯度逐位一致                                               |
| 评测生成、评分与恢复 | MATH500/AMC23/AIME24 各 2 题×2 samples，response cap128            | 12 response、12 score；评分均正常返回，全部因长度结束且得分为 0；缺换行与半条尾记录恢复后原记录 hash 不变，无新生成 |
| 八卡 full            | LR 1e-6、2 updates、81920 训练 token                               | applied=2，全部 rank 权重变化；8 checkpoint shards 与快照完成                                                       |
| 八卡 B=128           | 同批输入与 LR，41167 保留 token                                    | applied=2，全部 rank 权重变化；8 checkpoint shards 与快照完成                                                       |

评测仅验证传输、判分和续跑，不采用标准长 response 协议，因此 0/12 不用于模型能力判断。首次独立验收 job103 漏传正式 launcher 已使用的 `VLLM_WORKER_MULTIPROC_METHOD=spawn`，vLLM 在模型生成前因 fork 后 CUDA 重初始化失败；补齐启动环境后 job104 重试，保留原失败与 guardian 收据，不修改已绑定输入或覆盖完成记录。

| 方案  | 完整 heldout RKL：初始→第 2 步 | 首次/第二次更新 | 采样单卡显存峰值 | SwanLab                                                                |
| ----- | ------------------------------ | --------------- | ---------------- | ---------------------------------------------------------------------- |
| full  | 0.099479→0.099283              | 5.482 / 0.773 s | 16.47 GiB        | [full](https://swanlab.cn/@wnc/prefix-budget-pilot/runs/2tvxpctw)      |
| B=128 | 0.099479→0.099221              | 4.049 / 0.434 s | 10.70 GiB        | [budget128](https://swanlab.cn/@wnc/prefix-budget-pilot/runs/rbkmpiup) |

首次更新包含统计传输与落盘，不能与不捕获的历史耗时直接比较。两组梯度范数约 1.33/1.27，均有限。训练曲线只有两次更新，不能依据末点的细小差异排序质量；冻结批筛选也不节省原始生成或 teacher 评分成本。

两组统计逐文件核验 SHA-256 与轨迹 hash：分别 16/8 个 shard、各 40 条不重复轨迹，八个 rank 各 5 条，token 总量分别为 81920/41167，第二次更新没有重复捕获。产物保留 `current_pre_update_recomputed`、`behavior_verified=false`。原生 V2 fusion 另以 α=0/0.5/1 和温度/top-k/top-p 共五个单位置 case 对照独立 FP64 oracle，支持集全部一致，最大 action logprob 误差 7.30e-7，最大概率误差 2.90e-7；这不覆盖任意 pair、TP 或长轨迹。首次 fusion 探针误用了普通评测的禁插件环境，spawned worker 未注册模型；按既有 fusion launcher 配置启用专用插件后 job105 通过。

job103–105 所有实际启动的 GPU 任务均有占用恢复收据；失败评测和失败 fusion 的回收分别为 7.10/8.18 秒，八卡训练最大 23.69 秒，最终 fusion 为 8.14 秒。数值、训练、恢复和回收的[紧凑核验结果](data/prefix-clean-source-acceptance.json)保留源码身份与实际观测，完整日志仍在原始运行根。

当前代码结构验收已完成。正式 online trainer、全局空保留批次跳过更新、任意模型/词表/TP 组合仍按原提案独立门控；没有为通过实验而 clamp 长度、重采样或伪造 applied/behavior 事实。

<a id="justrl-longrun-budget"></a>

## JustRL long-run：训练前缀缩短后的实际时间

五组 8×H800、160 optimizer updates、reuse16、batch64 的任务设置、RKL 和完整 50 checkpoint 评测归[JustRL 前缀预算报告](../../experiments/reuse-budget/prefix-budget/justrl-hard-budget.md)。此处讨论同批证据的执行成本。五组均完整生成再选择训练前缀，不属于在线生成停止实验。

![完整 outer 时间和 update 中的评分开销](../../experiments/reuse-budget/prefix-budget/figures/timing.png)

图：左侧比较十个已完成 outer 的 wall time；右侧把累计 update_actor 时间拆成 heldout readout 与其余部分。其余部分仍含 actor 调度与其他开销，不是纯 GPU kernel 时间。评分量来自每次更新后的 evaluation_seconds，已包含在 update 内，不能再次加到完整 outer 时间。曲线不包含启动初始化与独立 checkpoint accuracy 评测。

| 方案  | 完整 outer 累计 / 分钟 | Update 累计 / 分钟 | 其中 heldout readout / 分钟 | Update 减 readout / 分钟 |
| ----- | ---------------------: | -----------------: | --------------------------: | -----------------------: |
| full  |                  94.59 |              47.53 |                       32.78 |                    14.76 |
| B128  |                  90.62 |              41.95 |                       32.82 |                     9.13 |
| B256  |                  92.96 |              44.29 |                       32.55 |                    11.74 |
| B512  |                  94.70 |              46.06 |                       32.68 |                    13.38 |
| B1024 |                  94.66 |              47.44 |                       32.47 |                    14.97 |

B128 的 update 减 readout 部分比 full 低约 38.1%，但完整 outer 总时间只低约 4.2%。固定 readout 的约 33 分钟以及完整生成成本限制了总收益。这里比较的是不同训练轨迹、不同进程的观察值；Full/B128 与其余组的冻结源码也不同，不作为隔离后的算子加速比。没有完整连续 GPU activity 采样，不从计时差额或瞬时 nvidia-smi 推算 bubble 面积。

Infra 的可验证方向是：同轨迹测量物理裁剪的 update 成本；把每 inner readout 的科研观测开销单列；再用独立实验评估 chunk 继续生成前打分的收益和等待。降低评分频率会改变研究观测协议，应作为新对照，不能回写这批结果。取数与复算统一使用研究报告的 summary 和生成器，不建立另一套时间 reader。
