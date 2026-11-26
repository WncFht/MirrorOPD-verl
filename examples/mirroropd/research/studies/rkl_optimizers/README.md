# Reuse、状态权重与 optimizer 实验

本包维护训练分支准备、每次真实 optimizer 更新的 heldout 读数、参数消融与曲线分析。科学设置和结论见[逐 inner bank 诊断](../../../docs/experiments/reuse-budget/inner-bank/README.md)。

## 代码与数据位置

| 内容                                           | 归属                                                             |
| ---------------------------------------------- | ---------------------------------------------------------------- |
| 训练与每 inner 读数                            | `reuse_compare.py`、`reuse_forks.py`                             |
| power／VESPO-prefix／rational 消融             | `reuse_weight_sweep.py`                                          |
| 固定生成来源与切换                             | `reuse_sources.py`、`reuse_source_switch.py`                     |
| 本地健康巡检、ETA、反弹统计                    | `reuse_monitor.py`、`reuse_inspection.py`                        |
| SwanLab 对齐坐标                               | `swanlab_axes.py`、`swanlab_dashboard.py`                        |
| 第二台机器的独立 online 续训                   | `remote_online.py`、[交接说明](remote-online.md)                 |
| 实际配置、队列计划、日志、checkpoint、冻结源码 | 仓库根 `runs/reuse-compare-20261124/`                            |
| 通用资源队列                                   | 仓库同级 `../cluster_tools/gpu_queue/`；直接调用，不设项目适配层 |

`runs/` 中的 `campaign-plan.json` 是当前本机顺序的来源；`weight-sweep-plan.json` 是消融计划，`weight-sweep-status.json` 记录其实际活动 arm。消融巡检使用 `inspect --sweep-only`；只统计显式 `selected_arms`，或 `continue_campaign=false` 时的 `delegation.remaining_arms`，否则使用计划声明的顺序。须同时核对状态时间、进程和指标。计划描述一次执行，不应移进源码后让活进程继续读取旧副本。

`<arm>/metrics.jsonl` 保存逐更新指标；`evaluation-256-64/events/outer-N/` 的 N 是本研究 callback 使用的 optimizer 更新坐标。`checkpoints/global_step_N/` 的 N 则是 trainer outer 计数，实际应用次数读取 `trainer_state.json` 的 `actor_optimizer_step`。两者不要混用。

固定模型和 bootstrap 保持只读；新的运行输出进入单独的 `runs/<任务名>/`。长期代码和交接说明在本包维护，正文和精选证据在 docs，不在运行目录继续添加补丁脚本或另建一套报告。

## 执行与完成契约

队列依赖为同级 `cluster_tools` 的 `63ceeef72d8381aac7e3e6b32cd2f786424c7611`；该版本提供公开进程身份接口和条件巡检策略。保留完整工具仓库，在独立工具工作树定位此版本后，以训练环境 editable 安装；不要在活跃 guardian 所用目录切版本。环境安装与本机八卡验证见 [remote-online 环境说明](remote-online.md)，其 online 启动命令不用于 sweep。

`reuse_weight_sweep launch` 直接提交持久任务并返回 job ID，不再依赖等待客户端存活；同主机的活动提交重复调用返回已有收据。收据使用主机名区分，队列仍使用目标主机自己的 state。`run` 必须由队列提供八卡 reservation；共享输出根通过原子目录 `.weight-sweep-writer/` 独占写入。异常退出会释放租约；进程被强杀时租约保留，核对 `owner.json` 的主机与任务确已退出后才能人工移除，不能凭本机找不到远端 PID 自动接管。

已有 `training-completed.json` 的臂继续跳过，不重新训练。新完成标记由 `reuse_validation.py` 验收后写入：checkpoint 中实际 applied 坐标达到目标；逐更新日志完整且 loss/梯度有限；原生 model、optimizer、extra_state 各八份且非空，另含 data 与 reuse control；固定双 bank 每 inner 的有效行数完整且 RKL 有限。验收只读元数据与分片大小，不等于逐 tensor 检查或一次真实恢复训练。GPU 回收成功由独立 queue 收据证明。

## 条件监控

训练需要通知时，显式运行 `.venv-vllm028/bin/python -m examples.mirroropd.research.studies.rkl_optimizers.reuse_monitor --root <输出根>`；不要另装周期任务。默认每 1200 秒通知一次，退出后等待 120 秒做一次检查，排队期间静默。旧 `reuse_compare watch` 只转入同一个入口和单实例锁。状态和 inspection 保存在 `monitor/<hostname>/`，恢复时核对本机 boot、namespace 和 UID，发送失败不推进已送达时间。

`CODEX_THREAD_ID` 指定接收会话，`--remote` 或 `CODEX_QUEUE_REMOTE` 可指定消息服务；不把主机名或服务 socket 写进源码。`--state-dir`、`--interval`、`--exit-grace` 提供显式覆盖；覆盖 state-dir 不改变按主机和输出根确定的单实例锁。通知端只请求检查，不自动重启实验。占卡和故障回收独立由 queue guardian 负责。

Sweep ETA 使用逐 inner 完整 manifest 的时间间隔，以及已完成臂的实测加载/生成开销；只包含选定队列。共享磁盘竞争、checkpoint 保存和异常重试仍会影响预测，启动样本不足时显示等待计时数据。
