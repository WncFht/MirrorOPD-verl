# Reuse、状态权重与 optimizer 实验

本包维护训练分支准备、每次真实 optimizer 更新的 heldout 读数、参数消融与曲线分析。科学设置和结论见[逐 inner bank 诊断](../../../docs/experiments/reuse-budget/inner-bank/README.md)。

只服务单篇报告的简单分析和画图脚本就近放在文档目录；本包保留复用统计、模型评分、训练和监控逻辑。文档内脚本可以导入本包公共函数。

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
| 通用资源队列                                   | 仓库同级 `../cluster_tools/gpu_guard/`；直接调用，不设项目适配层 |

`runs/` 中的 `campaign-plan.json` 是当前本机顺序的来源；`weight-sweep-plan.json` 是消融计划，`weight-sweep-status.json` 记录其实际活动 arm。消融巡检使用 `inspect --sweep-only`；只统计显式 `selected_arms`，或 `continue_campaign=false` 时的 `delegation.remaining_arms`，否则使用计划声明的顺序。须同时核对状态时间、进程和指标。计划描述一次执行，不应移进源码后让活进程继续读取旧副本。

`<arm>/metrics.jsonl` 保存逐更新指标；`evaluation-256-64/events/outer-N/` 的 N 是本研究 callback 使用的 optimizer 更新坐标。`checkpoints/global_step_N/` 的 N 则是 trainer outer 计数，实际应用次数读取 `trainer_state.json` 的 `actor_optimizer_step`。两者不要混用。

固定模型和 bootstrap 保持只读；新的运行输出进入单独的 `runs/<任务名>/`。长期代码和交接说明在本包维护，正文和精选证据在 docs，不在运行目录继续添加补丁脚本或另建一套报告。

## 执行与完成契约

### 独立 checkpoint accuracy

独立评测使用 [checkpoint_accuracy.py](../../../launchers/checkpoint_accuracy.py) 与[公共评测包](../../../../../verl/trainer/evaluation/README.md)。每个任务显式声明 `evaluation.json`，批量清单只包含标签、配置路径和 CPU 并行数。主线流水线在已分配设备内轮转 checkpoint，GPU 生成完成后立即补充下一模型，CPU 判分隐藏 CUDA。恢复检查回答 slot、协议、模型／题目身份和分数对应关系；运行时不读取历史 plan，不依赖 study worker。

单个配置通过 `python -m examples.mirroropd.launchers.offline_evaluation --config <配置文件> --phase generate` 生成；`--phase score` 对完整回答判分，`--phase all` 组合两阶段。启动方式与预算在配置中声明，实际生成预算记录于输出目录。巡检独立于调度，完成后的 GPU 回收由外部 reservation 管理。
