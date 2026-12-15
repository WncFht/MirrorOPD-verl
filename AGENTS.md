# MirrorOPD-verl

- 原始实验日志在仓库同级的 `wandb-logs/`，分析优先读取本地日志。
- 项目说明见 [examples/mirroropd](examples/mirroropd/README.md)，部署与传输见 [meituan](meituan/README.md)。
- Python 修改后，对本次修改的文件依次执行 `pre-commit run ruff --files <files>`、`pre-commit run ruff-format --files <files>`，直到通过。
- 仅正式科研训练与消融实验统一使用 SwanLab online（禁止启动 offline/local/disabled 或云端失败后静默离线回退，并核验上传与在线链接）；smoke test、微基准、单点静态读数与 Infra 性能基准一律仅使用 `console` / 本地 JSON，**禁止上传 SwanLab**。历史离线日志保留并可补传，不为切换 tracking 重启健康训练或修改活动冻结源码。
- 后续实验的 heldout KL 默认在初始状态和每个 outer 完成后读取一次，同时记录 RKL/FKL；默认不在 inner update 读取。历史运行与冻结源码保持原设置，只有用户明确要求 inner 诊断时才启用。
- 后续训练默认保存实际 rollout 的无 padding prompt/response token IDs、mask、可用的 behavior log-prob 和生成权重版本；保留过滤前回答，不能仅保存解码文本。历史冻结运行不回写配置。
- 本地多卡 HyperQueue 提交、续跑与状态查询统一使用 `python3 -m examples.mirroropd.launchers.hq {submit,resume,status}`，严禁再新建一次性 `submit_*.py` 脚本；操作规范见 [HQ 队列编排与防 Slop 规范](examples/mirroropd/docs/infra/hq-workflow-and-conventions.md)。
