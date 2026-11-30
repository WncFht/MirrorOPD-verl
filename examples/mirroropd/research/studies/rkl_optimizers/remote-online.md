# 第二台机器运行 online480→640

本页可直接交给另一台共享磁盘机器上的模型。任务是从公共 checkpoint480 保留原生 model、AdamW／scheduler、RNG 和 dataloader，继续 **160 次有效更新到 640**。每次由 current learner 新生成 64 条 response，reuse1，无 IS、无 batch 权重归一化；每次更新核验固定 initial256+teacher64。不是从零训练 640 次，也不是 teacher→current 分支的继续训练。

## 共享上下文

仓库绝对路径：`/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/MirrorOPD-verl`。公共资产根为 `runs/reuse-compare-20261124/`，公共初态是 `reuse8/checkpoints/global_step_60/`，其 `actor_optimizer_step=480`；model／optim／extra_state 各 8 个分片。学生 Qwen3-1.7B，教师 Qwen3-4B-Instruct-2507，full-vocab reverse KL，vLLM0.28、原生 optimizer 续训。

主工作区含未提交和未跟踪研究文件，只有 Git HEAD 不能复原当前代码。读取共享工作区；不要在另一台机器上重写共享源码、公共配置或 checkpoint。若要隔离源码，按根规则在 `.worktrees/` 冻结完整工作树状态，保留共享资产的绝对路径。

**主机分工：**2026-11-26 已从本机 `campaign-plan.json` 的 `arms` 移除 online，并在 `delegated_arms.online` 登记；本机保持 sweep→reuse16。online 只有配置模板，未写完成标记、未启动 trainer。第二台机器只提交 online；不要顺手提交整个 campaign 或 reuse16。

## 先核对目标机器

在目标机器执行 GPU 与进程检查，确认八卡属于自己、可用，核对 `.venv-vllm028/bin/python`、vLLM0.28、CUDA forward-compat 路径。环境安装见[部署说明](../../../../../meituan/README.md#python-与-vllm-028-环境)。资源工具说明在仓库同级 `../cluster_tools/gpu_guard/README.md`。

```bash
cd /mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/MirrorOPD-verl
nvidia-smi
uv pip install --python .venv-vllm028/bin/python --no-deps --no-build-isolation -e ../cluster_tools
.venv-vllm028/bin/python -m gpu_guard --help
```

使用目标主机自己的 `GPU_GUARD_STATE` 和 `HQ_SERVER_DIR`。状态按 hostname／boot／PID namespace／UID 校验，不复制其他机器的 journal 或执行收据。通过独立工具的 `gpu_guard.deploy` 生成 Supervisor 配置并部署，先确认八卡分配归属；若有外部任务，保持原样。已有服务只查询，不启动第二套资源管理器。

```bash
export LD_LIBRARY_PATH="$PWD/.venv-vllm028/cuda-compat/usr/local/cuda-13.0/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1
.venv-vllm028/bin/python -m gpu_guard status
hq --server-dir "$HQ_SERVER_DIR" job list
```

## 准备独立输出并提交

以下命令在目标机器执行；当前机器没有代为启动。使用目标 hostname 生成独立输出根与 SwanLab 实验名。`prepare` 拒绝覆盖既有目录；重复操作先检查已有配置和 job receipt，不要生成第二份重复任务。

```bash
ONLINE_LABEL="$(hostname -s)-online480"
ONLINE_OUTPUT="$PWD/runs/online480-${ONLINE_LABEL}"
.venv-vllm028/bin/python -m examples.mirroropd.research.studies.rkl_optimizers.remote_online \
  prepare --output "$ONLINE_OUTPUT" --label "$ONLINE_LABEL"

hq --server-dir "$HQ_SERVER_DIR" submit --resource 'gpus/nvidia=8' \
  --cpus 120 --pin taskset --resource 'mem=1048576' --crash-limit never-restart \
  .venv-vllm028/bin/python -m gpu_guard run --log "$ONLINE_OUTPUT/online/worker.log" -- \
  .venv-vllm028/bin/python -m examples.mirroropd.research.studies.rkl_optimizers.remote_online \
  run --output "$ONLINE_OUTPUT"
```

`prepare` 从主 campaign 的 online 模板克隆实际设置，隔离 checkpoint、metrics、evaluation、tracking、cache 和 Ray `/tmp`；原公共 heldout/bootstrap、训练数据及模型路径保持只读引用。它用 hardlink 创建独立 checkpoint view，并替换控制元数据的 inode，不改公共 480。保留 `load_contents=[model,optimizer,extra]`、reuse1、目标 640；不要调用 `reuse_forks.prepare` 或 campaign prepare 重建主队列。

`run` 必须由队列启动。训练成功后核对实际 optimizer640、model／optim／extra 各 8 个分片，以及 480…640 共 161 个完整 heldout 事件，才写真实 `training-completed.json`。保留 HQ job ID，取消使用 `hq job cancel JOB_ID`；通过 `gpu_guard.scheduler.wait_job` 核验真实任务退出和占卡回收。杀等待客户端不会取消任务。

## 观察与验收

启动后先盯实际 optimizer 更新开始后的 30 分钟，启动与等待不算。确认生成来源是 current student、新增 64／reuse1、无 IS 或归一化；检查 applied／skipped、loss／梯度有限性、每次 initial256+teacher64 有效行、SwanLab URL、checkpoint 和进度。对该无权 arm，ESS 未记录，不用 coverage 或均匀权重代替。

SwanLab 项目沿用 `MirrorOPD-reuse-compare-20261124`，运行名带目标主机 label。训练坐标保持绝对更新 480→640，允许和公共主干曲线对齐。固定教师 bank 的 RKL 不是当前学生重新生成的 benchmark accuracy；两者分开报告。

160 次续训按既有 current-policy 分支粗估约 5 小时，另加启动／保存开销，随目标机器和回答长度变化。不要套用从零 online640 次的 19 小时估计。失败先诊断自有任务，核验旧占用回收八卡并记录延迟，不停止外部任务。

回报目标输出根、执行主机、job ID、SwanLab 链接、原生最终 checkpoint、有效／跳过更新和双 bank 变化。主 campaign 的 online 已委派，不创建假完成文件，也不把远端结果覆盖到主机 online 模板目录；跨机结果合并另作有来源的登记。
