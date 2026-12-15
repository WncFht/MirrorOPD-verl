# MirrorOPD 执行与数值实验

本目录放有界的正确性、性能和资源实验。正式训练与通用评测分别从 `examples/mirroropd/launchers/` 和 `verl/` 进入；训练方法的长程科学比较归 `research/`。已有实验、负结果和复算证据从[infra 导航](../docs/infra/performance/prefix-execution.md)进入，运行结果不写回源码目录。

## 按问题选择入口

| 问题                                     | 目录 / 入口                                                                                                                        | 主要输出与边界                                                      |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| GPU 放置、chunk、增量评分与 actor 交接   | [gpu_scheduling](gpu_scheduling/README.md)                                                                                         | 显式 plan、逐 case 产物、GPU/阶段观测；独立实验，不替代正式 trainer |
| Full-vocab 数值、head 性能与 hidden 探针 | [full_vocab](full_vocab/README.md)                                                                                                 | 固定输入的误差、耗时、容量和 token 对齐                             |
| 原生训练 profile、bubble、token budget   | [profile](profile/README.md)                                                                                                       | 完整计时窗口、NVML/Nsight、actor 生命周期与分析                     |
| 双模型生成与原生融合执行                 | [fusion](fusion/README.md)                                                                                                         | 独立拓扑、生命周期、数值与吞吐矩阵                                  |
| 评测进程隔离、传输与恢复                 | [evaluation](evaluation/README.md)                                                                                                 | 评测 infra 验收，正式 suite/评分器仍用公共入口                      |
| Tokenizer、EOS 与输出支持                | [model_compatibility](model_compatibility/README.md)                                                                               | 模型接入条件，不能用 token ID 相同代替语义对齐                      |
| 固定 vLLM 参数扫描                       | [vllm_sweep](vllm_sweep/README.md)                                                                                                 | 指定环境下的扫描与选参，不能覆盖其他负载                            |
| 历史单副本 rollout 测量                  | 根目录 `benchmark_decode.py`、`benchmark_saturated_rollout.py`、`benchmark_validation_concurrency.py`、`probe_rollout_capacity.py` | 保留既有调用路径和历史报告链接；新实现归所属专题                    |
| 多实验共用的构造、采样与证据工具         | [common](common/README.md)                                                                                                         | 被入口调用，不反向依赖某个 CLI 或启动 GPU 作业                      |

## 代码依赖与扩展

```mermaid
flowchart TD
    CLI["专题 CLI / 显式 plan"] --> CASE["实验 case 与有界生命周期"]
    CASE --> SUPPORT["common：worker 构造、NVML、JSON、源码快照"]
    CASE --> CORE["verl 公共数值与训练接口"]
    CASE --> ADAPTER["专题 decoder / scorer adapter"]
    READ["分析与绘图"] --> DATA["已保存产物与配置"]
```

**读图说明。** CLI 负责参数、环境和进程边界，case 负责一次实验，adapter 持有模型或 session。共享工具不能导入实验 CLI；正式 `verl/` 不依赖本目录。报告从保存产物读取，不通过构造模型补缺失结果。小型专用 probe 可以保留一个文件，不为目录整齐增加 registry、基类或转发模块。

新增消融首先扩展现有 plan 与 case；只有资源生命周期或输入合同不同，才新增 probe。可复用能力经独立验收后进入已有主线 owner，不将整套 benchmark runtime 搬入生产。当前在线停止的接入范围见[代码地图](../docs/archive/engineering/architecture-snapshots/prefix-execution.md)。

## 执行、产物与检查

GPU 入口按自身资源约束、显式计划和现有 guardian 运行；`--help` 与 CPU 测试不申请 GPU。不要通过导入模块启动任务、绑定设备或修改作业队列。设备绑定属于 worker 进程入口，在 CUDA 初始化前执行。

生成、评分、更新和 GPU 回收分别验收。保留 token、生成 token、scorer forward token 分开计数；NVML、allocator、CUDA elapsed 和 kernel interval union 使用各自口径。LR0 测生命周期，非零 LR 冻结批测局部学习，完整多 outer 才包含真实同步与策略更新。

`gpu_scheduling.run` 复用研究运行时的 source freezer，冻结完整 `verl/` 和显式项目依赖。子进程从冻结包以 canonical 模块入口执行，PYTHONPATH 不混入 checkout；不提供 flat worker/actor 别名。模型、数据和 Python 环境仍需独立记录，源码快照不等于完整环境冻结。

修改 Python 后按仓库要求依次运行 Ruff 与 Ruff-format；运行对应 CPU 合同测试。真实模型/性能验收单独记录硬件、源码、输入、数值容差与成本范围，不以重构后的 CPU 回归代替 GPU 性能结论。
