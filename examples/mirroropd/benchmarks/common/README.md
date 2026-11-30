# Benchmark 共享支持

本包只承接有实际跨实验消费者的支持代码，不拥有实验计划、模型 session、作业队列或训练算法。

| 模块           | 消费者与合同                                                                                                                              |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `training.py`  | `profile` 与 `gpu_scheduling` 共用直接 TrainingWorker 构造和 token-mean distillation loss；保留显式 benchmark 默认值，不替代正式 launcher |
| `telemetry.py` | 八张物理卡的设备级 NVML 采样，owner 提供 stop event 并等待线程退出；不是逐进程 allocator 或 kernel bubble                                 |
| `artifacts.py` | 拒绝 NaN 的 JSON 写入；不可变科学产物仍使用已有 ArtifactStore                                                                             |
| `snapshot.py`  | 生成冻结源码树的相对路径内容哈希；复制与运行环境由已有 research/runtime/source.py 负责                                                    |

依赖方向为专题实验 → common → 公共库；common 不导入某个实验 driver。导入包不会创建模型、启动线程或改变设备可见性；构造器和 sampler 只有显式调用才执行对应工作。专题独有的 broker、KV 或图表逻辑继续留在专题目录。

源码冻结复用 `research/runtime/source.py`；`snapshot.py` 仅生成冻结树的内容哈希。`transport.py` 维护本地进程认证，`publication.py` 提供报告块格式化，不加载模型或提交任务。
