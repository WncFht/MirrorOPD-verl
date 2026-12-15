# 模型兼容、动作空间与接入验收

本目录维护模型输入模板、token-ID、输出支持、EOS 动作空间与特殊模型适配边界。科学配对与迁移结果见[教师吸收研究](../../experiments/teacher-transfer/README.md)，模型背景见[模型参考](../../settings/模型与师生配对.md)。

| 主题                                                            | 正文                                                                                       |
| :-------------------------------------------------------------- | :----------------------------------------------------------------------------------------- |
| **原生/共同支持、排除质量与 ID 映射**                           | [动作空间与配对合同](action-space.md)                                                      |
| **Polaris 不同 head 宽度与共享输入**                            | [Polaris 接入](polaris.md)                                                                 |
| **工程历史归档（MiMo / Olmo3 / LightR1 / E54 / 终止动作诊断）** | [archive/engineering/model-compatibility/](../../archive/engineering/model-compatibility/) |

[Qwen3 CPU 探针的 RoPE 复核](2026-12-14-Qwen3探针的旋转位置编码复核.md)更正跨 Transformers 版本加载检查点后的线性化、读出交换和相干度结果。
