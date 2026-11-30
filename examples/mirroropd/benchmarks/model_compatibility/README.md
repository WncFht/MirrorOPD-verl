# 模型输入与输出兼容性探针

本目录核验模型在实际 tokenizer、模板、EOS 和输出支持条件下能否进入公共训练链。能力与结果归[动作空间](../../docs/infra/model-compatibility/action-space.md)维护。

- `prepare_student_protocol.py`：准备显式 student 输入协议。
- `probe_teacher_tokenizer.py`：师生 tokenizer 与 token 坐标对应关系。
- `probe_output_support.py`：实际输出支持与非法 token 条件。
- `probe_hf_eos.py` / `probe_eos_vllm.py`：分别核对 HF 与 vLLM 的终止行为。

GPU 与纯数据检查按各 CLI 执行。不能仅凭 head 大小、相同 token ID 或 action logprob 接近，就宣称两个模型具有相同采样分布。
