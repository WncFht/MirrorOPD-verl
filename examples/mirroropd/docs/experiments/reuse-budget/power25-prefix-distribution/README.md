# Power25 的真实 prefix 权重分布

## 实际设置

Qwen3-1.7B 学生、Qwen3-4B-Instruct-2507 教师，full-vocab reverse KL。分别从初始模型与公共 checkpoint160 开始；160 分支恢复原生 optimizer。各新生成 64 条响应，固定这批 rollout 复用 32 次。Power alpha=0.25，不做 batch normalization 或 clipping。每次更新核验 initial256+teacher64；每分支实际应用 32 次更新、读出 33 个状态。此次是新采样诊断，不是历史 rollout 重现。

prefix 排除当前 token，深度 0 为空前缀。原始比值 omega=exp(sum(log current−log behavior))，实际权重=omega^0.25。每分支 2048 个逐响应文件，记录原始 log 比值和实际 FP32 权重。

## 分布、质量与深度

![权重随 inner 变化](figures/weight-evolution.png)

阴影为全部实际 token-prefix 的 P10–P90，曲线为中位数；长回答贡献更多 prefix，邻接 prefix 相关。同评分器比值由实际 log omega 减去该响应 inner0 的 log omega 得到，隔离后续参数更新的漂移；它不能替换训练实际使用的 current/behavior 权重。

本次采用修复后的 GPU RoPE 重建路径；两个起点的 inner0 逐 prefix log omega 均为 0、实际权重全为 1。因此实际比值与同评分器比值重合，后续变化不混入旧 CPU-cache 的初始评分失配。本页已替换为此次新采样结果，旧采集的原始证据仍保留；两次采样不同，不是训练效果的配对消融。

| 起点 | Inner | 原始 log10 比值 P10/中位/P90 | 实际权重均值 | 二阶矩 | Raw ESS/N | Applied ESS/N | 未加权/加权平均 prefix 深度 |
| ---- | ----: | ---------------------------- | -----------: | -----: | --------: | ------------: | --------------------------- |
| 0    |     0 | 0.00/0.00/0.00               |       1.0000 | 1.0000 |    1.0000 |        1.0000 | 1163/1163                   |
| 0    |     7 | -1.14/-0.20/0.40             |       0.9288 | 1.0371 |    0.0327 |        0.8317 | 1163/1198                   |
| 0    |    15 | -13.13/-4.69/-0.32           |       0.2524 | 0.2129 |    0.0013 |        0.2993 | 1163/465                    |
| 0    |    31 | -73.51/-26.19/-4.41          |       0.0518 | 0.0416 |    0.0104 |        0.0647 | 1163/104                    |
| 160  |     0 | 0.00/0.00/0.00               |       1.0000 | 1.0000 |    1.0000 |        1.0000 | 3176/3176                   |
| 160  |     7 | -4.84/-1.89/0.02             |       0.4561 | 0.3471 |    0.1428 |        0.5992 | 3176/2021                   |
| 160  |    15 | -18.43/-8.56/-1.14           |       0.1301 | 0.0875 |    0.0388 |        0.1933 | 3176/734                    |
| 160  |    31 | -38.45/-20.09/-4.76          |       0.0442 | 0.0297 |    0.0095 |        0.0658 | 3176/278                    |

ESS=(sum w)^2/sum(w^2)，raw 使用 log 域稳定计算的 exp(log omega)，applied 使用实际记录的 FP32 权重。表中是所有已观察 token-prefix 混合的描述性 ESS/N，**不是固定时域 ESS**，也不是独立轨迹数；固定时域 ESS 未在本报告构造。另存 depth512 的存活子集 ESS/N 与样本数，不能冒充完整固定时域分布。

加权平均 prefix 深度=sum(depth×实际权重)/sum(实际权重)，未加权取相同有效 token 集合。它描述训练质量分配的位置，不是真实截断长度，也不等于有效梯度长度。均值下降表示公共质量因子下降，不保证 AdamW 参数更新按相同比例缩小。64 条轨迹可能漏掉稀有尾部，不能用经验 ESS 证明估计可靠。

## 散点与尾部

![原始比值 ECDF](figures/raw-omega-ecdf.png)

![初始模型散点](figures/prefix-scatter-origin0.png)

![checkpoint160 散点](figures/prefix-scatter-origin160.png)

起点 0：inner31 原始 omega<0.01 的 prefix 占 94.7%，omega>1 占 1.5%；FP32 实际权重为 0 的比例为 0.206%。平均实际权重 1.000→0.052，平均深度 1163→104。

起点 160：inner31 原始 omega<0.01 的 prefix 占 95.5%，omega>1 占 1.0%；FP32 实际权重为 0 的比例为 0.000%。平均实际权重 1.000→0.044，平均深度 3176→278。

## 训练信号与共同银行

| 起点 | Initial-bank RKL 初→末 | Teacher-bank RKL 初→末 | 未加权训练 RKL 初→末 | 梯度 preclip 范数初→末 |
| ---- | ---------------------- | ---------------------- | -------------------- | ---------------------- |
| 0    | 0.38801→0.32378        | 0.40532→0.34294        | 0.38958→0.27370      | 5.78332→0.13785        |
| 160  | 0.27284→0.26869        | 0.31682→0.30128        | 0.25169→0.21351      | 1.09993→0.06499        |

起点 0 的 initial-bank 最低 RKL 为 0.32378（update32），终点 32 为 0.32378，较最低点回升 0.00%。

起点 160 的 initial-bank 最低 RKL 为 0.26841（update184），终点 192 为 0.26869，较最低点回升 0.10%。

两分支均完成 32 次应用更新，无跳步，捕获的 log 比值与实际权重均有限。这批诊断不能用权重退化直接推导评估失败。Power25 的衰减同时涉及质量和深度重新分配，即使全 batch 归一化去掉公共质量因子，加权平均深度和 ESS 仍保持不变。逐 prefix 证据与每分支 33 状态银行读出保存在原始运行目录。

两个起点的新 rollout 长度与题目/轨迹不同，不能把起点间差值全部归因于训练阶段。prefix 权重描述 current/behavior 漂移，与 teacher/current 的停止信号是不同对象。

## 复算

原始证据：仓库根目录 `runs/power25-prefix-distribution-rope-fixed-20261128-bsud-quicksilver-glrm-7`；本页 `summary.json` 为全部 64 个采集状态的派生统计。

```bash
.venv-tim/bin/python -m examples.mirroropd.research.studies.rkl_optimizers.analyze_prefix_capture \
  --root runs/power25-prefix-distribution-rope-fixed-20261128-bsud-quicksilver-glrm-7
```
