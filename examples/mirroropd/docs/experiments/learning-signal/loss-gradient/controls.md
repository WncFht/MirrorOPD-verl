# 干预验证与闭环：从病灶拆解到 `RProx-Bhatt` 实测

[总览](README.md) · [宏观动态](training.md) · [微观构成](token-composition.md) · [平台本质](plateau-essence.md) · [几何与干涉](geometry.md) · [文献综合](token-selection-and-horizons.md) · [学习率与破局](lr-and-solutions.md)

**核心结论**：前五篇实证表明，跨模式 OPD 的平台并非“换个散度名字”或“简单裁短长度”就能破除——四类独立病灶必须对症拆分。我们在 CPU 机制基准和真实 8×H800 `5-outer`（`u80`）6 臂对照上完成了完整闭环：**Bhattacharyya 对称几何 + 滚动近端锚点 + 逐位置平方根稳健外层**组合而成的 `RProx-Bhatt` 与 `Decoupled-RProx-Bhatt`，在固定双库上实现单调、均衡压低双 KL，并把 Best-25% 已对齐轨迹损伤率压至 **`15.6% / 14.1%`**（相比线性 `Prox-Bhatt` 的 `48.4%` 与 `RProx-FKL` 的 `45.3%` 降幅超 3 倍）。`2×2` 真实 GPU 消融首次在全参数 AdamW 训练中把三要素的因果作用完全拆清。

![真实 Qwen LM Head 护栏基准、8×H800 v4 六臂 u80 双 KL Pareto 前沿与 Best-25% 已对齐轨迹损伤 2×2 消融](figures/v2/fig6_intervention_rprox_closure.png)

---

## 1. 病灶—杠杆—证伪矩阵

把前文定位出的四类机制故障逐一映射到独立杠杆与证伪对照，杜绝把多处改动捆绑成不可解释的黑箱：

| 诊断出的具体病灶                                     | 对应设计杠杆                                                                                                                         | 核心对照与证伪标准                                     | 验证状态                                                             |
| :--------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------- | :------------------------------------------------------------------- |
| **1. RKL 低 $p$ 饱和 + FKL 错尾泄漏**                | 内层采用有界对称 Bhattacharyya 散度 $B(p,q)=-4\log\sum_v\sqrt{p_v q_v}$                                                              | `Prox-RKL`、`RProx-FKL`、`Full-TV`、`TOP-D`、`EOPD`    | CPU 960 位置 + 8×H800 `u80` 已验证                                   |
| **2. 少数离群高 KL 位置垄断聚合梯度**                | 逐位置 Charbonnier / Pseudo-Huber 平方根外层 $\sqrt{2h_s+\varepsilon^2}-\varepsilon$（等价行权重 $w_s=1/\sqrt{2h_s+\varepsilon^2}$） | 线性 `Prox-Bhatt`（去掉外层根号）、`per_pos_unit_norm` | CPU Head 护栏 + 8×H800 `u80` 2×2 消融已验证                          |
| **3. `reuse=16` 内层无锚点，修难位置震伤已对齐位置** | 滚动锚点 $B(p_s, a_{m,s})$（`Coupled` 联合入根号 vs `Decoupled` 独立于根号外）                                                       | 无锚点 `Full-RKL / Full-FKL`、`Coupled` vs `Decoupled` | 8×H800 `u80` 6 臂已验证                                              |
| **4. 硬删尾导致跨模式配对 EOS/完成态覆盖缺口**       | 保留完整轨迹（配合平方根外层抑制长尾离群）或随机保留深位置                                                                           | 硬前缀 `R256/R512/R1024`、`Top16`                      | Qwen vs JustRL 24k 触顶率对照已验证；`u80` 5 域长度/准确率评测队列中 |

---

## 2. 无需新增 GPU 训练的 CPU 机制基准

投入集群训练前，先在冻结的真实 Qwen 数据上用两项 CPU 基准排除多条低效路线。

### 2.1 全词表 960 位置局部几何与 16 步 Reuse 基准

在 `initial / rkl-u960 / fkl-u960` 的 960 个完整 151,936 词表位置（CPU FP64，`qwen_variational_loss_bench.py` (`ff7b2ecd0:examples/mirroropd/research/studies/learning_signal/qwen_variational_loss_bench.py`)）上，比较 10 种方法在 16 步冻结锚点 reuse 下的 TV/RKL/FKL 降幅与任意指标恶化率（`any_harm_rate`，阈值 `1e-4`）：

![全词表 960 位置变分/方向基准](figures/rq-mechanisms/variational-loss-bench.png)

| 方法（`rkl-u960` 起点，16 步参考步长）     |   TV 降幅    |   RKL 降幅   | FKL 降幅 | Hard10 RKL 降幅 | 任意指标恶化率 |          单步对齐区 TV 扰动          |
| :----------------------------------------- | :----------: | :----------: | :------: | :-------------: | :------------: | :----------------------------------: |
| **RKL**                                    |   `46.00%`   |   `56.69%`   | `27.73%` |    `57.20%`     |    `1.25%`     |              `+0.00156`              |
| **FKL**                                    |   `43.55%`   |   `51.41%`   | `50.19%` |    `52.83%`     |    `0.73%`     |              `+0.00161`              |
| **TV（BinaryOPD 期望）**                   |   `45.27%`   |   `40.01%`   | `23.55%` |    `37.11%`     |    `1.88%`     |   `+0.00169`（单步 harm `9.69%`）    |
| **SymKL**                                  |   `44.76%`   | **`58.59%`** | `41.33%` |  **`60.52%`**   |  **`0.21%`**   |              `+0.00158`              |
| **TOP-D（$\kappa=1,\eta=0.1$，冻结锚点）** |   `7.30%`    |   `10.57%`   | `14.75%` |    `10.06%`     |  **`0.10%`**   | `+0.00160`（单轮 $\eta=0.1$ 信赖域） |
| **死区平滑符号（$\epsilon=0.3$）**         |   `40.73%`   |   `50.43%`   | `49.60%` |    `52.19%`     |    `1.46%`     |    **`+0.00027`**（扰动降 6 倍）     |
| **SafeMix SymKL（$\alpha=0.2$）**          |   `14.07%`   |   `20.13%`   | `30.30%` |    `19.86%`     |    `0.42%`     |              `+0.00160`              |
| **VarCommonDescent（3×3 变分 QP）**        | **`48.59%`** |   `45.65%`   | `39.33%` |    `40.36%`     |  **`0.00%`**   |              `+0.00162`              |

该基准确立三点边界：纯 `TV (sign)` 因 0 点不连续反而是单步恶化率最高的方案（`9.69%–17.60%`）；死区阈值不可过大（$\epsilon=0.8$ 冻结中等误差区，收紧至 `0.3` 才追回 TV）；冻结算术混合锚点（TOP-D / SafeMix）能将单轮恶化率压到 `0.1%–0.4%`，需靠 outer 刷新持续推进。

### 2.2 真实 Qwen LM Head 护栏与单位方向基准

在 800 位置真实 LM Head 梯度 Gram 矩阵上（顶部 Fig 6 Panel A，`qwen_head_guardrail_bench.py` (`ff7b2ecd0:examples/mirroropd/research/studies/learning_signal/qwen_head_guardrail_bench.py`)），比较标准 `pooled`、仅推难组 `hard_only`、零伤害投影 `guardrail_zero_rest`、3 组变分 QP `group_common_descent`、逐位置单位归一化 `per_pos_unit_norm` 与死区单位归一化 `deadzone_unit_norm`：

| 方法（`rkl-u960` / `public_initial` / RKL，单位 Frobenius 步长） |      Hard 组净降幅      |    Rest 组净降幅     |   整体受损位置占比   |    已对齐组受损占比    |
| :--------------------------------------------------------------- | :---------------------: | :------------------: | :------------------: | :--------------------: |
| **`pooled`（标准平均梯度）**                                     |         `1.123`         |       `0.504`        |       `34.26%`       |        `45.86%`        |
| **`hard_only`（只推高误差 20%）**                                |         `1.399`         | **`−0.091`**（反伤） |       `40.01%`       |        `45.34%`        |
| **`guardrail_zero_rest`（零伤害投影）**                          | **`1.393`**（留 99.6%） |     **`0.000`**      |       `37.76%`       |        `46.37%`        |
| **`group_common_descent`（3 组变分 QP）**                        |         `0.817`         |     **`0.614`**      |       `34.26%`       |        `45.33%`        |
| **`per_pos_unit_norm`（逐位置去幅值留方向）**                    |         `0.441`         |       `0.325`        | **`16.51%`**（腰斩） | **`16.15%`**（降 65%） |
| **`deadzone_unit_norm`（清零对齐区再归一化）**                   |         `0.650`         |       `0.396`        |       `24.76%`       |  **`38.56%`**（反升）  |

两项结果直接定型了 `RProx-Bhatt`：第一，**把逐位置极端幅值压平**在全部 8 组 `u960` 条件上将受损位置占比从 `26%–43%` 腰斩至 `13%–18%`（代价是难组单步推进放缓 2–2.5×）；第二，**切忌直接清零已对齐位置**——`deadzone_unit_norm` 删掉对齐区梯度后，已对齐组受损率反而从 `16.15%` 反弹至 **`38.56%`**，证实保留温和对齐梯度是共享参数的必要恢复力。

---

## 3. 真实 8×H800 训练闭环：Qwen 5-Outer（`u80`）6 臂对照

基于上述机理，我们构造了**鲁棒近端 Bhattacharyya 蒸馏（`RProx-Bhatt`）**（完整数学推导见[理论综述](../../../paper/archive/rprox-20261207/2026-12-07-RProx-Bhatt理论推导与文献脉络综述.md)与[通俗推导手册](../../../paper/archive/rprox-20261207/2026-12-07-给OPD读者的通俗推导手册.md)）：

$$
\mathcal{L}_{\mathrm{RProx\text{-}Bhatt}}(\theta;\theta_m)=\frac{1}{N}\sum_{s=1}^{N}\left(\sqrt{2\bigl(B(p_{\theta,s},q_s)+\lambda B(p_{\theta,s},a_{m,s})\bigr)+\varepsilon^2}-\varepsilon\right),
\qquad B(p,t)=-4\log\sum_{v=1}^{V}\sqrt{p_v t_v}.
$$

同时测试其解耦变体 **`Decoupled-RProx-Bhatt`**（仅对教师散度套根号，锚点项置于根号外：$\sqrt{2B(p_s,q_s)+\varepsilon^2}-\varepsilon + \lambda B(p_s,a_{m,s})$），在 `Qwen3-1.7B ← Qwen3-4B-Instruct-2507`、batch 256、`reuse=16`、5 outer（`u80`）上完成了全部 9 条新训练臂与 2 条历史基线的严格配对实测（顶部 Fig 6 Panel B–C；**完整 11 臂 `u80` 留出双 KL、320 轨迹受损率、SwanLab 链接与 5 域下游准确率均统一维护在唯一事实源[实验总表与消融路线图 §3](../../../paper/archive/rprox-20261207/2026-12-07-实验总表与消融路线图.md#3-第一阶段-8h800-5-outer-全量账本唯一事实源)，本页不重复抄表**）。

这组真实 8×H800 实测直接确立三条因果结论，与 `P3c` 受控共享头结果一致：

1. **三要素 `2×2` 严格缺一不可**：仅换内层 `B` 却去掉外层平方根（`Prox-Bhatt`）或仅保留外层平方根却将内层换回 FKL（`RProx-FKL`），`rkl_t` 均恶化反超未训练 `u0`（`0.4609` / `0.4755` vs `0.4053`），且 Best-25% 已对齐轨迹损伤率达 `42.2%–45.3%`；只有**内层 `B` + 外层平方根 + 滚动锚点**三者同在（`RProx-Bhatt` / `Decoupled-RProx-Bhatt`），才将 Best-25% 损伤压低至 **`12.5%–15.6%`** 并实现双 KL 均衡下降。
2. **与外部基线正面对照**：`Full-TV` 在 `u80` 四项双 KL 与受损率上均弱于 `RProx-Bhatt`；`EOPD` 与 `Prox-EOPD` 因熵门控切回线性 FKL 仍出现 `rkl_t` 反超初始值；`TOP-D`（`mdpo kappa=1, eta=0.5`）是唯一与 `RProx-Bhatt / Decoupled-RProx-Bhatt` 共处安全 Pareto 前沿的外部对手（FKL 略低、RKL 略弱）。
3. **当前验收节点**：全部 9 臂 `u80` 训练已完成并核验 SwanLab 在线上传，5 域下游正确率（`MATH-500 / AMC23 / AIME24 / AIME25 / LCBv5` `Avg@k / Pass@k`）正在集群评测中，实测分数与 `20-outer` 续训人选实时更新于[实验总表 §3–§4](../../../paper/archive/rprox-20261207/2026-12-07-实验总表与消融路线图.md#3-第一阶段-8h800-5-outer-全量账本唯一事实源)。

### 仍需保留的理论与长程边界

1. **短程分布指标不等于最终任务准确率**：`u80` 双 KL 仅反映固定前缀上的条件分布拟合，须以 5 域下游 `Avg@k / Pass@k` 与长度触顶率最终定夺。
2. **长程 20-outer 收敛性**：将从 `global_step_5`（完整 optimizer 状态）恢复第一阶段优胜臂续训至 `20 outer`（`u320`），检验中后期平台是否真正下移。
3. **理论边界提醒**：Bhattacharyya 仅消除 Hellinger 的全局 $C$ 因子，不保证任意极低概率候选零饱和；外层 $\varepsilon=0.1$ 会相对放大小残差梯度，须同步监控裁剪比例与参数位移。

---

## 4. 历史受控负结果备忘

为避免重复踩坑，集中留存三类已验证的无效直觉：

- **仅缩小 FKL 学习率（`1e-6 → 3e-7`）**：仅推迟早期反弹，不消除 FKL 相对 RKL 的平衡点偏移；
- **仅靠前缀截断/软权重（R256/R512/Top16/Soft）**：在 Qwen batch 64 / `u160` 对照中，8 种预算方法在前 100 token 的降幅均停留在 `23%–28%`，且伴随高 AIME24 长度触顶率；
- **直接 FKL 解除饱和而不保护其余位置**：在 Qwen 短前缀对照中，FKL 虽把饱和位置从 `79/16` 压至 `3/1`，却使初始已对齐（$\mathrm{RKL}<0.01$）的 15,279 个位置均值从 `0.00068` 恶化到 `0.0516`（RKL 臂仅 `0.0034`）。

---

## 数据与协议索引

- CPU 变分与 Head 护栏基准：[variational-loss-bench-unit.csv](data/rq-mechanisms/variational-loss-bench-unit.csv) · [variational-loss-bench-reuse16.csv](data/rq-mechanisms/variational-loss-bench-reuse16.csv) · [head-guardrail-bench.csv](data/rq-mechanisms/head-guardrail-bench.csv)
- Qwen 5-outer `v4` 实测与实验总表：[2026-12-07-实验总表与消融路线图.md](../../../paper/archive/rprox-20261207/2026-12-07-实验总表与消融路线图.md) · `runs/rprox-5outer-pilot-20261206-v4/`
- 历史 960u checkpoint 清单与短跑对照：[checkpoint-inventory.json](data/checkpoint-inventory.json) · [weighted-targets.md](../weighted-targets.md)
