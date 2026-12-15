# 学习率动力学、OPD 文献谱系与破局路线

[总览](README.md) · [宏观动态](training.md) · [微观构成](token-composition.md) · [平台本质](plateau-essence.md) · [几何与干涉](geometry.md) · [文献综合](token-selection-and-horizons.md) · [干预验证](controls.md)

**核心结论**：OPD 文献中从 `1e-6` 到 `5e-5`（LoRA 到 `1e-4`）看似冲突的学习率设定，受四个隐藏变量共同支配：**单轮有效步幅 $\eta \times \text{reuse}$、全参数微调 vs LoRA、同源/Base 起点 vs 异源 Instruct 起点，以及 FKL 与 RKL 的非对称敏感度**。聚焦异源教师，本仓五组历史学习率实验给出了高度一致的规律：缩小 LR（`FKL 1e-6 → 3e-7`）仅拉伸时间轴、不消除过冲；冷启动适度提高 LR（`Polaris 1e-6 → 3e-6`）可突破 BF16 舍入阈值使留出降幅翻倍，但在暖权重（`u64`）或长程矩阵（`Qwen Muon 3e-6 / 1e-5`）上，单纯抬高全局 LR 只加速当前批与 `initial-bank` 拟合，同时把 `teacher-bank` 推向单调恶化甚至反超初始值。82 臂可实现受控基准进一步表明，真正压低异源平台的首要杠杆是**带预热的解耦特征解锁（使残差腰斩 `0.208 → 0.099`）**，而在真实异源 LLM 的原始 `batch=256, reuse=16` 设置下直接抬高纯 RKL / 纯 FKL 学习率的 4 臂受控探针（`HQ Job 187`）已完成：同更新数下 RKL 提速，但等 LR-时间下均未超越基线，FKL `3e-6` 还出现严重过冲（见 §3）。

---

## 1. OPD 学习率文献谱系：精确到师生对、训练方式与核心结论

核对本地原始论文 LaTeX 源码与技术报告，整理 14 篇 OPD 核心工作与学习率专项消融，按“是否有显式 LR 消融”与“常用配方区间”分组，明确标注每篇工作的**具体师生配对**（避免把同源 RL 或 LoRA 结论误套到异源全参数蒸馏）：

### 1.1 带有显式学习率消融的七篇核心论文

| 论文与编号                                           | 精确师生配对（标注异源/同源）                                                                                                           | 参数与目标设置                                                                                                                     | 实测 LR 网格与调度                                                                  | 关于提高/降低 LR 的核实结论                                                                                                                                                                                                                                               |
| :--------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Distillation Dynamics**[^dynamics]（`2609.35259`） | **异源跨尺寸**：`Llama-3.1-8B → Llama-3.2-1B-Instruct`（主）；`Qwen2.5-7B → Qwen2.5-1.5B`（附）                                         | FullFT AdamW（`wd=0`，10 步 warmup，clip `1.0`）；full-vocab FKL & RKL；短回答 `94–135` tok（Numina `622` tok），batch `32`×150 步 | **`1e-5` vs `5e-5`**，与 `{OnPD, OffPD} × {FKL, RKL}` 全因子交叉（3 种子）          | **LR（而非 rollout policy）主导灾难性遗忘与更新稀疏度**：OOD 掉点在 `1e-5` 下 $\le 1.3\text{pp}$，升至 `5e-5` 暴跌 `11.2–14.0pp`，参数更新稀疏度从 `85–90%` 塌至 `52–60%`。**FKL 对 LR 与 rollout 均极稳健（`71–73%`），RKL 对 LR 高度敏感（`35%–72%`，坏组合会崩塌）**。 |
| **ResOPD**[^resopd]（`2610.04882`）                  | **异源跨尺寸 Thinking**：`Qwen3.5-27B → Qwen3.5-4B`（主）；`Qwen3-30B-A3B-Instruct → Qwen3-4B`                                          | FullFT，DeepMath-103K，cap `8192`，batch `288`，10 步 warmup + cosine 到 `0.1×`；稀疏 top-k RKL（HETS vs 尾残差 ResOPD）           | **`1e-6, 2e-6, 5e-6, 1e-5`**（表 `tab:lr-sensitivity`，64 步）                      | 常规 top-k RKL（HETS）在 `1e-6 / 2e-6` 维持 `45.94%`，**升至 `5e-6` 显著退化至 `42.54%`（`−3.40pp`）**；ResOPD 稳住 `46.35%`（`+3.81pp`）。**升至 `1e-5` 时两者均在前 6 步触发重度裁剪（`4/6` 与 `5/6` 步）并迅速发散**。                                                 |
| **Off-Policy Teacher**[^offteacher]（`2609.38360`）  | **异源跨尺寸（含本仓同款对）**：`Qwen3-4B-Instruct → Qwen3-1.7B`（Math/Code）；`Qwen3-8B-DAPO → Qwen3-1.7B`；`Skywork-OR1-7B → R1-1.5B` | FullFT，constant LR，batch `128`，**`PPO epochs=1`（无 reuse=16）**，cap `16384`，sampled K1 RKL                                   | 学生网格 **`{1, 3, 5, 7}×1e-6`**；教师网格 `{1..5}×1e-6`（表 `tab:learning_rates`） | 在 `reuse=1` 条件下，异源配对的最优学生 LR 为 **`3e-6` 至 `5e-6`**（`Qwen3-1.7B ← 4B-Instruct` 选 `5e-6`；`Qwen3-1.7B ← 8B-DAPO` 与 `R1-1.5B ← Skywork-7B` 选 `3e-6`），明显高于 `1e-6`。                                                                                 |
| **Prefix OPD**[^prefixopd]（`2602.15260`）           | **同族 Base ← Post-trained**：`Qwen3-8B → Qwen3-8B-Base`（LR 消融主对）及 `Qwen3-8B → Qwen3-1.7B-Base`                                  | FullFT AdamW（verl），OpenThoughts3，**超大 batch `512×4=2048` rollouts/步**，60 步，sampled RKL                                   | **`5e-6, 2e-5, 5e-5, 2e-4`**（附录 `Effect of Learning Rate`）                      | 超大 batch + Base 起点下 **`5e-5` 最优**，`2e-4` 严重崩塌。降至 `5e-6` 仅大幅拖慢速度（达到同等 AIME24 精度需 `50` 步 vs `5e-5` 的 `10` 步），**在对齐 ID 精度后降低 LR 并未改善 GPQA / MMLU-Pro OOD 泛化**。                                                             |
| **ErrOPD**[^erropd]（`2605.08737`）                  | **跨尺寸/同族注入错误**：`Qwen3-1.7B`（及 Qwen3 / Llama / Olmo3 系列）                                                                  | FullFT，42 步 × 128 题，full-vocab FKL vs RKL，constant LR                                                                         | **`1e-6, 3e-6, 1e-5`**（表 `tab:stepsize`）                                         | `1e-6` 与 `3e-6` 下 **FKL 立即全种子复制教师错误（`3e-6` 时 `+18.6pp`, `5/5`）**，RKL 几乎零传播（`0pp`, `0/5`）。升至 **`1e-5`** 时 RKL 参数步幅已大于 FKL（`0.106` vs `0.097`），错误传播仍极低（`0.1–0.9pp` vs `22.9pp`），但**开始出现梯度范数尖峰与瞬态不稳定**。    |
| **Rethinking OPD II**[^rethink2]（`2609.04172`）     | **同源 RL / 同尺寸**：`R1-Distill-1.5B ← JustRL-1.5B`、`Qwen-Coder-1.5B ← Hammer-1.5B`                                                  | FullFT AdamW（`wd=0.01`, clip `1.0`），batch `64`，300 步，sampled RKL（单样本 one-shot）                                          | **`5e-7, 1e-6, 2e-6`**（`0.5×, 1×, 2×`；附录 `app:lr-sensitivity`）                 | 在**同源 RL 配对**上，LR 缩放 `0.5×–2×` **仅线性缩放步数轴** $u = (\eta / 10^{-6})\,t$（三条曲线按 $u$ 重排后离散度从 `2.2×` 塌缩至 `1.1×`），完全不改变后段放缓曲线形状。                                                                                                |
| **Agentic Overshoot (SPOD)**[^spod]（`2610.25034`）  | **异源跨尺寸多轮 Agent**：`Qwen` 与 `Gemma-E4B`（ALFWorld / WebShop / ScienceWorld）                                                    | FullFT，3 步 warmup + cosine 到 `0.1×`，clip `1.0`                                                                                 | **`{1e-6, 2e-6, 1e-5}`** + 降 LR（`×0.3`）消融（表 `tab:alternatives`）             | 普通 OPD 在部分任务 `1e-5` 会发散，被迫降至 `2e-6` 或 `1e-6`。降 LR（`×0.3`）对 FKL 略缓和超调回落（`80.7% → 82.8%`），但对 **RKL 反而显著有害（`82.5% → 77.0%`）**。                                                                                                     |

### 1.2 其余主流 OPD 论文的默认 LR 区间与隐藏变量综合

把上述消融与其余主流 OPD 论文（`Rethinking OPD`[^rethink1] `1e-6`、`Semi-OPD`[^semi] `1e-6`、`TOP-D`[^topd] `1e-6`、`Geometry of OPD`[^geom] `1e-6`、`Open-MOPD`[^openmopd] `1.5e-6`、`EOPD`[^eopd] `3e-6` cosine、`Proposing Better Rollouts`[^propose] `3e-6` 在 `Qwen3-1.7B/4B-Base ← 4B-Instruct-2507`、`Every Coin`[^coin] `1e-5` batch `512`、`G-OPD`[^gopd] `1e-5` batch `1024`、`MiniLLM`[^minillm] `5e-6`、以及 Thinking Machines Lab _On-Policy Distillation_ / _LoRA Without Regret_[^tml] 中 LoRA 约 `1e-4`、约为 FullFT `1e-5` 的 `10×`）放在同一张坐标系里，表面冲突完全消失，浮现出四条清晰规律：

1. **有效单轮步幅由 $\eta \times \text{reuse}$ 决定**：文献里能在 `Qwen3-1.7B ← Qwen3-4B-Instruct` 上使用 `3e-6–5e-6` 的工作（`2609.38360`、`2610.36477`）均采用 **`reuse=1`（单轮更新）** 或大 batch；在我们的 `reuse=16` 设置下，每个 outer 对同一冻结批连续执行 16 步更新，单 outer 有效步幅本身已接近 `reuse=1` 下的 `1e-5`。
2. **安全上限存在硬悬崖**：对长 CoT 全参数异源模型（batch `64–288`），`1e-6–3e-6` 处于稳定区，`5e-6` 开始对常规 RKL 造成性能折损（`ResOPD` `−3.40pp`），**`1e-5` 在无保护机制下反复触发梯度裁剪尖峰、遗忘悬崖或直接发散**（`ResOPD`、`ErrOPD`、`SPOD`、`Distillation Dynamics`）。只有大 batch（`512–2048`）+ Base 起点、极短响应或 LoRA（带 $\alpha/r$ 缩放）才能稳定承受 `1e-5–1e-4`。
3. **RKL 与 FKL 对提高 LR 的反应不对称**：RKL 因漏模零梯度在低 LR 下推进偏慢，但一旦 LR 过高就易被少数离群高 KL 位置或错尾尖峰带偏而剧烈震荡；FKL 在所有位置均有非零密度梯度，对学习率本身的稳定性常高于 RKL（`Distillation Dynamics`），但在异源模式下会更快放大错尾泄漏与教师错误传播（`ErrOPD`）。
4. **同源与异源不可混为一谈**：同源 RL（`2609.04172`）中 LR 几乎只是时间轴缩放因子；异源配对下 LR 同时改变 BF16 可见参数比例、骨干旋转深度以及两套状态分布（`initial` vs `teacher`）之间的取舍。

---

## 2. 本仓历史异源教师学习率实验系统复盘（聚焦异源）

排除同源 RL 对照，整理本仓已完成的所有五组**异源教师**学习率对照实验，按“降 LR → 中等提 LR（冷/暖启动）→ 高 LR 扫频与定点拟合”排列：

| 实验编号与路径                                                                                                                             | 异源师生对与设置                                                                                | LR 对照                                                 | 核心定量结果                                                                                                                                                                                                                                                                                                                         | 直接机制结论                                                                                                               |
| :----------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------- | :------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------- |
| **1. Qwen FKL 降 LR**（`runs/qwen-kl-outer-heldout-20261204/`）                                                                            | `Qwen3-1.7B ← Qwen3-4B-Instruct-2507`；Full FKL，batch `64`，`reuse=16`，`160u`                 | **`3e-7` vs `1e-6`**（`0.3×`）                          | `lr=1e-6` 在 `u16` 处 `rkl_i/rkl_t = 0.4177 / 0.5108`、`fkl_i/fkl_t = 0.2460 / 0.2184`；**`lr=3e-7` 在 `u64`（$\approx 3.3\times$ 步数）精准复现 `0.4170 / 0.5139` 与 `0.2422 / 0.2169`**，到 `u160` 仍爬升至 `rkl_t = 0.6023`（初值 `0.4053`）。                                                                                    | **降低 FKL 学习率仅按比例拉伸时间轴，完全不能消除 FKL 的 RKL 过冲与平衡点偏移。**                                          |
| **2. Qwen Muon / SGD 扫 LR**（[E124–E129](../../teacher-transfer/checkpoint-dynamics/optimizer-comparison/README.md)）                     | `Qwen3-1.7B ← Qwen3-4B-Instruct-2507`；Full RKL，`40 outer × reuse16 = 640u`                    | **Muon `3e-7 → 1e-6 → 3e-6 → 1e-5`**；SGD `0.01 → 0.03` | Muon `initial-bank` 三域均值：`0.8858 → 0.8536 → 0.8346`，到 **`1e-5` 反弹至 `0.8568`**；**`teacher-bank` 单调恶化：`0.9017 → 0.9176 → 0.9448 → 1.0205`（超过初始值！）**，同时 $\Vert \Delta W \Vert / \Vert W_0 \Vert$ 放大 `24.92×`（`0.00034 → 0.00848`）。SGD `0.01 → 0.03` 同样将 `teacher-bank` 从 `0.9683` 恶化至 `1.0256`。 | **大 LR 虽释放了权重位移与 `initial-bank` 拟合，但加剧了双库取舍，把未直接采样的 `teacher-bank` 推向单调恶化。**           |
| **3. Polaris 冷启动 vs 暖启动提 LR**（[polaris.md](../../../archive/engineering/numerics-optimization/polaris.md)）                        | `R1-1.5B ← Polaris-7B`；Full RKL，BF16 AdamW（`wd=0`），冷启动 `32u` & 暖启动 `u64+16u`         | **`1e-6` vs `3e-6`**（另对照 FP32 `1e-6`）              | **冷启动（BF16 读出）**：`3e-6` 把固定留出数学 KL 降幅从 `7.45%` 翻倍至 **`16.93%`**（突破 BF16 权重舍入阈值；FP32 读出下 `12.83% → 15.70%`）。**对齐起点的暖启动（`u64`）**：`3e-6` 把当前批降幅从 `44.99%` 提至 `73.88%`，但**留出数学 KL 仅从 `0.11%` 增至 `0.31%`**（FP32 也仅 `0.75%`）。                                       | **提 LR 能在冷启动迅速跨过 BF16 sub-ULP 舍入墙，但进入平台期后，单纯加大步幅只增强当前批局部拟合，几乎不改善跨状态泛化。** |
| **4. Polaris B2 覆盖 × LR**（[cross-batch-transfer.md](../../teacher-transfer/cross-batch-transfer.md#71-已运行但不作为主修复的目标干预)） | `R1-1.5B ← Polaris-7B`；Full RKL，冻结 S0 池（64 题 / 512 题），batch `16`，`128u`              | **`1e-6` vs `3e-6`**                                    | 64 题池最终留出 KL：`0.18551` vs `0.18539`（无实质变化）；512 题池：`0.18191` vs `0.17665`（微降 `2.9%`），但自由生成序列风险 `fresh J` 反而从 `190.79` 升至 `192.02`（95% 区间含零）。                                                                                                                                              | 扩大覆盖配合 `3e-6` 仅对固定 S0 前缀带来微弱增益，未能转化为自由生成风险的可靠下降。                                       |
| **5. Qwen 定点 32 步拟合提 LR**（[geometry.md §5.3](geometry.md)）                                                                         | `Qwen3-1.7B ← Qwen3-4B-Instruct-2507`；`R512 u160` 暖权重，仅在 4 条饱和位置上做 32 步 Full RKL | **`1e-6` vs `1e-5`**                                    | 饱和目标位置平均 RKL 从 `11.41` 压至 `2.40`（`1e-6` 仅降至 `10.17`），但 **8 个未见对照位置的误差同步翻倍（`2.16 → 4.18`）**。                                                                                                                                                                                                       | 在暖权重上把纯 RKL 推到 `1e-5` 可暴力砸穿局部饱和位置，但代价是共享参数对未见/已对齐位置的剧烈连带损伤。                   |

五组历史证据合围出一条关键缺口：**仓库此前从未在当前主设置（`Qwen3-1.7B ← Qwen3-4B-Instruct-2507`，`batch=256, reuse=16, cap=16384`）上，对纯 Full-RKL 与纯 Full-FKL 同步做“保持其余设置不变、仅将 AdamW LR 从 `1e-6` 提高到 `3e-6` 与 `1e-5`”的严格配对实测**——特别是纯 Full-FKL 提高 LR 之后，究竟是更快越过早期 RKL 尖峰（`0.697`）下探到更低双 KL 平台，还是把错尾泄漏与响应长度推向失控，尚无直接实证。

---

## 3. 新增真实异源 LLM 提高 LR 探针实验（`HQ Job 187`，已完成）

4 臂均已完成 `3 outer = u48`，每臂 `metrics.jsonl` 为 **`53/53` 行（初始评估 1 行、初始化 1 行、inner update 48 行、outer 结算 3 行）**；`train.log` 均记录 `state=complete, returncode=0`，`trainer.log` 均记录 SwanLab `Upload complete`。驱动脚本见 [qwen_lr_probe.py](../../../../research/studies/coherence_plateau/plateau_rootcause/qwen_lr_probe.py)，原始记录位于 `runs/qwen-lr-probe-20261207/`，冻结源码位于 `../frozen-sources/qwen-lr-probe-20261207`。实际完成作业为 `Job 187`；初版 `Job 183` 未进入训练。

### 3.1 严格配对协议与双口径基准（同更新数 vs 同 LR-时间）

全部 4 条实验臂继承 `runs/qwen-full-kl-b256-r16-960u-20261204` 的逐项配置（`Qwen3-1.7B ← Qwen3-4B-Instruct-2507`、去重 16,919 题 DAPO、`batch=256, reuse=16, cap=16384`、constant AdamW `wd=0.01, clip=1.0`、每 outer 固定 `initial256 + teacher64` 双 KL 读出与过滤前 rollout token 归档），**唯一变量是 `actor.optim.lr`**。采用 `3 outer (u48)` 的比较口径是：**既能在 `u16/u32/u48` 做同更新数对照，又能用 `3e-6 × 48` 精确对标 `1e-6` 的 `u144`（9 outer），用 `1e-5 × 48` 精确对标 `1e-6` 的 `u480`（30 outer）。**

### 3.2 完整双 KL 轨迹与同更新数对照

下表直接解析四臂与 `runs/qwen-full-kl-b256-r16-960u-20261204/{qwen4bi-rkl-full-b256-r16,qwen4bi-fkl-full-b256-r16}/metrics.jsonl`，使用 `eval/{rkl,fkl}_256_64/public_{initial,teacher}/all/question_mean`（逐题均值，非 `sample_question_mean`）；数值保留 6 位小数，原始浮点精度以日志为准。全部 6 臂共同 `u0` 为 `rkl_i/rkl_t = 0.388011 / 0.405315`、`fkl_i/fkl_t = 0.383178 / 0.264409`。

| 目标与 LR             | 节点  |  `rkl_i`   |  `rkl_t`   |  `fkl_i`   |  `fkl_t`   |
| :-------------------- | :---- | :--------: | :--------: | :--------: | :--------: |
| **Full-RKL (`1e-6`)** | `u16` | `0.332624` | `0.372082` | `0.359867` | `0.278928` |
| **Full-RKL (`1e-6`)** | `u32` | `0.319253` | `0.344959` | `0.410279` | `0.320956` |
| **Full-RKL (`1e-6`)** | `u48` | `0.314197` | `0.356301` | `0.368179` | `0.300833` |
| **Full-RKL (`3e-6`)** | `u16` | `0.319881` | `0.392824` | `0.364011` | `0.324114` |
| **Full-RKL (`3e-6`)** | `u32` | `0.306450` | `0.356911` | `0.367011` | `0.300479` |
| **Full-RKL (`3e-6`)** | `u48` | `0.297205` | `0.353499` | `0.334215` | `0.293656` |
| **Full-RKL (`1e-5`)** | `u16` | `0.300716` | `0.387085` | `0.346120` | `0.334890` |
| **Full-RKL (`1e-5`)** | `u32` | `0.309761` | `0.386609` | `0.343644` | `0.322461` |
| **Full-RKL (`1e-5`)** | `u48` | `0.276955` | `0.328303` | `0.310756` | `0.279548` |
| **Full-FKL (`1e-6`)** | `u16` | `0.418702` | `0.515114` | `0.244173` | `0.219327` |
| **Full-FKL (`1e-6`)** | `u32` | `0.518811` | `0.697069` | `0.223769` | `0.229532` |
| **Full-FKL (`1e-6`)** | `u48` | `0.492328` | `0.664102` | `0.221305` | `0.230394` |
| **Full-FKL (`3e-6`)** | `u16` | `0.842988` | `1.119282` | `0.272950` | `0.303012` |
| **Full-FKL (`3e-6`)** | `u32` | `0.527868` | `0.700586` | `0.220619` | `0.229519` |
| **Full-FKL (`3e-6`)** | `u48` | `0.515883` | `0.699875` | `0.210182` | `0.224738` |
| **Full-FKL (`1e-5`)** | `u16` | `0.395882` | `0.540349` | `0.203521` | `0.207647` |
| **Full-FKL (`1e-5`)** | `u32` | `0.438863` | `0.589553` | `0.201122` | `0.206145` |
| **Full-FKL (`1e-5`)** | `u48` | `0.415543` | `0.567337` | `0.187948` | `0.196239` |

**SwanLab 在线证据**：以下链接同时与 `trainer.log` 的 run URL、`swanlog/run-*/run-<id>.swanlab` 的 ID 匹配；配置均为 `SWANLAB_MODE=cloud`，日志未见离线回退，上传完成记录如下。

| 探针臂            | SwanLab 在线运行                                                           | 上传完成记录数 |
| :---------------- | :------------------------------------------------------------------------- | :------------: |
| `full-rkl-lr3e-6` | [8clirjzm](https://swanlab.cn/@wnc/MirrorOPD-prefix-longrun/runs/8clirjzm) |    `20734`     |
| `full-fkl-lr3e-6` | [kaewis5b](https://swanlab.cn/@wnc/MirrorOPD-prefix-longrun/runs/kaewis5b) |    `25475`     |
| `full-rkl-lr1e-5` | [d3n04jzv](https://swanlab.cn/@wnc/MirrorOPD-prefix-longrun/runs/d3n04jzv) |    `21816`     |
| `full-fkl-lr1e-5` | [byofb5z3](https://swanlab.cn/@wnc/MirrorOPD-prefix-longrun/runs/byofb5z3) |    `23046`     |

### 3.3 梯度、响应长度与触顶：数值完成不等于分布稳定

`grad_norm` 取 `optim/actor/grad_norm_preclip` 的当步值；响应均长与 cap-hit 属于该 outer **更新前生成**的 rollout，因此 `u16` 行对应初始策略的第一批，`u32` 行才读出第一轮更新后策略的生成后果。日志的 `rollout/response_length/padded_width_fraction` 统计达到当前 padded width 的比例，**只有当 `response_length/max = 16384` 时才可视为 cap-hit**；若最大长度小于 cap，实际触顶为零，不能把最长样本占比 `1/256` 误报为触顶。

| 目标与 LR             | 节点  | `grad_norm` | response 均长（tok） | response 最大长度 |   cap-hit    |
| :-------------------- | :---- | :---------: | :------------------: | :---------------: | :----------: |
| **Full-RKL (`1e-6`)** | `u16` | `3.644650`  |    `1791.957031`     |      `7181`       | `0.000000%`  |
| **Full-RKL (`1e-6`)** | `u32` | `1.430406`  |    `7002.773438`     |      `16384`      | `13.671875%` |
| **Full-RKL (`1e-6`)** | `u48` | `1.059819`  |    `4754.238281`     |      `15506`      | `0.000000%`  |
| **Full-RKL (`3e-6`)** | `u16` | `2.850106`  |    `1784.542969`     |      `8053`       | `0.000000%`  |
| **Full-RKL (`3e-6`)** | `u32` | `0.858816`  |    `11414.472656`    |      `16384`      | `49.609375%` |
| **Full-RKL (`3e-6`)** | `u48` | `0.615665`  |    `5791.820312`     |      `16384`      | `3.515625%`  |
| **Full-RKL (`1e-5`)** | `u16` | `0.664270`  |    `1768.140625`     |      `9736`       | `0.000000%`  |
| **Full-RKL (`1e-5`)** | `u32` | `0.602821`  |    `14329.691406`    |      `16384`      | `62.890625%` |
| **Full-RKL (`1e-5`)** | `u48` | `0.310877`  |    `5949.832031`     |      `15899`      | `0.000000%`  |
| **Full-FKL (`1e-6`)** | `u16` | `7.125551`  |    `1758.187500`     |      `8687`       | `0.000000%`  |
| **Full-FKL (`1e-6`)** | `u32` | `1.636579`  |    `6950.195312`     |      `16384`      | `8.984375%`  |
| **Full-FKL (`1e-6`)** | `u48` | `0.917469`  |    `7598.585938`     |      `16384`      | `4.296875%`  |
| **Full-FKL (`3e-6`)** | `u16` | `4.792023`  |    `1649.664062`     |      `5008`       | `0.000000%`  |
| **Full-FKL (`3e-6`)** | `u32` | `0.993891`  |    `15745.617188`    |      `16384`      | `87.890625%` |
| **Full-FKL (`3e-6`)** | `u48` | `0.459761`  |    `7247.628906`     |      `16384`      | `4.687500%`  |
| **Full-FKL (`1e-5`)** | `u16` | `0.848220`  |    `1712.460938`     |      `7700`       | `0.000000%`  |
| **Full-FKL (`1e-5`)** | `u32` | `0.707228`  |    `12129.664062`    |      `16384`      | `52.343750%` |
| **Full-FKL (`1e-5`)** | `u48` | `0.413456`  |    `7373.644531`     |      `16384`      | `1.953125%`  |

| 目标与 LR             | 前 48 步 `grad_norm` 范围 | 超过 clip `1.0` 的步数 |
| :-------------------- | :-----------------------: | :--------------------: |
| **Full-RKL (`1e-6`)** |    `1.059819–5.421443`    |        `48/48`         |
| **Full-RKL (`3e-6`)** |    `0.524982–5.571758`    |        `33/48`         |
| **Full-RKL (`1e-5`)** |    `0.310877–8.415494`    |        `20/48`         |
| **Full-FKL (`1e-6`)** |   `0.917469–11.843055`    |        `45/48`         |
| **Full-FKL (`3e-6`)** |   `0.459761–11.859081`    |        `31/48`         |
| **Full-FKL (`1e-5`)** |   `0.268853–11.785878`    |        `20/48`         |

四臂均 **`48/48` 更新生效、零跳步、零非有限梯度**，全部 metrics 数值未见 NaN/Inf，`trainer.log` 未见 NaN/Inf 报告；`u0` 没有更新梯度或训练 rollout，故无对应长度/触顶数据。四臂与基线均未保存 damage rate，不能从双 KL 或裁剪步数反推已对齐 token 的损伤率。**高频裁剪在 `1e-6` 基线也存在，不能仅据此宣布高 LR 数值发散**；本探针直接观察到的主要不稳定是第一轮更新后的响应长度与触顶率激增。

### 3.4 等 LR-时间比较与机制结算

**等 LR-时间仅对齐 $\eta \times u$，不对齐新批次数、rollout token 数或计算量**：高 LR 探针只有 3 个新批，基线 `u144 / u480` 分别有 9 / 30 个新批；即使 seed 相同，各臂初始 rollout 也不是逐 token 固定重放。因此下表检验的是这套 on-policy 协议下的实际时间压缩效果，不能把端点差距全部归因于 LR 本身的局部优化效率。

| 目标         | raised LR @ `u48` |    `rkl_i / rkl_t`    |    `fkl_i / fkl_t`    | 等 LR-时间 `1e-6` 基线 | 基线 `rkl_i / rkl_t`  | 基线 `fkl_i / fkl_t`  |
| :----------- | :---------------- | :-------------------: | :-------------------: | :--------------------- | :-------------------: | :-------------------: |
| **Full-RKL** | `3e-6 @ u48`      | `0.297205 / 0.353499` | `0.334215 / 0.293656` | `u144`                 | `0.270090 / 0.313716` | `0.308171 / 0.257882` |
| **Full-RKL** | `1e-5 @ u48`      | `0.276955 / 0.328303` | `0.310756 / 0.279548` | `u480`                 | `0.243527 / 0.268670` | `0.287012 / 0.239821` |
| **Full-FKL** | `3e-6 @ u48`      | `0.515883 / 0.699875` | `0.210182 / 0.224738` | `u144`                 | `0.441622 / 0.591405` | `0.192585 / 0.202222` |
| **Full-FKL** | `1e-5 @ u48`      | `0.415543 / 0.567337` | `0.187948 / 0.196239` | `u480`                 | `0.361072 / 0.478267` | `0.167324 / 0.170912` |

1. **Full-RKL：提高 LR 能加速早期拟合，但远非 `3× / 10×` 的时间压缩，更没有双库平台突破。** 同 `u48`，`3e-6 / 1e-5` 将 `rkl_i` 从 `0.314197` 降至 `0.297205 / 0.276955`，`rkl_t` 从 `0.356301` 降至 `0.353499 / 0.328303`，两库 FKL 也同时改善。但在等 LR-时间下，两档 LR 的四项 KL **全部高于**基线 `u144 / u480`；`1e-5 @ u48` 的 `fkl_t = 0.279548` 仍高于初值 `0.264409`。第一轮更新还使下一批 cap-hit 达 `49.609375% / 62.890625%`（基线 `13.671875%`），说明放大全局步幅同时改变生成状态分布，收益不能解释为单纯跨越 BF16 舍入墙。
2. **Full-FKL：`3×` LR 显著放大过冲；`10×` LR 较快回落，但没有消除双 KL 取舍。** `3e-6` 在 `u16` 将 `rkl_t` 推至 **`1.119282`**（初值 `0.405315`，基线 `u16 = 0.515114`），下一批均长 **`15745.617188`**、cap-hit **`87.890625%`**；到 `u48` 仍为 `0.699875`，甚至高于 `1e-6 @ u48` 的 `0.664102`。`1e-5` 则在 `u16/u32/u48` 为 `0.540349 / 0.589553 / 0.567337`，同 `u48` 的四项 KL 均优于 `1e-6`，但仍全数劣于等 LR-时间的 `u480`；下一批 cap-hit 也达到 `52.343750%`。**更大 LR 并未单调放大 FKL 过冲**：有限 outer 读出显示 `10×` 比 `3×` 小，不能把未采集的 inner 峰值或轨迹当作实测。
3. **预注册判据结算：A 不成立，B 未获支持，C 的分布过冲分支得到支持，数值崩塌分支未出现。** 四臂均未与等 LR-时间基线重合，也未同时压低四项 KL；`3e-6` FKL 的 teacher-bank 恶化与全四臂的第二批触顶激增，支持 `reuse=16` 下放大全局 LR 会放大目标/状态分布反馈的解释。但本探针没有骨干旋转、BF16 可见更新比例、damage rate 或任务准确率读出，不能据此确认表示解锁、token 误伤或能力遗忘，更不能把 `u48` 端点称为长程平台。
4. **工程结论：裸提 LR 是有代价的短程提速手段，尚不是异源平台的修复。** RKL `1e-5` 的同更新数收益和 FKL `1e-5` 的较快回落值得保留，但二者都没有兑现等 LR-时间优势；FKL `3e-6` 的严重过冲也否定了“适中增幅必然更稳”的直觉。后续应检验预热、分层/解耦 LR 与近端稳健保护能否保留提速并压住生成分布偏移；该单次、3-outer 探针本身不提供这些保护机制有效或最优 LR 的证据。

---

## 4. 破局的五类数学杠杆与 82 臂可实现基准验证

回到 [plateau-essence.md §2](plateau-essence.md#2-第一性原理统一方程局部可达性跨状态算子与有效状态测度) 的算子方程：只要平台来自**冻结特征邻域内的慢模式 + 有效状态测度失衡**，破局手段在数学上恰好分为五类杠杆。我们在严格全局可实现的双层非线性网络（`rotated_same` 与参数小 `2.48×` 的 `rotated_small`，2 种子，82 臂完整对照，见 [endpoints.csv](data/rootcause-and-solutions/controlled-82arm/endpoints.csv)，SwanLab 在线 `https://swanlab.cn/@wnc/deep-plateau-study/runs/bxff0a55`）上，同台实测了这五类杠杆及其失败模式：

| 破局路线与数学杠杆                             | 82 臂代表实现（`rotated_small` 2 种子均值） |            均值残差 RKL（基线 `0.2080`）             |             `A / B` 残差             | 隐藏层 CKA（初值 `0.609`） |     骨干相对位移      | 机制诊断与工程启示                                                                    |
| :--------------------------------------------- | :------------------------------------------ | :--------------------------------------------------: | :----------------------------------: | :------------------------: | :-------------------: | :------------------------------------------------------------------------------------ |
| **对照基线**                                   | `baseline_rkl_adamw`（小步幅冻结特征区）    |                       `0.2080`                       |          `0.1099 / 0.3062`           |          `0.6088`          |        `1.29%`        | 典型异源平台：骨干几乎不动，强跷跷板                                                  |
| **杠杆 1A：解耦学习率 + 预热（解锁表示旋转）** | **`route1_decoupled_lr_warmup`**            |          **`0.0993`（残差腰斩 `−52.3%`）**           |        **`0.0402 / 0.1584`**         |  **`0.7812`（大幅对齐）**  |     **`58.03%`**      | **全场第一**：真正把隐藏层旋转到教师特征坐标系，双库同步腰斩                          |
| **杠杆 4：均衡状态覆盖（改 $\mu$）**           | **`route4_balanced_mu`**                    |               **`0.1547`（`−25.6%`）**               |          `0.1584 / 0.1509`           |          `0.6106`          |        `1.29%`        | **全场第二**：不移动特征也能消除双库偏置（Pareto 权衡：B 降半，A 略升）               |
| **杠杆 5：重塑隐式测度（改 $\phi,\ell$）**     | **`route5_rprox_bhatt`**                    | **`0.2004`**（固定 $\mu$ 下 `0.1427` 胜全部 5 损失） |          `0.0955 / 0.3053`           |          `0.6097`          |        `1.42%`        | **损失类第一**：不解锁特征时，在 5 种损失里残差最低、`ESS/N 0.982` 最高、零已对齐误伤 |
| **杠杆 1B：特征对齐（小骨干 LR 下）**          | `route1_feature_align`                      |                 `0.2076`（几乎不动）                 |          `0.1094 / 0.3058`           |          `0.6164`          |        `1.35%`        | **关键反例**：只加特征对齐损失却不给骨干足够位移预算，几乎无效                        |
| **杠杆 3：桥接教师（小骨干 LR 下）**           | `route3_bridge_teacher`                     |                 `0.2080`（几乎不动）                 |          `0.1123 / 0.3036`           |          `0.6082`          |        `1.32%`        | **关键反例**：同理，没有解锁骨干位移时，插值教师不改变准均衡底                        |
| **杠杆 2：未校准步幅的二阶/正交化**            | `route2_kfac_gn` / `route2_muon_orth`       |           `0.2271` / **`0.5161`（崩塌）**            | `0.1680 / 0.2862`；`0.4935 / 0.5387` |    `0.6070` / `0.6003`     | `1.13%` / **`0.28%`** | **工程警示**：Muon/KFAC 对步幅尺度极度敏感，不独立校准极易失活或过冲                  |

将 82 臂机理结论翻译到真实 8×H800 LLM 训练时，必须守住两条现实边界：

1. **受控小网络解锁骨干没有语言先验遗忘代价，但真实 LLM 有**：因此真实 LLM 不能裸用大 LR（`1e-5` 常触发 `teacher-bank` 反弹或 OOD 崩塌），必须把 **杠杆 1（适度预热 + 骨干/头部分层 LR 或余弦退火）** 与 **杠杆 5（`RProx-Bhatt` 平方根稳健外层 + 滚动近端锚点）** 结合起来——`Job 187` 已观察到纯 RKL/FKL 提 LR 后的短程生成过冲（§3），下一步需验证 `RProx-Bhatt` 能否像 `ResOPD` 一样显著抬高安全 LR 上限。
2. **不同瓶颈层需要叠加而非互相替代**：在已验证的 `u80` 实测中，`RProx-Bhatt` 已经解决了**状态内错尾泄漏、离群位置劫持与 `reuse=16` 已对齐误伤**；能否进一步下移 20-outer（`u320`）中后期平台，核心就取决于能否在稳健近端护栏保护下安全抬升有效骨干步幅与状态覆盖。

---

### 参考文献

[^dynamics]: Piskorz, Berthon, van der Schaar. _On-Policy or Off-Policy Learning? A Systematic Study of Distillation Dynamics_. arXiv:2609.35259, 2026. [arXiv:2609.35259](https://arxiv.org/abs/2609.35259)

[^resopd]: ResOPD Authors. _ResOPD: Tail Residualization for Sparse On-Policy Distillation_. arXiv:2610.04882, 2026. [arXiv:2610.04882](https://arxiv.org/abs/2610.04882)

[^offteacher]: Off-Policy Teacher Authors. _On the Off-Policy Teacher in On-Policy Distillation_. arXiv:2609.38360, 2026. [arXiv:2609.38360](https://arxiv.org/abs/2609.38360)

[^prefixopd]: Prefix OPD Authors. _Fast and Effective On-policy Distillation from Reasoning Prefixes_. arXiv:2602.15260, 2026. [arXiv:2602.15260](https://arxiv.org/abs/2602.15260)

[^erropd]: ErrOPD Authors. _ErrOPD: When Does On-Policy Distillation Transfer Teacher Errors?_. arXiv:2605.08737, 2026. [arXiv:2605.08737](https://arxiv.org/abs/2605.08737)

[^rethink2]: Li et al. _Rethinking On-Policy Distillation of Large Language Models II: One Training Example_. arXiv:2609.04172, 2026. [arXiv:2609.04172](https://arxiv.org/abs/2609.04172)

[^spod]: SPOD Authors. _Beyond the Teacher: Understanding and Preserving Distillation Overshoot in Agentic On-Policy Distillation_. arXiv:2610.25034, 2026. [arXiv:2610.25034](https://arxiv.org/abs/2610.25034)

[^rethink1]: Li et al. _Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe_. arXiv:2604.13016, 2026. [arXiv:2604.13016](https://arxiv.org/abs/2604.13016)

[^semi]: Zhao et al. _When Do We Need On-Policy Distillation? Distilling on Offline Student Rollouts Is Often Better_. arXiv:2610.11291, 2026. [arXiv:2610.11291](https://arxiv.org/abs/2610.11291)

[^topd]: TOP-D Authors. _Trust Region Policy Distillation_. arXiv:2607.04751, 2026. [arXiv:2607.04751](https://arxiv.org/abs/2607.04751)

[^geom]: Geometry of OPD Authors. _The Geometry of On-Policy Distillation_. arXiv:2606.07082, 2026. [arXiv:2606.07082](https://arxiv.org/abs/2606.07082)

[^openmopd]: Gao et al. _Open-MOPD: Diagnosing and Fixing Capability Imbalance in Multi-Teacher On-Policy Distillation_. arXiv:2608.19098, 2026. [arXiv:2608.19098](https://arxiv.org/abs/2608.19098)

[^eopd]: EOPD Authors. _Entropy-Aware On-Policy Distillation of Language Models_. arXiv:2603.07079, 2026. [arXiv:2603.07079](https://arxiv.org/abs/2603.07079)

[^propose]: Proposing Better Rollouts Authors. _Proposing Better Rollouts for On-Policy Distillation_. arXiv:2610.36477, 2026. [arXiv:2610.36477](https://arxiv.org/abs/2610.36477)

[^coin]: Li et al. _Every Coin Has Two Sides: On the Dual Nature of Generalization in On-Policy Distillation of Large Language Models_. arXiv:2608.16647, 2026. [arXiv:2608.16647](https://arxiv.org/abs/2608.16647)

[^gopd]: Yang et al. _Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation_. arXiv:2602.12125, 2026. [arXiv:2602.12125](https://arxiv.org/abs/2602.12125)

[^minillm]: Gu et al. _MiniLLM: On-Policy Distillation of Large Language Models_. ICLR 2024, arXiv:2306.08543. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)

[^tml]: Lu et al. _On-Policy Distillation_ & _LoRA Without Regret_. Thinking Machines Lab, 2025. [thinkingmachines.ai](https://thinkingmachines.ai/blog/)
