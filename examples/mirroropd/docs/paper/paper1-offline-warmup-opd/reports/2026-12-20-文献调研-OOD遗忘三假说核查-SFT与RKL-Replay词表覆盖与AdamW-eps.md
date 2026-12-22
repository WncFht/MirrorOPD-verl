# OOD 遗忘三假说文献核查：SFT 与 RKL、Replay 词表覆盖与 AdamW `eps`

2026-12-20 · 文献调研与证据核查报告

> [!NOTE]
> 本文核查对象为 LLM 后训练（post-training）及持续预训练（continual pre-training）中的三条 OOD 遗忘假说，全部外部作者、年份、会议/期刊、arXiv ID 与定量数值均核对自原文 HTML/摘要页。仓内实测对照数据单独标注来源文件，不与外部文献混算。

## 执行摘要与总判表

三条假说均只抓住了 OOD 遗忘机制的一部分，不能按字面无条件成立。下表按“判定等级—核心支持证据—核心反例与边界—对本仓实验的直接含义”给出总览。

| 假说                                                                                | 核查判定                                                                           | 核心支持证据                                                                                                                                                                                                                                                                     | 核心反例与边界条件                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 对本仓实验的直接含义                                                                                                                                                                                               |
| :---------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **假说 1**：不用 SFT/FKL 而改用 RKL 或 on-policy RL，很大程度上就不会有 OOD 遗忘    | **有条件成立，严格受限于学习率、步数、基座多模态性与评测尾部**                     | _RL's Razor_（`2509.04259`）证明 on-policy PG 收敛至 KL 最小解，2×2 消融指向 on-policy 采样而非负梯度[^shenfeld-razor]；_Retaining by Doing_（`2510.18874`）在多模态基座下证明 RKL 少遗忘于 FKL[^chen-retaining]；_SDFT_（`2601.19897`）在持续技能学习上优于 SFT[^shenfeld-sdft] | _Distillation Dynamics_（`2609.35259`）证实控制 LR 后 OnPD/OffPD 遗忘几乎相同，`1e-5 → 5e-5` OOD 掉 `11.2–14.0 pp`，且定理 C.2 证明 RKL 无分布无关 rollout 稳定界[^piskorz-dynamics]；_Tune for Retention_（`2611.34579`）在 Science/ToolUse 上用低 LR 小 BS 让 SFT 追平 SDFT[^joshi-retention]；_DPH-RL_（`2509.07430`）指出 RLVR 中 RKL 反而加速 `Pass@k` 崩塌[^li-dphrl]；_CFA_（`2611.39202`）揭露单域 RL 的最差基准暴跌高达 `67%`（GSPO `43–48%`）[^kumar-cfa] | 本仓 `Off-RKL` 在 `u160` 比 `Off-FKL` 高 `+4.43 pp` 但在 `u1058` 汇合至 `60.07%` vs `61.00%`，与文献一致：RKL 优势属**早期小位移、多模态起点窗口效应**；必须同时汇报最差基准尾部而非均值，并把 LR 作为第一控制变量 |
| **假说 2**：通过 replay 把词表里剩下的未见词都“见过一次”，也能消除 OOD 遗忘         | **不成立（仅“见过一次”远不够；必须区分词表计数覆写、分布多样重放与函数空间锚定）** | 词表缺口确实解释输出头单向负梯度：`2610.09835` 中 `K=1,000` 计数冻结与逐步门控可去遗忘 `38.1–70.7%`（`Table A8`）[^han-silence]；_CFA_（`2611.39202`）用均匀随机 token 作为**分布锚定输入**（非 CE replay）将最差基准遗忘压到 `0.1–9.1%`[^kumar-cfa]                             | `2502.06042` §4.4 证实 `1%` replay 若只重复小词池（`32KT–3.2MT`）会在预训练分布上**过拟合**，真正生效依赖流式多样性[^bethune-scaling]；`2403.08763` 证实弱偏移（SlimPajama）需 `5%` replay、强偏移（German）需 `25%` replay 才能追平联合重训[^ibrahim-cpt]；`2610.09835` 中分布内 Alpaca 几乎无未见词，却仍有主体 MLP/Attention 遗忘（冻结 MLP 去 `27.9–44.8%`）[^han-silence]；`2605.26097` 证实模型容量饱和时连 replay 也无效[^marek-selfreplay]                  | 对 `Qwen3-1.7B`（`71.9%` 未见词），造假句让未见词各出现一次无法消除 `L27` 奇异框架旋转、已见词风格覆写与主体特征干涉；低成本替代方案应比较 `eps=1e-4`、真实多样 `1–5%` replay 与 `CFA` 式参考分布锚定三臂          |
| **假说 3**：拉高 `lm_head / embed_tokens` 的 AdamW `eps`，可缓解但只能缓解 OOD 遗忘 | **高度成立（前提为高词表缺口 + 自适应优化器 + 稳定 LR 区间）**                     | `2610.09835` 在 7 个稳定模型（160M–12B、4 架构）上仅对输出层设 `eps=1e-4`，无损消除 **`39.4–67.9%`** 遗忘（`Table 5`）；与 `1%` replay 叠加后总降幅达 `79.8%`（Qwen）/ `74.4%`（OLMo）（`Table 6`）；救回释放头 LoRA 的 `23×` 遗忘暴涨（消除 `91.1%`）[^han-silence]             | 稳定区间内仍有 **`32.1–60.6%`** 遗忘无法消除（叠加 `1%` replay 后仍余 `20.2–25.6%`）；分布内 Alpaca 下输出层 `eps` 仅去 `5.6–14.6%`（`Table 4`）；高 LR 崩塌区（Pythia-160M `3e-4`）反而恶化 `-22.1%`，`1e-3` 下降至 `1.6–8.8%`（`Table A11`）；只适用于 Adam/AdamW 等逐坐标自适应优化器，不覆盖 Muon[^han-silence]                                                                                                                                                 | 仓内 `Off-FKL 1e-5` 的未见词漂移 `emb_unseen_relL2` 与 `u160/u320` IFEval 达 $r=-0.9739$。该干预成本为零、可直接做因果剥离实验，预计能显著缓解但无法消除主体旋转与末尾对话风格溢出                                 |

## 一、假说 1 核查：SFT/FKL vs RKL/RL 的 OOD 遗忘机制

用户假说认为：“OOD 遗忘很大程度源于使用 SFT（或 FKL）；如果改用 RKL（或 on-policy RL），很大程度上就不会有 OOD 遗忘。”文献核查需要将两个常被混为一谈的因素拆开：**散度方向（FKL mass-covering vs RKL mode-seeking）**与**采样分布（on-policy vs off-policy）**，同时控制**学习率、训练步数、基座模态结构与评测指标聚合方式**。

### 1.1 支持证据：为什么 on-policy 与 RKL 在特定条件下少遗忘

_RL's Razor_[^shenfeld-razor]（Shenfeld, Pari & Agrawal，ICLR 2026，`arXiv:2509.04259`）在 Qwen2.5-3B-Instruct（Math / Science Q&A / Tool Use）、OpenVLA 7B 与 ParityMNIST 上报告了一个经验遗忘律：微调后模型在旧任务上的遗忘幅度，主要由**新任务输入分布上的前向 KL 偏移** $\mathbb{E}_{x\sim\tau}[\mathrm{KL}(\pi_0 \Vert \pi)]$ 决定（ParityMNIST 二次拟合 $R^2=0.96\pm 0.01$，反向 KL $0.93\pm 0.01$，TV $0.80\pm 0.01$，Fisher 加权权重 $L_2$ $0.58\pm 0.02$，激活 $L_1/L_2$ $0.52/0.55$；LLM 实验二次拟合 $R^2=0.71$）。作者进一步给出 2×2 消融（Science Q&A）：对比 GRPO（on-policy + 负梯度）、1–0 Reinforce（on-policy、无负梯度）、SFT（off-policy、无负梯度）与 SimPO（off-policy + 负梯度），结果显示 1–0 Reinforce 紧贴 GRPO，而 SimPO 紧贴 SFT，表明决定低 KL 与高保留的关键因素是 **on-policy 采样分布**，而非负梯度。理论上，Theorem 5.2 证明在二元奖励与凸策略族 $\Pi$ 下，策略梯度收敛至最小 KL 解 $\pi^\dagger = \arg\min_{\pi \in P^* \cap \Pi} D_{\mathrm{KL}}(\pi \Vert \pi_0)$。同时，若将 SFT 数据替换为该最小 KL 分布（oracle SFT）或 RL 自生成轨迹，SFT 可以追平甚至超过 RL。

_Retaining by Doing_[^chen-retaining]（Chen, Razin, Narasimhan & Chen，ICML 2026，`arXiv:2510.18874`）补齐了 _RL's Razor_ 未区分的散度方向机制。作者用双分量混合分布建模基座（旧知识模态 + 目标任务模态），发现结论严格取决于**基座分布是否多模态**：

- **单模态基座（uni-modal）**：初始策略未覆盖目标任务独立模态时，**FKL（SFT 类比）比 RKL（RL 类比）更少遗忘**。因为 RKL 会把唯一概率峰迅速拖离旧知识，而 FKL 会拉伸概率覆盖新旧两端。
- **多模态基座（multi-modal）**：现代预训练或指令微调 LLM 已同时包含旧知识与目标任务的模态，此时 **RKL 比 FKL 更少遗忘**。因为 RKL 具备寻模（mode-seeking）特性，可以在不重新分配旧模态概率质量的前提下锁定目标模态，而 FKL 强行铺满目标分布会造成严重概率质量抽离。

作者进一步验证，在每个 epoch 开头采样近似 on-policy 数据做 SFT（Iterative-SFT），即可显著降低遗忘，将“低遗忘”与 RL 的 KL 惩罚或优势估计解耦。沿同一脉络，_SDFT_[^shenfeld-sdft]（Shenfeld et al.，ICML 2026，`arXiv:2601.19897`）利用示教条件化的 EMA 教师 $\pi_{\bar\theta}(\cdot \mid x, y^*, \hat y_{<t})$ 在学生自采轨迹上做自蒸馏，实现了无显式奖励的持续技能积累；Uemura 与 Suzuki 的有向无环图（DAG）推理理论[^uemura-overwriting]（`arXiv:2610.05200`）也给出同向解释：OPSD 依赖正确输出提示触发稀疏有效更新，而 SFT 沿着固定轨迹执行稠密参数覆写。

### 1.2 反例与边界条件：RKL 与 on-policy RL 何时会同样遗忘

四组独立证据直接限制了假说 1 的适用范围。

#### 反例 A：控制 LR 后，rollout 策略并非遗忘主因，且 RKL 对离策略与大 LR 更脆弱

_Distillation Dynamics_[^piskorz-dynamics]（Piskorz, Berthon & van der Schaar，2026，`arXiv:2609.35259`）在强弱同家族蒸馏（Llama-3.1-8B → Llama-3.2-1B-Instruct 为主，Qwen2.5-7B → Qwen2.5-1.5B-Instruct 为附）上将 rollout 策略 `{OnPD, OffPD}`、全词表 KL 方向 `{FKL, RKL}` 与学习率 `{1e-5, 5e-5}` 做全因子交叉（MedReason、Science、Countdown-3，均长 `94–135` tok，150 步，batch 32，3 种子；另含长推理 Numina-MATH，均长 `622` tok，1000 步，batch 128）：

- **学习率主导遗忘与更新稀疏度**：7 个 OOD 基准均值在 `lr=1e-5` 下变化 $\le 1.3$ pp，升至 `5e-5` 后骤降 **`11.2–14.0 pp`**；参数更新稀疏度（阈值 $10^{-6}$）从 `85.3–89.6%` 跌至 `51.9–60.0%`（阈值 $10^{-8}$ 下趋势不变）。在 Numina-MATH（附录 A.3）中，`1e-5` 保持约 `41.4%` 的 OOD 均值与 `92–93%` 稀疏度，`5e-5` 跌至 `33.7–35.9%` 与 `63–70%` 稀疏度。
- **OnPD 并未系统性少遗忘或更稀疏**：在全部匹配对照中，OffPD 的参数更新稀疏度不低于 OnPD；在 Countdown-3 的 LR 扫描中，OffPD 在几乎每个匹配 LR 下遗忘反而略少。在 Qwen2.5-1.5B 高 LR（`5e-5`，附录 A.5 Fig. 15）下，偏学生的 on-policy rollout（$\lambda > 0$）甚至出现**更严重**的遗忘。
- **FKL 对 rollout 极稳健，RKL 无分布无关稳定界**：主实验中 FKL 的目标准确率稳定在 `71–73%`，RKL 却在 **`35–72%`** 间大幅波动。作者在附录 C 中给出严格理论解释：FKL 的 logit 梯度 $\pi_S(v)-\pi_T(v) \in [-1,1]$，在学生 logit Jacobian 有界时对 rollout 的 TV 距离呈 Lipschitz 稳定（Theorem C.1）；而 RKL 的 logit 梯度为 $\pi_S(v)[\log(\pi_S(v)/\pi_T(v)) - D_{\mathrm{R\text{-}KL}}]$，**Theorem C.2** 构造二元词表与单位 Jacobian 反例，证明当 $\pi_S=(1/2,1/2)$、$\pi_T=(\delta, 1-\delta)$ 时，两 rollout 的 TV 距离恒为 $\varepsilon$，预期梯度差却按 $\frac{\varepsilon\sqrt{2}}{8}|\log((1-\delta)/\delta)|$ 随 $\delta \downarrow 0$ 无界发散，不存在分布无关的 rollout 稳定界。
- **风格迁移与长链例外**：在西班牙语教师风格迁移实验（附录 A.11）中，**只有 `OnPD + RKL`** 抑制了无关风格迁移，`OffPD + RKL` 仍几乎完全迁移成西班牙语；在长推理 Numina-MATH 的 `1e-5` 下（单次运行，属提示性证据），`OnPD + RKL` 取得最高 MATH-500（`59.0%` vs 基线 `53.1%`）；在更难的 Countdown-4E 零样本外推上，OnPD 领先 OffPD `10–15%`，但继续跑 300 步 RLVR 后，`OnPD + RKL`（`1e-5`）发生奖励崩塌，反而是 `OffPD + FKL`（`1e-5`）达到最高稳态回报。

**稀疏度归因的方法学冲突**：_Distillation Dynamics_ 与 _RL's Razor_ 对稀疏度的定义也存在方法学冲突：Mukherjee 等人[^mukherjee-subnetworks]（NeurIPS 2025，`arXiv:2505.11711`）报告 RL 仅更新 `5–30%` 参数子网且呈满秩更新；_RL's Razor_ §6 则指出其观测到的稀疏性来自 **bf16 尾数截断**，切到 float32 后稀疏性消失但性能不变。因此不能把“参数更新稀疏”直接等价为 RKL/RL 少遗忘的因果机制。

#### 反例 B：按“增益 + 保留”联合调参后，vanilla SFT 大幅缩小与 SDFT 的差距

_Tune for Retention, Not Just Gain_[^joshi-retention]（Joshi, Srebro & Malach，2026，`arXiv:2611.34579`）复现了 _SDFT_[^shenfeld-sdft] 与 _Retaining by Doing_[^chen-retaining] 的实验，指出既有文献普遍以“最大化新任务指标”选 SFT 超参，人为放大了 SFT 的遗忘。在 Qwen2.5-7B（并扩展至 14B 与 Llama-3.1-8B）与 9 类旧能力基准上，按联合效用 $\mathcal{U}_{\mathsf{LR}} = \Delta_{\mathsf{L}} + \Delta_{\mathsf{R}}$ 选型后（Table 1）：

| 任务    | 方法     | 新任务增益 $\Delta_{\mathsf{L}}$ (pp) | 旧任务遗忘 $-\Delta_{\mathsf{R}}$ (pp) | 联合效用 $\mathcal{U}_{\mathsf{LR}}$ | 仅按新任务选型的遗忘 $-\Delta_{\mathsf{R}}$ (pp) |
| :------ | :------- | :-----------------------------------: | :------------------------------------: | :----------------------------------: | :----------------------------------------------: |
| Science | SFT      |             `34.6 ± 1.2`              |              `1.4 ± 0.3`               |                `33.2`                |                   `8.5 ± 0.3`                    |
| Science | SDFT     |             `37.0 ± 0.7`              |              `3.2 ± 0.2`               |                `33.8`                |                   `6.4 ± 1.7`                    |
| ToolUse | SFT      |             `28.5 ± 2.6`              |              `2.8 ± 0.4`               |                `25.8`                |                   `2.8 ± 0.4`                    |
| ToolUse | SDFT     |             `28.5 ± 2.6`              |              `2.1 ± 0.4`               |                `26.4`                |                   `2.1 ± 0.4`                    |
| **MBE** | **SFT**  |             `23.3 ± 1.2`              |            **`9.9 ± 1.7`**             |              **`13.4`**              |                   `9.9 ± 1.7`                    |
| **MBE** | **SDFT** |             `26.7 ± 2.5`              |            **`5.4 ± 0.6`**             |              **`21.3`**              |                   `8.5 ± 0.9`                    |

该表既构成假说 1 的反例，也划清了其真实边界：在 Science 与 ToolUse 上，低 LR + 小 BS 的离线 SFT 即可把遗忘压到 `1.4–2.8 pp`，追平 SDFT；但在更难折中的 **MBE** 上，SDFT 仍显著占优（在 $-\Delta_{\mathsf{R}} \le 3$ pp 预算下，SFT 仅获 `7.3 ± 0.3` pp，而 SDFT 获 `18.5 ± 1.9` pp）。而且 **SDFT 同样需要保留感知调参**（MBE 上仅按新任务选型，增益只多 `0.1 pp` 却多丢 `3.1 pp` 保留）。类似地，Lin 等人[^lin-sft]（ICLR 2026，`arXiv:2509.20758`）证明小 LR 与 TALR（降低难 token 权重）可大幅减轻 SFT 的通用能力退化；Catalán-Tatjer 与 Geiping[^catalan-cliff]（ICML 2026 / OpenReview）刻画了 SFT 学习 - 遗忘帕累托前沿的陡峭“悬崖”相变；Rofin 等人[^rofin-overtraining]（COLM 2026，`arXiv:2604.13627`）指出长预训练推高损失面曲率（EoS 尖锐度），会放大后续微调的有效步长与特征漂移（catastrophic overtraining）。

#### 反例 C：RLVR 中 RKL 加速多样性崩塌（`Pass@k` 退化）

_The Choice of Divergence_（DPH-RL）[^li-dphrl]（Li et al.，2025/2026，`arXiv:2509.07430`）揭示了假说 1 的另一面：在 RLVR 中，**mode-seeking 的反向 KL 惩罚会加速策略收缩与多样性崩塌**，表现为 `Pass@1` 上涨的同时多采样 `Pass@k` 与 OOD 技能退化。改用质量覆盖（mass-covering）的 $f$-散度（如 FKL 或 JS 散度）作为锚定项后，DPH-RL 相当于在训练中引入主动重放，同时提升了域内与域外的 `Pass@1` 和 `Pass@k`。RKL 的寻模性在“保留基座旧模式”与“压扁基座内部多解多样性”之间存在天然张力，当评测要求广覆盖或严格约束时，RKL 反而可能损害保留。

#### 反例 D：单域 RL 的均值假象与最差基准尾部崩塌

_CFA_[^kumar-cfa]（Kumar et al.，2026，`arXiv:2611.39202`）对“RL post-training 几乎不遗忘”提出了最尖锐的实证挑战：在 Qwen3-VL（2B / 4B / 8B）上，单域 RL 微调的**套件均值**看似平稳（因为无关任务涨分抵消了掉分任务），但单个留出基准出现**高达 `67%` 的静默崩塌**；在 InternVL3.5 与 Gemma 4 上，**GSPO** 在最差基准上同样下跌 **`43–48%`**。`CFA` 的结果揭示了仅看平均 OOD 指标会严重低估 RL 的选择性遗忘，与 _Tune for Retention_[^joshi-retention] §5.4 发现“遗忘主要落在生成式任务（IFEval、Code、Math、安全拒答）而非选择题”互为印证。

### 1.3 机制辨析：散度方向 vs on-policy 采样分布

综合上述文献，假说 1 的因果结构可以拆解为如下判别表：

| 机制维度                                 | 主导效应                                                                                                                | 什么时候保护 OOD                                                                                                          | 什么时候失效甚至恶化                                                                                                                                                                                                                                |
| :--------------------------------------- | :---------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **on-policy 采样分布**（$\rho = \pi_S$） | 把更新限制在基座已赋予非零概率的前缀上，抑制分布偏移与无关风格注入[^shenfeld-razor][^chen-retaining][^piskorz-dynamics] | 基座已有多模态支持、且学习率处于保留区内；对抑制教师风格溢出最有效（`OnPD+RKL`）                                          | 高 LR 下依然触发 OOD 崩塌（`2609.35259` `5e-5` 掉 `11.2–14.0 pp`；Qwen2.5 下 $\lambda>0$ 甚至更差）；单域 RL 仍会产生最高 `43–67%` 的最差基准尾部崩塌[^kumar-cfa]                                                                                   |
| **RKL 散度方向**（mode-seeking）         | 权重因子 $\pi_S(v)$ 对学生低概率的未见/教师独有 token 梯度趋零，避免无差别拉升全词表                                    | **多模态基座 + 小位移早期窗口**，可在不抽干旧模态质量的前提下拟合目标模态[^chen-retaining]                                | **off-policy RKL**：无分布无关梯度界，log-ratio 爆炸导致震荡崩塌[^piskorz-dynamics]，且仍迁移教师风格；**长步数 / 大 LR RKL**：一旦累积漂移跨过悬崖，仍发生严重遗忘；**单模态基座 / `Pass@k`**：反而比 FKL 更易丢多样性[^chen-retaining][^li-dphrl] |
| **FKL 散度方向**（mass-covering）        | 梯度 $\pi_S(v)-\pi_T(v)\in[-1,1]$ 有界，对 rollout 漂移 Lipschitz 稳定                                                  | 低 LR 下最稳定，且域内 `Pass@10` 与后续 RLVR 起点质量往往优于 RKL[^piskorz-dynamics]；在 RLVR 锚定项中优于 RKL[^li-dphrl] | 强制覆盖全词表教师分布，在多模态基座 + 窄域/高词表缺口数据上更容易把概率质量抽离旧模态并放大小梯度未见词漂移                                                                                                                                        |
| **学习率与步数闸门**                     | 控制累计步长 $A_T=\sum \eta_k$ 与更新相对通用文本输入子空间的落点                                                       | 低 LR 足以让 SFT/FKL 在 Science/ToolUse 等任务上把遗忘压到 `<3 pp`[^joshi-retention][^piskorz-dynamics]                   | 任何目标函数在越过曲率悬崖后均会崩塌；_RL's Razor_ 的 KL 规律本身在**跨优化器**比较下失效（`2612.02912` 中 held-out 优化器 $R^2 \le 0.11$）[^jin-kfac]                                                                                              |

此外，Jin 等人[^jin-heals]（`arXiv:2509.12235`）指出 SFT → RL 流程中“RL 看起来更泛化”常源于**修复效应**：OOD 性能在 SFT 早期见顶后下降，后续 RL 仅在有限 SFT 检查点窗口内修复被奇异向量旋转损伤的 OOD 能力，并未超越早期 SFT 峰值。这与本仓观察到的“早期 `u160` 下 `Off-RKL`（`62.29%`）比 `Off-FKL`（`57.86%`）高 `+4.43 pp`，但满 epoch `u1058` 下 `Off-RKL` 经历 `u320` 方差尖刺后跌回 `60.07%`，与 `Off-FKL`（`61.00%`）汇合”高度吻合（来源：仓内报告 `2026-12-19-IFEval遗忘机制的文献、微观解剖、权重几何与理论分析.md`）。

## 二、假说 2 核查：Replay 光“见过剩余词表”够不够

用户假说认为：“通过 replay 数据把词表里剩下的未见词都‘见过一次’，也能消除 OOD 遗忘。”文献核查必须严格区分三种机制上完全不同的操作：

1. **纯词表覆盖 / 计数修复**：只让未见 token 在训练文本中出现一次或极少数次，试图抵消输出头的单向负梯度；
2. **语义/格式/任务分布重放（experience / pretraining replay）**：混入来自原始预训练分布或代表性下游任务的真实、多样化序列并继续做 NTP；
3. **无内容分布锚定（content-free anchoring）**：在随机 token 序列上**不做 NTP**，而是惩罚当前策略与冻结参考策略 $\pi_0$ 的分布差异。

### 2.1 支持证据：词表曝光确实直接影响输出头负向推力，随机输入也能用于锚定

支持假说 2 直觉的直接证据来自两条线索。

第一，在输出头维度上，_A Deafening Silence_[^han-silence]（Han, Song & Park，2026，`arXiv:2610.09835`）证明高词表缺口（vocabulary deficiency，即旧域评测位置中目标 token 在新语料计数 $c(t) < K=1{,}000$ 的占比）严格排序了同一基座上不同新领域的基线遗忘幅度（`Table 3`：Pythia-410M 上 math `33.9%` → `0.0431` nats、code `55.9%` → `0.0803` nats、Korean `63.2%` → `0.6565` nats；Pythia-1.4B 与 Qwen2.5-0.5B 同样严格同序）。其等效机制实验（`Table A8`）显示，只要阻断未见/低频行（$c(t)<1{,}000$）的更新，就能消除 `38.1–70.7%` 的遗忘。但需注意：**阻断更新所需的阈值是 `c(t) >= 1,000` 级别的有效暴露，并非“见过一次”。** 如果某个 token 只出现一次，在其后成千上万步未出现时仍会持续承受 $(p_t - 0)h = p_t h$ 的单向负梯度，AdamW 仍会在这些步骤上放大其微小梯度。

第二，_CFA_[^kumar-cfa]（`arXiv:2611.39202`）提出了一个容易被误读为支持假说 2 的重要结果：在无真实旧数据条件下，仅使用**均匀随机 token 序列**构造的锚点，效果可以追平甚至在中等预算下超越精选的 5 维真实 coreset replay，将 Qwen3-VL 全 9 组域 - 规模组合的最差基准遗忘限制在 `0.1–9.1%`（所有基线至少有一项掉 `36%` 以上），将 InternVL3.5 与 Gemma 4 上 GSPO 的最差基准掉分从 `43–48%` 压至 `<6%`。**关键区别在于损失函数**：CFA 绝非把随机 token 当作 replay 数据做交叉熵训练（那会直接摧毁语言建模能力），而是将其作为探针输入，对当前策略和冻结参考策略 $\pi_0$ 在嵌入空间的 next-token 分布施加 **Fisher 加权 MMD 惩罚**（EWC 的 Gauss-Newton 推广）。因此 CFA 证明的是“**函数空间参考锚定**未必需要语义内容”，而不是“NTP 数据 replay 只需要见过词表”。

### 2.2 反例与边界条件：为何“见过剩余词表”消除不了 OOD 遗忘

四组实证与理论证据表明，仅靠“词表覆盖”做 replay 既不能在输出头根治问题，更不能触及隐藏层与风格层的遗忘源。

1. **只覆盖少量重复 token 会直接过拟合预训练分布**：Béthune 等人[^bethune-scaling]（Apple，2025，`arXiv:2502.06042`）在 GPT-2 架构（最高 XL `1.3B`，词表 `32,000`，RedPajamaV2 → The Pile 12 域，1500 组微调）上建立遗忘缩放律：
   $$\mathcal{L}_{\mathrm{pt}} = \mathcal{L}_{\mathrm{pt}}^0 + A \frac{D_{\mathrm{ft}}^\beta}{\bigl((1+Bp)N\bigr)^\alpha} + E,$$
   其中 $p$ 为混入的预训练流式数据比例，Bootstrapped MRE 仅 `0.49%`。与预训练分布差距越大的域（如 `Dm mathematics`，拟合系数 $B = 9{,}135$），遗忘越重且越依赖 replay；接近域（如 `Wikipedia en`，$B = 287$）则需求较低。虽然无重复流式混入 **`p=1%`** 预训练数据即可在不损伤微调损失的前提下显著屏蔽遗忘，但作者在 **§4.4** 专门限制 `1%` replay 的可用 token 池为 `32KT / 96KT / 320KT / 920KT / 3,200KT` 并允许重复，结果观察到**可用池越小时，预训练验证损失在微调后期越早出现过拟合回升**。该实验直接否定了“把固定的一小批词表 token 反复喂进去就够用”的设想：replay 真正起作用依赖**持续的多样化分布覆盖**。

2. **真实 replay 需要多少比例，取决于分布偏移强度**：Ibrahim 等人[^ibrahim-cpt]（TMLR 2024，`arXiv:2403.08763`）在持续预训练中系统对比 `0% / 1% / 5% / 10% / 50%` replay 并配合学习率重预热与重衰减：
    - 弱偏移（The Pile → SlimPajama）：`1%` 已显著降低遗忘，**`5%` replay** 即可在平均损失上接近联合重训；
    - 强偏移（English → German）：需要 **`25%` replay** 才能匹配联合重训；
    - 极端比例（`50%` replay）：虽然遗忘更低，但会显著拖慢目标域适应（在 SlimPajama 上少见 `150B` token 时损失接近）。
      即便使用高质量、真实分布的预训练语料，单靠 `1%` 在强偏移下也未必能完全消除遗忘（在 `2610.09835` `Table 6` 中，Qwen/Korean 加 `1%` replay 单独仅减少 **`27.7%`** 遗忘，OLMo/Korean 加 `1%` replay 单独仅减少 **`38.4%`** 遗忘）。

3. **隐藏层特征干涉、奇异框架旋转与主体漂移不受词表覆盖控制**：
    - 在**词表不缺**的分布内指令微调（Alpaca）中，`2610.09835` `Table 4` 与 `Table A16` 证实遗忘转移到了主体（MLP 与 Attention），此时冻结输出层几乎无效（Pythia-410M `2.7%`、Pythia-1.4B `0.3%`），输出层 `eps` 也仅去 `5.6–14.6%`；而冻结 MLP 可消除 `27.9–44.8%` 的遗忘（但牺牲 `3.7–15.4%` 目标学习），对主体施加 `eps=1e-4` 可去 `32.5–35.6%`（Pythia-1.4B 付出 `-6.7%` 学习代价）[^han-silence]。
    - Chen、Zhu 与 Wang[^chen-interference]（`arXiv:2611.05003`）从特征干涉几何出发指出，窄域 SFT 数据会破坏预训练形成的近正交特征叠加结构，推动激活向量跨过输出 Laguerre-Voronoi 决策超平面而翻转无关任务预测。这类干涉发生在**已见词与高频语义特征**共现子空间上，与未见词计数无关。
    - Jin[^jin-kfac]（`arXiv:2612.02912`）进一步在 Llama-3.2 1B/3B 上证明，LoRA 微调的跨优化器遗忘由 K-FAC Fisher 范数 $\operatorname{tr}(\Delta W^\top G\,\Delta W\,\Sigma)$ 决定（held-out 优化器 $R^2 = 0.55\text{–}0.79$）；从更新中投影移除通用文本输入协方差 $\Sigma$ 的主子空间，可在**任务精度与 KL 不变**的情况下把遗忘降低 **9 倍**。决定遗忘的关键是更新在通用文本隐藏层输入子空间 $\Sigma$ 上的投影，而非词表 ID 是否被扫过一遍。
    - Jin 等人[^jin-heals]（`arXiv:2509.12235`）与本仓权重探针均表明，奇异值基本稳定，OOD 退化与权重矩阵奇异向量框架旋转密切相关（本仓 `Qwen3-1.7B` 末层 `L27 U16` 旋转与 `u160/u320` IFEval 达 $R^2=0.8487$；且 `94` 道遗忘题中 **`90.4%`（85/94）正常停机**，失效主要为末尾多出教师对话寒暄 `"Let me know if..."` 或 `"Note: ..."`，触碰严格合取判分，属**已见词风格覆写**）。

4. **模型容量饱和时，连高质量自生成 replay 也会失效**：Marek 等人[^marek-selfreplay]（2026，`arXiv:2605.26097`）证实，在容量未饱和时，从模型自身分布（如 `<BOS>` 提示）采样的**自生成 replay** 几乎能消除遗忘并支持高 LR 快速微调；但当模型预训练已逼近容量饱和时，即便引入 replay，吸收新知识仍必然覆写旧知识。这一边界提醒我们，小参数高强度训练下（例如 `1.7B` 承受长链高密度数学蒸馏），replay 同样存在容量上限。

### 2.3 小结：三类“补词/重放”方案的边界对比

| 方案类型                                                                |        是否需要真实旧语料         |               解决输出头未见词负梯度                |                解决主体漂移 / 特征干涉 / 奇异旋转                 |        解决已见词风格覆写        | 主要风险与成本                                                                     |
| :---------------------------------------------------------------------- | :-------------------------------: | :-------------------------------------------------: | :---------------------------------------------------------------: | :------------------------------: | :--------------------------------------------------------------------------------- |
| 构造文本让剩余词表“各见一次”（假说 2 原文）                             |                否                 | 极弱（`c(t)=1` 远低于 `K=1,000`，仍持续承受负推力） |                                否                                 |                否                | 无语义/格式分布，重复小词池易过拟合[^bethune-scaling]，破坏语言先验                |
| 真实、多样化预训练/通用指令 replay（`1–5%` 弱偏移，`25%` 强偏移）       | 是（或自生成[^marek-selfreplay]） |               是（对高频旧域词有效）                |              是（通过真实 $\Sigma$ 与 $G$ 锚定主体）              | 是（恢复通用对话结束与格式分布） | 增加 token 成本；容量饱和下失效；强偏移下低比例不够[^ibrahim-cpt][^han-silence]    |
| 无内容分布锚定（`CFA`[^kumar-cfa]：随机 token + Fisher-MMD vs $\pi_0$） |                否                 |                      间接约束                       | 部分/显著（在嵌入空间锚定输出分布，压低最差基准掉分至 `<6–9.1%`） |   间接约束（若不偏离 $\pi_0$）   | 需保留冻结参考模型前向计算，非纯 NTP 配方；尚未在纯数学长 CoT 蒸馏 + IFEval 上复验 |

## 三、假说 3 核查：拉高 `lm_head / embed_tokens` 的 AdamW `eps` 与冻结输出头

用户假说认为：“把 AdamW 在 `lm_head / embed_tokens` 上的 `eps` 拉高，减少自适应步长对未见词微小梯度的放大，可以缓解但**只能缓解**（不能根治）。”文献核查结果对该假说的机制判断、有效幅度与残余边界都给出了高度一致的定量确认。

### 3.1 _A Deafening Silence_（`2610.09835`）原文精确实验结果

Han、Song 与 Park[^han-silence]（2026，`arXiv:2610.09835`）系统测量了 AdamW 下未见词输出嵌入漂移的因果份额。对于未作为目标出现在 $\mathcal{D}_{\mathrm{new}}$ 中的 token $t$，交叉熵 softmax 梯度为 $(p_t - \mathbf{1}[t=y]) h = p_t h$，在所有位置持续沿 $-p_t h$ 方向推进；由于上下文表征 $h$ 共享且无反向拉回，这些梯度幅度极小但方向高度一致（底部 $\sqrt{\hat v}$ 带的方向一致性达 `0.67–0.90`）。在 AdamW 更新 $\Delta\theta = -\eta(\frac{\hat m}{\sqrt{\hat v}+\epsilon} + \lambda\theta)$ 中，默认 $\epsilon=10^{-8}$ 远低于绝大多数参数（Pythia 仅 `3.5–15.4%`、Qwen 仅 `5.0%` 的非零参数满足 $\sqrt{\hat v} < 10^{-8}$，`Table A4`），于是 $\hat m$ 与 $\sqrt{\hat v}$ 同步缩小，未见词获得接近满额学习率 $\eta$ 的有效步长。相比之下，非共享输入嵌入仅在该词显式出现时才更新（5 个非共享模型中 `34.8–51.2%` 的输入参数全程保持 $\sqrt{\hat v}=0$，而所有 6 个模型的输出嵌入均无零坐标参数）。

#### 1. 仅冻结一处（因果份额）vs 仅对输出层设 `eps=1e-4`

- **最低 $\sqrt{\hat v}$ 输出带因果定位**（`§4.1`, `Table 2`）：冻结 $\sqrt{\hat v} < 10^{-6}$ 的输出嵌入行，在 5 个稳定模型（Pythia-410M/1.4B、TinyLlama-1.1B、OLMo-2-1B、Qwen2.5-0.5B）上消除 **`31.3–51.0%`** 遗忘且不伤目标学习（`+0.1%` 至 `+5.2%`）；同带的非共享输入嵌入仅 `-1.5%` 至 `+1.4%`；同带主体仅 `-1.3%` 至 `+2.7%`；等参数量（count-matched）主体冻结仅 **`0.4–12.3%`**（Pythia-160M 在崩溃率例外为 `28.5%`）。
- **整表冻结 vs 低 $\sqrt{\hat v}$ 行阻断**（`Table 4`, `Table A17`）：在 KoAlpaca（非共享）上，**冻结整个输出模块**反而失效（Pythia-410M `-3.7%`、Pythia-1.4B `-1.6%`），而低 $\sqrt{\hat v}$ 输出层 `eps=1e-4` 消除 **`29.8%` / `33.1%`**（附录 A.7 指出整表冻结连带锁住了高频曝光行上的“补偿方向”，得失相抵）。在 TinyLlama-1.1B（非共享）全参数 LR `1e-4` 韩语注入下，全量冻结输出头与输出层 `eps=1e-4` 几乎重合（`+0.1883` nats / `47.0%` vs `+0.1874` nats / `47.2%`，基准 `+0.3550` nats）。
- **主网格：8 个设置、160M–12B、无 replay、输出层 `eps=1e-4`**（`Table 5`）：

| 模型（Korean, 40M tok, replay-free） | tok/param | 基线遗忘 (nats) | 干预遗忘 (nats) | **遗忘降幅 (%)** | **残留遗忘 (%)** | 学习变化 (%) |
| :----------------------------------- | :-------: | :-------------: | :-------------: | :--------------: | :--------------: | :----------: |
| Pythia-160M（`3e-5`\*）              | `0.2469`  |     `1.448`     |     `0.388`     |      `73.2`      |      `26.8`      |    `+9.9`    |
| Pythia-410M                          | `0.0988`  |     `0.664`     |     `0.373`     |   **`43.8`**†    |    **`56.2`**    |   `+10.9`†   |
| Qwen2.5-0.5B（tied）                 | `0.0810`  |     `0.629`     |     `0.202`     |    **`67.9`**    |    **`32.1`**    |    `+5.4`    |
| TinyLlama-1.1B（untied）             | `0.0364`  |     `0.361`     |     `0.187`     |    **`48.1`**    |    **`51.9`**    |    `+0.4`    |
| Pythia-1.4B                          | `0.0284`  |     `0.473`     |     `0.261`     |    **`44.8`**    |    **`55.2`**    |    `+2.2`    |
| OLMo-2-1B（untied）                  | `0.0269`  |     `1.137`     |     `0.689`     |    **`39.4`**    |    **`60.6`**    |    `+1.8`    |
| Pythia-6.9B                          | `0.0058`  |     `0.109`     |     `0.044`     |    **`60.2`**    |    **`39.8`**    |    `+0.8`    |
| Pythia-12B                           | `0.0034`  |     `0.101`     |     `0.035`     |    **`65.3`**    |    **`34.7`**    |    `+1.1`    |

\* Pythia-160M 在峰值 LR `3e-4` 下全面崩塌（遗忘 `3.1` nats），故主表使用 `3e-5`。† Pythia-410M 存在双峰种子现象，扩至 6 种子后降幅为 `32.7%`、学习变化 `-7.0%`（落在 `18.9%` 种子极差内）。

即便在 160M token 扩展预算下（Pythia-6.9B 降幅升至 `62.3%`，Pythia-12B 升至 `84.1%`，`§5.2`），或代码域 400M token 下（Pythia-410M 降幅 `56.2%`），**依然有 `15.9%–60.6%` 的遗忘无法被输出层 `eps` 消除**。

#### 2. 与 replay、LoRA 及事后修复的交叉实验

- **与 `1%` replay 正交叠加（`Table 6`）**：在 Qwen2.5-0.5B/Korean（`lr=3e-5, 40M`）上，无干预遗忘 `0.1373` nats；单独 `1%` replay 降至 `0.0993`（去 `27.7%`）；单独输出 `eps=1e-4` 降至 `0.0418`（去 `69.5%`）；**两者合用降至 `0.0277`（去 `79.8%`），与独立性预测 `78.0%` 几乎一致，但仍余 `20.2%`**。在 OLMo-2-1B/Korean（`lr=1e-4, 60M`）上呈超加性（单独 replay `38.4%`、单独 `eps` `42.9%`、合用 **`74.4%`** vs 独立预测 `64.8%`，仍余 `25.6%`）。
- **释放输出头的 LoRA（`Table A17`）**：在 `r=16, lr=1e-3` 下，Qwen2.5-0.5B（tied）默认冻结输出头遗忘 `0.1210` nats；放开输出头暴涨 **`23×`** 至 `2.8204` nats；对放开的输出头施加 `eps=1e-4` 降回 `0.2517` nats（消除 **`91.1%`** 新增暴涨且学习率最高）。TinyLlama-1.1B（untied）呈现同样对比（`0.0623 → 1.0179` nats，暴涨 `16.3×`，`eps` 消除 **`92.4%`**）。不过在无 LoRA 适配器而高 10 倍 LR 下单冻输出头仍留 `5.1293` nats 且学习变负，说明低秩约束在高 LR 下承担了主体保护。
- **事后编辑几乎无效（`Table 7`）**：训练后再沿共享漂移方向做 $\alpha$-扫描去除，最好只能挽回 **`+0.7%`（OLMo）、`+2.5%`（Qwen）、`+4.6%`（Pythia-1.4B）** 的遗忘，因为未见词漂移与保护旧能力的残差补偿共享同一张量，事后切除会破坏补偿。
- **与 `eps` 等价的手段（`Table A8`, `Table A10`）**：`eps=1e-4`、计数冻结（$K=1{,}000$）、逐步门控在 5 个稳定模型上降幅差异仅 `1.2–5.7 pp`；将嵌入层 LR 乘以 `0.10`（降幅 `67.5%`）与 `eps=5e-5`（`66.7%`）落在同一帕累托前沿。
- **关闭 weight decay 无影响（`Table A7`）**：在 AdamW 下把 `wd=0.1` 改为 `0` 后，Qwen 降幅 `68.0%` vs `67.9%`，Pythia-410M 6 种子 `38.4%` vs `32.7%`（符号随种子翻转，属噪声），证实漂移非 decoupled weight decay 所致。
- **为何“只能缓解”——明确边界清单**：
    1. **残余主体遗忘**：高词表缺口下仍余 `32.1–60.6%`；低词表缺口（Alpaca）下输出 `eps` 仅去 `5.6–14.6%`，主体遗忘占绝对主导（`Table 4`, `Table A16`）。
    2. **高 LR 失效区**：Pythia-160M 在 `3e-4` 下 `eps=1e-4` 得到 **`-22.1%`**（反增遗忘）；全 Pythia 家族在 `1e-3` 下仅剩 **`1.6–8.8%`**（`Table A11`）。`eps` 不能替代学习率调参。
    3. **优化器依赖**：机理要求逐坐标自适应二阶矩缩放（Adam / AdamW），作者明确指出 Muon 等非逐坐标优化器不在适用范围内（`§6 Limitations`）。
    4. **能力评估范围**：`2610.09835` 主网格指标为交叉熵 loss（nats），其下游基准验证（`Appendix A.5`）是在较早的 `eps=1e-5` + math + `1%` replay 配置上测的（Pythia-6.9B 5 任务能力降幅从 `3.21` 压到 `0.52` 点，减少 `83.6%`），**并未在无 replay 高缺口 + 指令遵循合取指标（如 IFEval）上直接测量**。

### 3.2 其他输出头冻结、AdamW `eps` 与优化器遗忘差异文献

- **输出嵌入冻结与稀有词退化谱系**：Gao 等人[^gao-degen]（ICLR 2019）首次系统刻画语言生成模型中的**表征退化问题**（未见/稀有词输出向量被持续负梯度推入窄锥）。Yu 等人[^yu-rare]（ACL 2022）提出针对稀有词嵌入的自适应梯度门控，避免“稀有词拖垮全词表”。Gu 与 Feng[^gu-feng]（COLING 2020，`arXiv:2011.00678`）在神经机器翻译持续训练中报告冻结输出层可缓解遗忘。Kwok 等人[^kwok-asr]（Interspeech 2024，`arXiv:2407.03645`）在多语种 ASR 持续学习中采用未见 token 冻结。而函数空间理论（Hidekel 与 Raviv[^hidekel-lowrank]，ICML 2026 Workshop，`arXiv:2606.18024`）从 NTK 交叉任务核出发证明遗忘集中在低秩输出方向，与 `2610.09835` 将该低秩漂移具体定位到未见词输出行互补。
- **Adam vs SGD 在非平稳/持续学习中的差异**：Sahu、Sarkar、Hogan 与 Wells[^sahu-adapt]（2026，`arXiv:2605.04269`）给出非平稳随机优化下 Adam 与 SGD 的首个有限时间理论权衡，证明在分布漂移主导区，滞后的一阶矩与波动的二阶矩预条件器会放大追踪误差，除非调高 $\epsilon$ 以压低二阶矩波动。
- **耦合 weight decay 对静默输出头的致命伪影**：Sabri[^sabri-coupled]（2026，`arXiv:2612.24452`）发现 PyTorch 的 `Adam(weight_decay=λ)`（耦合衰减）与 `AdamW`（解耦衰减）在持续学习中差异惊人：耦合衰减会把接收零梯度的旧任务/未见输出行**按学习率（而非 $\lambda$）的速度推向零**！在冻结 ViT 实验中，仅该效应就使任务增量准确率从 `95.4%` 暴跌至 `17.0%`；在 20 任务 Split CIFAR-100 上耦合衰减比 AdamW 多掉 `-4.2`（ER）至 `-15.9`（LwF）点。作者建议持续学习统一使用解耦 AdamW，并对不活跃参数传 `None` 梯度。这解释了为何评估任何输出头冻结/稀疏干预时，必须确认使用的是解耦 `AdamW` 且检查 `grad=None` 与 `grad=0` 的区别。
- **跨优化器遗忘预测指标与 LoRA 对比**：Jin[^jin-kfac]（2026，`arXiv:2612.02912`）证明在同一任务与 LoRA 下切换优化器时，KL 散度与权重距离的跨优化器预测 $R^2 \le 0.11$，相等 KL 下形状不同的优化器遗忘相差 `20–80%`；唯一稳定跨优化器的是通用文本 K-FAC Fisher 范数。Chen 等人[^chen-mofo]（TMLR 2025，`arXiv:2407.20999`）提出 MoFO，仅更新每个参数块内动量幅值最大的坐标，在无 replay 下降低遗忘。Biderman 等人[^biderman-lora]（TMLR 2024，`arXiv:2405.09673`）验证 LoRA 学得少也忘得少；`2610.09835` `Table A17` 补上了关键归因——LoRA 的低遗忘中相当一部分来自默认冻结了 `lm_head`。
- **底层冻结的反例**：Zheng 等人[^zheng-spurious]（ICLR 2025，`arXiv:2501.13453`）提出的“伪遗忘”（spurious forgetting）强调早期掉点常是任务对齐偏移；但 `2610.09835` 对照实验（`Table A6`, `Table A18`）显示，在高词表缺口设定下冻结底层 6 个 block 反而同时损害遗忘（`-2.5%`）与学习（`-11.4%`），不能替代输出层干预。

## 四、与本仓实测的对照及正交判别实验建议

结合仓内已有实测（[IFEval 遗忘机制报告](../../../experiments/offline-fkl-warmup/2026-12-19-IFEval遗忘机制的文献、微观解剖、权重几何与理论分析.md)），三条假说在 `Qwen3-1.7B Inst`（共享词表，`71.9%` / `109,266` 个未见词）math-only 蒸馏场景下的位置已经清晰：

1. **为什么假说 1 在 `u160` 看似成立、在 `u1058` 失效**：仓内 `Off-RKL 1e-5` 在 `u160` 守住 `62.29%`（领先同配方 `Off-FKL` `+4.43 pp`），与 _Retaining by Doing_[^chen-retaining] 的多模态寻模保护一致；但跑满 `u1058` 后 `Off-RKL` 在 `u320` 伴随梯度方差尖刺跌至 `56.01%` 并最终汇合到 `60.07%`（vs `Off-FKL 61.00%`），恰恰对应 _Distillation Dynamics_[^piskorz-dynamics] 定理 C.2（RKL 无分布无关梯度界）与学习率主导律，以及 `lr=1e-6` 下全部方法稳守 `u0`（`69.87%`）±2 pp 的实证。
2. **为什么假说 2 不能靠“造词凑齐 151,936 词”解决**：仓内 94 道 IFEval `1→0` 遗忘题中 `90.4%` 正常停机，崩塌集中在引号包裹（`-34.15 pp`）、禁逗号（`-28.79 pp`）、全小写（`-23.08 pp`）、纯 JSON（`-11.76 pp`），且典型死法是合规正文后多出教师对话习惯 `"Note: ..."` 或 `"Let me know if..."`。这是**已见词分布/风格覆写 + `L27` 奇异框架旋转**叠加**未见词输出头漂移**的复合病理，单靠“把未见词见一遍”既达不到 `K=1,000` 的有效正梯度阈值，也触碰不到主体旋转与结尾风格约束。
3. **为什么假说 3 是当前性价比最高的单变量因果干预**：仓内 `u160/u320` 8 组现实 LR 轨迹上，未见词漂移 `emb_unseen_relL2` 是 IFEval 相关性第一的指标（$r=-0.9739$，$R^2=0.9484$）。同时 `Qwen3-1.7B` 为 `tie_word_embeddings=True`，按 `2610.09835` 的设计，对共享嵌入表单独设 `eps=1e-4` 即可因果拆解“未见词输出头放大”到底贡献了多少 pp 的 IFEval 掉分，以及多少 pp 仍归因于主体旋转与教师风格迁移。

建议向 Astra High 提交审查的正交最小判别矩阵（以 `Inst Off-FKL lr=1e-5` 为基准，除 IFEval/OOD3 均值外**强制汇报最差子基准与约束分类尾部**，避开 `2611.39202` 指出的均值遮蔽）：

| 实验臂                     | 与基准唯一差异                                                  | 判别目标                                                            |    对应假说    |
| :------------------------- | :-------------------------------------------------------------- | :------------------------------------------------------------------ | :------------: |
| **A1（基线）**             | 已有 `Off-FKL 1e-5`（`u160 / u1058`）                           | 参照锚点                                                            |       —        |
| **A2（输出 `eps`）**       | 仅共享 `embed_tokens / lm_head` 设 `eps=1e-4`（确认解耦 AdamW） | 因果分离未见词输出头漂移贡献；预期显著回升但仍低于 `u0`（`69.87%`） |   **假说 3**   |
| **A3（真实 replay）**      | 混入 `1%` 或 `5%` 多样化通用/指令流式语料（对照重复小池）       | 量化语义/格式 replay 对主体旋转与末尾风格溢出的增量修复             |   **假说 2**   |
| **A4（词表覆盖阴性对照）** | 构造含全部未见词各出现 1–5 次的合成低语义序列混入 NTP           | 直接证伪或限定“仅见过剩余词表”是否能产生接近 A2/A3 的收益           |   **假说 2**   |
| **A5（组合上限）**         | `eps=1e-4` + `1%` 多样 replay（对照 `2610.09835` `Table 6`）    | 检验两者在 IFEval 上是否呈加性/超加性互补及残余风格遗忘             | **假说 2 + 3** |
| **A6（锚定参照，可选）**   | `CFA` 式随机 token + 冻结 $\pi_0$ 参考分布锚定                  | 区分“无内容分布锚定”与“无内容 NTP 词表覆盖”                         |   **假说 2**   |

### 参考文献

[^shenfeld-razor]: Idan Shenfeld, Jyothish Pari, Pulkit Agrawal. RL's Razor: Why Online Reinforcement Learning Forgets Less. ICLR 2026 (`arXiv:2509.04259`). [arXiv](https://arxiv.org/abs/2509.04259)

[^chen-retaining]: Howard Chen, Noam Razin, Karthik Narasimhan, Danqi Chen. Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting. ICML 2026 (`arXiv:2510.18874`, v3 2026-06). [arXiv](https://arxiv.org/abs/2510.18874)

[^piskorz-dynamics]: Julianna Piskorz, Antonin Berthon, Mihaela van der Schaar. On-Policy or Off-Policy Learning? A Systematic Study of Distillation Dynamics. arXiv:2609.35259 (2026-09). [arXiv](https://arxiv.org/abs/2609.35259)

[^joshi-retention]: Nirmit Joshi, Nathan Srebro, Eran Malach. Tune for Retention, Not Just Gain: SFT Forgets Far Less than You Think. arXiv:2611.34579 (2026-11). [arXiv](https://arxiv.org/abs/2611.34579)

[^shenfeld-sdft]: Idan Shenfeld, Mehul Damani, Jonas Hübotter, Pulkit Agrawal. Self-Distillation Enables Continual Learning. ICML 2026 (`arXiv:2601.19897`). [arXiv](https://arxiv.org/abs/2601.19897)

[^kumar-cfa]: Ramnath Kumar, Jiong Zhang, Wei-Cheng Chang, Fei Wang, Hsiang-Fu Yu, Inderjit Dhillon, Cho-Jui Hsieh. CFA: Mitigating Forgetting in RL Post-Training with Content-Free Anchors. arXiv:2611.39202 (2026-11, v2 2026-12). [arXiv](https://arxiv.org/abs/2611.39202)

[^li-dphrl]: Long Li, Zhijian Zhou, Jiaran Hao, Jason Klein Liu, Yanting Miao, Wei Pang, Xiaoyu Tan, Wei Chu, Zhe Wang, Shirui Pan, Chao Qu, Yuan Qi. The Choice of Divergence: A Neglected Key to Mitigating Diversity Collapse in Reinforcement Learning with Verifiable Reward. arXiv:2509.07430 (2025-09, v4 2026-03). [arXiv](https://arxiv.org/abs/2509.07430)

[^uemura-overwriting]: Shinichi Uemura, Taiji Suzuki. Learning without Overwriting: A Theory of Self-Distillation and Supervised Fine-Tuning in Continual Reasoning. arXiv:2610.05200 (2026-10, v2 2026-11). [arXiv](https://arxiv.org/abs/2610.05200)

[^jin-heals]: Hangzhan Jin, Sitao Luan, Tianwei Ni, Sicheng Lyu, Guillaume Rabusseau, Reihaneh Rabbany, Doina Precup, Mohammad Hamdaqa. RL Fine-Tuning Heals OOD Forgetting in SFT. arXiv:2509.12235 (2025-09, v3 2026-05). [arXiv](https://arxiv.org/abs/2509.12235)

[^lin-sft]: Jiacheng Lin, Zhongruo Wang, Kun Qian, Tian Wang, Arvind Srinivasan, Hansi Zeng, Ruochen Jiao, Xie Zhou, Jiri Gesi, Dakuo Wang, Yufan Guo, Kai Zhong, Weiqi Zhang, Sujay Sanghavi, Changyou Chen, Hyokun Yun, Lihong Li. SFT Doesn't Always Hurt General Capabilities: Revisiting Domain-Specific Fine-Tuning in LLMs. ICLR 2026 (`arXiv:2509.20758`). [arXiv](https://arxiv.org/abs/2509.20758)

[^rofin-overtraining]: Mark Rofin, Aditya Varre, Nicolas Flammarion. (How) Learning Rates Regulate Catastrophic Overtraining. COLM 2026 (`arXiv:2604.13627`). [arXiv](https://arxiv.org/abs/2604.13627)

[^catalan-cliff]: Albert Catalán-Tatjer, Jonas Geiping. Learning-Forgetting Optimality in Supervised Finetuning: A Cliff Perspective. ICML 2026 / OpenReview. [OpenReview](https://openreview.net/forum?id=aWl2TIUjxP)

[^mukherjee-subnetworks]: Sagnik Mukherjee, Lifan Yuan, Dilek Hakkani-Tur, Hao Peng. Reinforcement Learning Finetunes Small Subnetworks in Large Language Models. NeurIPS 2025 (`arXiv:2505.11711`). [arXiv](https://arxiv.org/abs/2505.11711)

[^han-silence]: Jonghyun Han, Younghoon Song, Jongyoul Park. A Deafening Silence: Catastrophic Forgetting Lives in the Output Embeddings of Tokens the Data Never Speaks. arXiv:2610.09835 (2026-10). [arXiv](https://arxiv.org/abs/2610.09835)

[^bethune-scaling]: Louis Béthune, David Grangier, Dan Busbridge, Eleonora Gualdoni, Marco Cuturi, Pierre Ablin. Scaling Laws for Forgetting during Finetuning with Pretraining Data Injection. arXiv:2502.06042 (2025-02, v2 2025-05). [arXiv](https://arxiv.org/abs/2502.06042)

[^ibrahim-cpt]: Adam Ibrahim, Benjamin Thérien, Kshitij Gupta, Mats L. Richter, Quentin Anthony, Timothée Lesort, Eugene Belilovsky, Irina Rish. Simple and Scalable Strategies to Continually Pre-train Large Language Models. TMLR 2024 (`arXiv:2403.08763`). [arXiv](https://arxiv.org/abs/2403.08763)

[^marek-selfreplay]: Martin Marek, Dongkyu Cho, Shikai Qiu, Rumi Chunara, Pavel Izmailov, Andrew Gordon Wilson. Forgetting in Language Models: Capacity, Optimization, and Self-Generated Replay. arXiv:2605.26097 (2026-05). [arXiv](https://arxiv.org/abs/2605.26097)

[^chen-interference]: Hang Chen, Jiaying Zhu, Wenya Wang. Unifying and Beyond the Theory of Pervasive Capability Degradation in LLM Post-training SFT from Feature Interference. arXiv:2611.05003 (2026-11). [arXiv](https://arxiv.org/abs/2611.05003)

[^jin-kfac]: Zhiyong Jin. What Predicts Forgetting in LoRA Fine-Tuning Across Optimizers. arXiv:2612.02912 (2026-12). [arXiv](https://arxiv.org/abs/2612.02912)

[^sabri-coupled]: Motaz Sabri. Coupled Weight Decay Inflates Forgetting in Continual Learning. arXiv:2612.24452 (2026-12). [arXiv](https://arxiv.org/abs/2612.24452)

[^sahu-adapt]: Sharan Sahu, Abir Sarkar, Cameron J. Hogan, Martin T. Wells. Adapt or Forget: Provable Tradeoffs Between Adam and SGD in Nonstationary Optimization. arXiv:2605.04269 (2026-05). [arXiv](https://arxiv.org/abs/2605.04269)

[^chen-mofo]: Yupeng Chen, Senmiao Wang, Yushun Zhang, Zhihang Lin, Haozhe Zhang, Weijian Sun, Tian Ding, Ruoyu Sun. MoFO: Momentum-Filtered Optimizer for Mitigating Forgetting in LLM Fine-Tuning. TMLR 2025 (`arXiv:2407.20999`). [arXiv](https://arxiv.org/abs/2407.20999)

[^zheng-spurious]: Junhao Zheng, Xidi Cai, Shengjie Qiu, Qianli Ma. Spurious Forgetting in Continual Learning of Language Models. ICLR 2025 (`arXiv:2501.13453`). [arXiv](https://arxiv.org/abs/2501.13453)

[^gu-feng]: Shuhao Gu, Yang Feng. Investigating Catastrophic Forgetting During Continual Training for Neural Machine Translation. COLING 2020 (`arXiv:2011.00678`). [arXiv](https://arxiv.org/abs/2011.00678)

[^yu-rare]: Sangwon Yu, Jongyoon Song, Heeseung Kim, Seong-min Lee, Woo-Jong Ryu, Sungroh Yoon. Rare Tokens Degenerate All Tokens: Improving Neural Text Generation via Adaptive Gradient Gating for Rare Token Embeddings. ACL 2022. [ACL Anthology](https://aclanthology.org/2022.acl-long.3/)

[^gao-degen]: Jun Gao, Di He, Xu Tan, Tao Qin, Liwei Wang, Tie-Yan Liu. Representation Degeneration Problem in Training Natural Language Generation Models. ICLR 2019 (`arXiv:1907.12009`). [OpenReview](https://openreview.net/forum?id=SkEYojRqtm)

[^kwok-asr]: Chin Yuen Kwok, Jia Qi Yip, Eng Siong Chng. Continual Learning Optimizations for Auto-regressive Decoder of Multilingual ASR Systems. Interspeech 2024 (`arXiv:2407.03645`). [arXiv](https://arxiv.org/abs/2407.03645)

[^biderman-lora]: Dan Biderman, Jacob Portes, Jose Javier Gonzalez Ortiz, Mansheej Paul, Philip Greengard, Connor Jennings, Daniel King, Sam Havens, Vitaliy Chiley, Jonathan Frankle, Cody Blakeney, John P. Cunningham. LoRA Learns Less and Forgets Less. TMLR 2024 (`arXiv:2405.09673`). [arXiv](https://arxiv.org/abs/2405.09673)

[^hidekel-lowrank]: Ido Nitzan Hidekel, Dan Raviv. Catastrophic Forgetting is Low-Rank: A Function-Space Theory for Continual Adaptation. ICML 2026 Workshop (`arXiv:2606.18024`). [arXiv](https://arxiv.org/abs/2606.18024)
