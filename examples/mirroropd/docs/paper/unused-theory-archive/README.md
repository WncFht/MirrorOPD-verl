# MirrorOPD 未使用理论成果归档库

2026-12-18 · [论文总目录](../README.md) · [顶层选题与投稿蓝图](../2026-12-18-MirrorOPD顶层论文选题、数学问题抽象与投稿蓝图.md) · [纯 OPD 选题与文献边界](../2026-12-16-OPD论文选题、文献边界与判别实验.md) · [统一几何理论与证明](../theory/2026-12-17-后训练统一几何理论与证明.md) · [理论审计报告](../theory/2026-12-17-gpt-6.3-astra-xhigh审计报告.md)

本归档库系统收录截至 `2026-12-18` 在 MirrorOPD 项目中被降级、移出主线或暂未纳入核心投稿蓝图（见 [顶层选题与投稿蓝图](../2026-12-18-MirrorOPD顶层论文选题、数学问题抽象与投稿蓝图.md) 中的方案 A/B/C 与 [历史研究初稿 01–04](../README.md) 收敛后的三篇主线 Paper 1–3）的五大理论与机制模块。文档严格区分已证实的代数恒等式、局部近似推论、实证反例与尚未执行的因果检验，保留完整公式、核正后数值、止损线与重启验证清单。

---

## 一、未使用理论模块总览表

说明：当前仓库已将前期四篇分散初稿（[01](../archive/01-token-transfer/README.md) / [02](../archive/02-budget/README.md) / [03](../archive/03-momentum/README.md) / [04](../archive/04-retention/README.md)）与全仓实验收束为 [顶层选题与投稿蓝图](../2026-12-18-MirrorOPD顶层论文选题、数学问题抽象与投稿蓝图.md) 的三篇候选论文布局（Paper 1 对应方案 A 三层条件统一理论主线、Paper 2 对应方案 B 动力学与复用拆解、Paper 3 对应方案 C 离线预热与吸引域边界）。下表标明五大模块相对 Paper 1–3 的剥离边界与重启准入条件。

| 编号与模块名称                                              | 仓内主来源                                                                                                                                                                                                                                                                           | 核心公式摘要                                                                                                                                                                                                                                                                                          | 当前实验现状                                                                                                                                                       | 为何未纳入 Paper 1–3                                                                                                                                                                                                                                                               | 未来重启门槛                                                                                                                                            |
| :---------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **① 跨状态迁移上界与 G0–G4 Token 选择**                     | [01-token-transfer](../archive/01-token-transfer/README.md) · [统一理论 §3](../theory/2026-12-17-后训练统一几何理论与证明.md)                                                                                                                                                        | 跨题一阶改善 $\eta\langle\nabla L_H, M\bar u_B^d\rangle$、双门控目标 $\lambda_b=\sigma((\widehat V_{b,F}-\widehat V_{b,R})/\tau)$、定理 1(a) 泄漏上界 $r\Vert g_\nu\Vert_2 b(\gamma_\nu,\epsilon)+\frac{L_\nu r^2}{2}$、定理 1(b) 三谱带双界                                                          | 完成 `95,874` 位固定面板分析、Rock 掩码审计、`798` 对单步替换与 `6` 检查点删组；仅定理 1(a) 的 $\gamma_\nu$ 读数（`77.70%` vs `26.18%`）被方案 A 第一层吸收        | ① `TA-OPD / TISD / CD-OPD / MetaOPD / FUW` 等十余篇 token 重加权文献严重撞车；② G/角色/位置匹配置换对照全部跨零（如 `FKL u160: +.0005`），无法证明标签选中了跨题可学特征；③ 定理 1(b) 尚未在同时间窗测得中带初始能量与双风险同步平台                                               | 在严格隔离题号与同预算对照下，门控规则在独立测试题 Free-Gen 任务上稳定超越随机、初始 KL、候选覆盖与全局 FKL/RKL 混合（至少 `3` seed 排除零）            |
| **② 特征学习 Lazy/NTK vs Rich 与 SVD 框架微扰**             | [特征学习根因分析](../2026-12-13-OPD特征学习根因分析.md) · [RoPE 复核](../../infra/model-compatibility/2026-12-14-Qwen3探针的旋转位置编码复核.md) · [统一理论 引理 1 & §2.2](../theory/2026-12-17-后训练统一几何理论与证明.md)                                                       | 切线外推 $z_{\mathrm{lin}} = z_0 + \frac{z(\theta_0+h\Delta)-z(\theta_0-h\Delta)}{2h}$、SVD 微扰 $\delta u_i = \sum_{j\neq i}\frac{\sigma_i M_{ji}+\sigma_j M_{ij}}{\sigma_i^2-\sigma_j^2}u_j + \frac{1}{\sigma_i}(I-U_0U_0^\top)\Delta W v_i$                                                        | CPU 探针经 `2026-12-14` RoPE 复核改判；`Math12/H128` 16 组换谱/换框架与 `LR` 扫频 L27 读出已完成；`30` 个 YAML `8×H800` 队列仅 HQ dry-run 未提交                   | ① 保谱/旋转奇异基算法已被 `Pion`（NeurIPS 2026）与 `He & Cao` 撞车并移出主队列；② RoPE 更正撤回“全线性外推劣于 u0”及“教师库相干度上升”；③ 提高 LR 降 CKA 只产生特征漂移（L27 AUC `0.8331→0.7094`）；④ 朴素 Welch 界已被证对随机矩阵也成立                                          | 跑通等位移、等 token 的 `SFT / FKL / RKL / RLVR` 四臂训练因果对照，且证明特定中间层特征重组在消融/恢复后决定未见题任务收益                              |
| **③ 多阶段非交换 Lie 括号与局部主动伤害三分法**             | [统一理论 定理 2(a)–(b)](../theory/2026-12-17-后训练统一几何理论与证明.md) · [审计报告](../theory/2026-12-17-gpt-6.3-astra-xhigh审计报告.md) · [选题边界 §5.2](../2026-12-16-OPD论文选题、文献边界与判别实验.md)                                                                     | 对称反交换子 $S=\frac{1}{2}(A_\nu A_\mu+A_\mu A_\nu)$ 与 $\Gamma=-\lambda_{\min}(S)$、2D 判据 $\lvert\sin(2\phi)\rvert>\frac{4\kappa}{(\kappa-1)^2}$、Lie 括号 $st(DY X - DX Y) + O(st(\lvert s\rvert+\lvert t\rvert))$                                                                               | 仅完成单路径切回 `Qwen u480→T u560→S u640`（`0.2501→0.2579→0.2413`）及 `MiMo` 阶段链记录；固定多重集块序 `A×8→B×2` vs `B×2→A×8` 尚未开跑                           | ① 审计指出 $\phi\neq 0$ 与 $\kappa>3+2\sqrt{2}$ 仅证明极小点邻域存在负锥方向，不能推出实际轨迹落入负锥或平台；② 跨尺寸异源教师缺乏共享精确极小点 $\theta_T$；③ 真实 AdamW 含非自治动量状态 $(m_t,v_t)$ 且无对称换序实测                                                            | 冻结二阶矩并在固定缓存下完成对称换序（`A×8→B×2` vs `B×2→A×8`）与真实多阶段互换（`OPD↔RLVR`），实测符号方向与 BCH 理论预测一致                           |
| **④ 联合 ID/OOD 安全学习率区间与奇异 Fisher 塑性–保留前沿** | [统一理论 定理 3 & 命题 3.1](../theory/2026-12-17-后训练统一几何理论与证明.md) · [04-retention（异常提示）](../archive/04-retention/README.md) · [选题边界 §3.2](../2026-12-16-OPD论文选题、文献边界与判别实验.md)                                                                   | $\mathcal{I}_{\mathrm{ID,OOD}}=(0,\frac{2a_I}{c_I})\cap(0,\frac{a_O+\sqrt{a_O^2+2c_O\delta}}{c_O}]$、对齐下界 $\frac{2a_I}{c_I}\ge\frac{2\alpha_I}{L}\rho_{\mathrm{signal}}(D_Q,B)$、前沿 $\inf_{\lambda\ge 0,\xi>0}[\lambda\delta+\frac{\xi r^2}{2}+\frac{1}{2}g_I^\top(\lambda F_O+\xi I)^{-1}g_I]$ | 仅测得 `RKL 3e-6` `OOD3 +2.19 pp` 与 `lm_head eps=1e-4` 砍掉 `12.7×` 未见词位移；对应初稿 `archive/04-retention/README.md` 存在**文件覆盖异常**；解绑 4 臂对照未跑 | ① GNS/CBS 缩放已被 `McCandlish` 与 `Bansal` 覆盖，学习–遗忘基准已被 `OPDArena` 覆盖；② 单步二次模型中的 $a_O,c_O,F_O$ 尚未在多步训练中实测分离；③ 未见词行位移不能直接等价于 OOD 生成准确率遗忘                                                                                    | 补齐 `Untie + Freeze W_U` 4 臂（绑定 `1.7B` vs 未绑定 `8B`）并实测多步 $a_O, c_O, F_O$ 估计量，证明其能样本外预测 OOD3 退化阈值                         |
| **⑤ FSL 泛函缩放律与 3/4 参数幂律降级档案**                 | [泛函缩放与平台机理报告 §1, §2, §4.2–4.3, 附录 A.1](../../experiments/offline-fkl-warmup/2026-12-18-OPD与离线FKL的泛函缩放律、噪声地板与滞后崩塌深度分析报告.md) · [理论文献综述 §1](../../experiments/offline-fkl-warmup/2026-12-19-稳态缩放律与非稳态OPD动力学理论文献深度综述.md) | FSL 谱积分 $\frac{E_0}{a(2\lambda_{\max}t_u)^\alpha}\gamma(\alpha,2\lambda_{\max}t_u)$、三参数式 $c+(L_0-c)(1+\frac{u}{\tau})^{-\alpha}$、四参数式 $L_\infty+A(\eta u)^{-\alpha}+C\eta^\gamma$                                                                                                        | 已完成 `41` 组静态配对回测（3 参 MAE `0.00620`，公平 4 参 MAE `0.00596`）、`67.7K` 离线 2×2 对齐检验与 `cd98` WSD 退火探针                                         | ① 谱可积边界要求 $b>a+1 \implies \alpha>1$，但实证指数全落于 `0.147–0.30 < 1`；② 四参数自由噪声指数 $\gamma$ 对崩塌点与预算高度敏感（RKL `0.338→0.084` / `0.277`）；③ 预更新对齐非单调且 `cd98` 仅降 `11.1%`；④ 条件 KL 下降与自由生成质量脱钩（`Inst 1e-5` `0.1221` vs `39.17%`） | 仅保留作有限窗口经验预测基线；若要重启为物理缩放律，须直接测量真实模型的 Hessian/特征谱指数 $(a, b)$ 并用多档稳定 LR 在独立固定评估集上分离动态遗忘卷积 |

---

## 二、逐模块深度档案

### 模块 ①：跨状态迁移上界与 G0–G4 Token 选择

#### 1. 核心精确公式与定义

1. **全词表逐位置 logit 梯度（[01-token-transfer](../archive/01-token-transfer/README.md) §2）**：固定前缀 $h$，教师分布 $q$，学生分布 $p = \mathrm{softmax}(z)$，两向 KL 的 logit 梯度为：
   $$g_F = \nabla_z D_{\mathrm{KL}}(q\Vert p) = p - q, \qquad g_R = \nabla_z D_{\mathrm{KL}}(p\Vert q) = p\odot\big[\log(p/q) - D_{\mathrm{KL}}(p\Vert q)\mathbf{1}\big]$$
   当 $p_v \to 0$、$q_v > 0$ 且其余项有界时，$g_{R,v} \to 0$ 而 $g_{F,v} \to -q_v$。
2. **跨题一阶风险迁移与双门控候选目标（[01-token-transfer](../archive/01-token-transfer/README.md) §2, §4）**：记 $J_i = \partial z_i / \partial \theta$，$u_i^d = J_i^\top g_{d,i}$（$d\in\{F,R\}$）。在固定正半定预条件器 $M$ 下，以位置组 $B$ 更新一步后对异题组 $H$ 固定前缀风险的一阶改善为：
   $$L_H(\theta) - L_H(\theta - \eta M\bar u_B^d) = \eta\langle \nabla L_H, M\bar u_B^d\rangle + O(\eta^2\Vert M\bar u_B^d\Vert^2)$$
   基于净迁移估计 $\widehat V_{b,d}$ 的候选 token 选择与混合门控目标（均停止梯度）为：
   $$\mathcal{L} = \frac{1}{N}\sum_x \frac{\sum_t w_{xt}\big[(1-\lambda_{xt})L_{R,xt} + \lambda_{xt}L_{F,xt}\big]}{\sum_t w_{xt}}, \qquad \lambda_b = \sigma\!\big((\widehat V_{b,F} - \widehat V_{b,R})/\tau\big)$$
3. **G0–G4 与 D0–D3 二维位置分组定义（[01-token-transfer](../archive/01-token-transfer/README.md) §1）**：
    - 几何轴 `G`：双 KL 均低于 `0.1` 为 `G0`；余下位置若 $\max q \ge 0.85$，学生首选不同或给教师首选概率低于 `0.2` 为 `G1`，否则为 `G2`；余下位置若 `RKL ≥ 0.5` 且 `FKL < 0.5` 为 `G4`，其余为 `G3`。
    - 动态轴 `D`（阈值 `0.5` nat）：`D0`（起点低→当前低）、`D1`（高→低）、`D2`（高→高）、`D3`（低→高）。
4. **定理 1(a)：带泄漏的有限预算迁移上界（[统一几何理论 §3.1](../theory/2026-12-17-后训练统一几何理论与证明.md#transfer)）**：在假设 A2（留出风险 $R_\nu$ 在闭球 $B_r(\theta_c)$ 上具有 $L_\nu$-Lipschitz 梯度）下，定义留出梯度捕获率 $\gamma_\nu(\mathcal{U}) := \frac{\Vert P_{\mathcal{U}}g_\nu\Vert_2^2}{\Vert g_\nu\Vert_2^2} \in [0, 1]$（其中 $g_\nu := \nabla R_\nu(\theta_c) \neq 0$，$\mathcal{U}\subseteq\mathbb{R}^P$ 为独立确定的更新子空间）。若累计参数位移 $d = \theta - \theta_c$ 满足 $\Vert d\Vert_2 \le r$ 且子空间外泄漏受控于 $\Vert P_{\mathcal{U}^\perp}d\Vert_2 \le \epsilon r$（$\epsilon \in [0, 1]$），则严格成立：
   $$R_\nu(\theta_c) - R_\nu(\theta_c + d) \le r\Vert g_\nu\Vert_2\,b(\gamma_\nu, \epsilon) + \frac{L_\nu r^2}{2} \le r\Vert g_\nu\Vert_2\left(\sqrt{\gamma_\nu} + \epsilon\sqrt{1 - \gamma_\nu}\right) + \frac{L_\nu r^2}{2}$$
   其中紧支持函数系数为 $b(\gamma, \epsilon) = 1$（若 $\epsilon \ge \sqrt{1 - \gamma}$），否则 $b(\gamma, \epsilon) = \sqrt{\gamma(1 - \epsilon^2)} + \epsilon\sqrt{1 - \gamma}$。
5. **定理 1(b)：局部二次窗口内的三谱带双风险分离界（[统一几何理论 §3.2](../theory/2026-12-17-后训练统一几何理论与证明.md#bands)）**：令 $\tilde e(t) := M^{-1/2}(\theta(t) - \theta_T)$（$e_0 = \tilde e(0)$），在预条件梯度流 $\dot{\tilde e} = -A_\mu \tilde e$（$A_\mu, A_\nu \succeq 0$，不要求可交换）下，按 $A_\mu$ 的谱阈值 $0 \le \tau_1 < \tau_2$ 将 $\mathbb{R}^P$ 正交分解为慢带 $V_{\mathrm{slow}}$（$\lambda \le \tau_1$）、中间带 $V_{\mathrm{mid}}$（$\tau_1 < \lambda < \tau_2$）与快带 $V_{\mathrm{fast}}$（$\lambda \ge \tau_2$）。记 $\mathcal{L}_\mu(t) = \frac{1}{2}\Vert A_\mu^{1/2}\tilde e(t)\Vert_2^2$、$\mathcal{L}_\nu(t) = \frac{1}{2}\Vert A_\nu^{1/2}\tilde e(t)\Vert_2^2$，精确有：
   $$\left\lvert\sqrt{2\mathcal{L}_\nu(t)} - \big\Vert A_\nu^{1/2} P_{\mathrm{slow}} e_0\big\Vert_2\right\rvert \le E_\nu(t), \qquad \mathcal{L}_\mu(t) \le E_\mu(t)$$
   $$E_\nu(t) := \Vert A_\nu^{1/2}\Vert_2\Big(\tau_1 t\,\Vert P_{\mathrm{slow}} e_0\Vert_2 + \Vert P_{\mathrm{mid}} e_0\Vert_2 + e^{-\tau_2 t}\,\Vert P_{\mathrm{fast}} e_0\Vert_2\Big)$$
   $$E_\mu(t) := \frac{\tau_1}{2}\Vert P_{\mathrm{slow}} e_0\Vert_2^2 + \frac{\tau_2}{2}e^{-2\tau_1 t}\Vert P_{\mathrm{mid}} e_0\Vert_2^2 + \frac{\Vert A_\mu\Vert_2}{2}e^{-2\tau_2 t}\Vert P_{\mathrm{fast}} e_0\Vert_2^2$$

#### 2. 关键实证数字

- **残差集中度与 FKL 早期分化（[01-token-transfer](../archive/01-token-transfer/README.md)）**：`Qwen3-1.7B ← 4B-Instruct-2507` 固定 `current` 面板（`64` 题、`95,874` 位置）在 RKL `u960` 时，`D2` 占 `9.4%` 位置贡献 `74.7%` RKL，`G1` 占 `1.8%` 位置贡献 `30.7%` RKL，`G3` 占 `18.1%` 位置贡献 `55.2%` RKL 与 `70.3%` FKL；`G1×D2`（`1.58%` 位置 / `27.95%` RKL）与 `G3×D2`（`6.40%` 位置 / `39.46%` RKL）合计占 `7.98%` 位置与 `67.41%` RKL。FKL 训练在 `u16→u32` 有 `7,936` 个位置从 `G0` 流入 `G2`（逆向仅 `327` 个），`G2` 占比从起点 `10.54%` 跃升至 `u32` 的 `23.94%`（`u960` 为 `16.24%`），`u32` 时 `G2` 贡献从 `0.0625` 升至 `0.1909`，解释了平均 RKL 净增量的约 `93%`。
- **单位置可行 vs 共享头干涉（[01-token-transfer](../archive/01-token-transfer/README.md) §1）**：单位置局部干预仍可削减 `24%–50%` 误差，但共享 LM head 平均梯度的一阶预测会伤害 `28%–43%` 位置；`R1-Distill-Qwen-1.5B` 在 `u480` 时，Polaris 教师下 `G0` 为 `75.9%`，JustRL 下 `G0` 达 `100%`（双 KL 约 `0.0019`），证明固定阈值在近邻配对上饱和。
- **Rock-Freeze 审计与置换对照（[01-token-transfer](../archive/01-token-transfer/README.md) · [跨题梯度与位置跟踪](../archive/01-token-transfer/跨题梯度与位置跟踪.md) §4）**：公开 `100` 个 Rock ID 与本地 `348.6` 万位置前百 RKL 词表仅重合 `56` 个；按作者输入 ID 对齐在 `RKL u960` 屏蔽 `66.30%` 位置与 `66.23%` RKL（`G0–G4` 各组屏蔽比例均在 `62.50%–68.64%` 之间），相对按 `G` 匹配数量随机删组（预期去掉 `64.69%` RKL）仅多出 `1.54` 个百分点富集。在 `4,096` 长前缀输出头留一检验中，`D2` 减半相对按题目、`G`、角色、位置和基线 RKL 匹配置换的 8 个检查点区间**全部跨零**（例如 `FKL u160` 相对全量 `+.0237 [.0014, .0461]`，相对匹配置换仅 `+.0005 [-.0058, .0068]`）；Rock 掩码相对匹配置换在 `current` 8 个检查点也未排除零（`RKL u80` 为 `-.1002 [-.2208, .0204]`，`u960` 为 `+.0183 [-.0484, .0851]`）。
- **骨干删组与单步单词替换（[G0 到 G4 的梯度与续写](../archive/01-token-transfer/G0到G4的梯度与续写.md) §6–7）**：`32` 源题 / `64` 新题（`13,359` 源位置、主位移 $2\times 10^{-6}$）骨干删组干预显示，去掉 `G2` 在全部 `6` 个标准 `current` 检查点上均削弱跨题 KL 改善（`RKL u960` 差 `-0.00282 [-0.00502, -0.00062]`；`FKL u80 / u320` 少改善 `0.00175 / 0.00128`），说明同首选概率分歧仍有正向共享校准信号。`798` 对单词替换（RKL `399` + FKL `399`，`30` 题）中，教师首选总体分差为 RKL `-2.51 [-5.13, -0.25]` pp（严格自然结束 `-1.84 [-5.03, +0.83]`）、FKL `-0.57 [-3.04, +1.64]` pp（严格 `-0.04 [-3.34, +3.40]`），仅 `FKL G1` 呈正信号（救回 `9` 次、改错 `3` 次，`+13.49 [+2.29, +27.07]` pp），`FKL G3` 救回 `14` 次、改错 `23` 次（`-2.35 [-5.26, +0.34]` pp）。
- **定理 1(a) 唯一已入主线的实证桥梁（[统一几何理论 §3.1](../theory/2026-12-17-后训练统一几何理论与证明.md#transfer)）**：在 `warm128` 处，32 个训练小批张成子空间对 `Held64` 留出梯度的捕获率 $\gamma_\nu$ 在同源 `JustRL` 上达 `77.70%`（$\sqrt{\gamma_\nu}=0.881$），异源 `Polaris` 仅 `26.18%`（$\sqrt{\gamma_\nu}=0.512$），对应跨批净传播率从 `19.50%` 跌至 `0.96%`。

#### 3. 止损线

1. **文献撞车拥堵红线**：[纯 OPD 选题与文献边界 §6.1](../2026-12-16-OPD论文选题、文献边界与判别实验.md) 已将“Token 可教性与局部偏好错位 / 启发式 token 重加权”划入拥堵区（`Rock Tokens`、`TA-OPD`、`TISD`、`CD-OPD #1/#2`、`MetaOPD`、`FUW`、`Dr. OPD`、`TIP`、`cOPD` 等超过十篇同题预印本）。
2. **因果证据不足**：`G0–G4` / `D2` 标签在 `4,096` 面板上虽能预测原地未来残差（`D2` 相对 `D3` 到 `u960` 解除高损概率低 `11.66–16.01` pp），但匹配置换后无法提供超出现有几何特征的增量跨题净收益，尚未跑出任何带任务收益的门控训练实验；定理 1(b) 的中间谱带初始能量与双风险同窗边界亦未实测。

#### 4. 重启验证清单

- [ ] **离线匹配分叉验证**：从 `u80` 与 `u320` 同一检查点与优化器状态分叉，按前缀长度、教师熵、起始 KL、功能角色与题簇隔离分层抽样，在同主干位移下交叉对比 `FKL / RKL / TV / 删组 / 随机置换 / TA-OPD`。
- [ ] **独立题 Free-Gen 准入**：验证候选门控目标 $\mathcal{L}$（停梯度，仅用当步特征、禁用未来 `D2` 标签与测试答案）在严格多预算（`s8K / s24K / Shared-24K`）与至少 `3` 个训练种子上稳定优于随机掩码及匹配总 FKL 权重的全局 KL 插值基线。
- [ ] **定理 1(b) 三谱带检验**：在同一非线性时间窗内同步估计 $\Vert A_\nu^{1/2} P_{\mathrm{slow}}e_0\Vert_2$、$E_\nu(t)$ 与 $E_\mu(t)$，验证是否存在满足 $\sup_{t\in\mathcal{T}}E_\nu(t) < b_\nu$ 的双风险分离平台。

---

### 模块 ②：特征学习 Lazy/NTK vs Rich 与 SVD 框架微扰

#### 1. 核心精确公式与定义

1. **初始切线线性化与相对 logit 误差（[特征学习根因分析](../2026-12-13-OPD特征学习根因分析.md) §1）**：沿实际参数位移 $\Delta = \theta - \theta_0$ 做双侧有限差分（步长 $h \in \{0.01, 0.05\}$）：
   $$z_{\mathrm{lin}} = z_0 + \frac{z(\theta_0 + h\Delta) - z(\theta_0 - h\Delta)}{2h}$$
   并在词表去均值投影 $C = I - \mathbf{1}\mathbf{1}^\top / V$ 下对比相对误差 $\Vert C(z_t - z_{\mathrm{lin}})\Vert_F / \Vert C(z_t - z_0)\Vert_F$。
2. **硬 CE 与全词表 FKL 的条件矩恒等式（[特征学习根因分析](../2026-12-13-OPD特征学习根因分析.md) §2）**：固定前缀下教师分布为 $T$，若硬标签 $y \sim T$，则 $g_H = (p - T) + (T - e_y)$，条件均值与方差满足：
   $$\mathbb{E}_{y\sim T}[p - e_y] = p - T, \qquad \mathbb{E}_{y\sim T}\Vert J^\top(p - e_y)\Vert_2^2 = \Vert J^\top(p - T)\Vert_2^2 + \operatorname{tr}\big(J^\top F(T) J\big)$$
   其中 $F(T) = \operatorname{diag}(T) - TT^\top$。三类“中心化”属于不同算子：词表零和 $\mathbf{1}^\top g = 0$（CE/FKL/RKL 均恒满足）、同题多轨迹 GRPO 零和优势 $\sum_k A_k S_k = \sum_k A_k(S_k - \bar S_x)$、跨题 batch 去均值 $(I - \mathbf{1}\mathbf{1}^\top/n)G$。
3. **跨题相干度 $D_Q$ 与一步迁移（[特征学习根因分析](../2026-12-13-OPD特征学习根因分析.md) §2）**：每题主干梯度 $u_i = \sum_t w_{it} J_{it}^\top g_{it}$，总体相干度、去对角无偏估计与简单噪声尺度为：
   $$D_Q = \frac{\Vert\mathbb{E}[u]\Vert_2^2}{\mathbb{E}\Vert u\Vert_2^2}, \qquad \hat s = \frac{\sum_{i\neq j} u_i^\top u_j}{n(n-1)}, \qquad B_{\mathrm{noise}} = \frac{1}{D_Q} - 1$$
4. **引理 1：一阶 SVD 谱与奇异框架微扰（[统一几何理论 §2.1](../theory/2026-12-17-后训练统一几何理论与证明.md#svd)）**：设线性层权重 $W_0 = U_0\Sigma_0 V_0^\top \in \mathbb{R}^{m\times n}$（$m \ge n$）具有**互异正奇异值** $\sigma_1 > \dots > \sigma_n > 0$。对扰动 $W(\varepsilon) = W_0 + \varepsilon\Delta W$，记 $M_{ji} := u_j^\top \Delta W v_i$，一阶微扰为：
   $$\begin{aligned} \delta\sigma_i &= M_{ii} = u_i^\top\Delta W v_i, \\ \delta u_i &= \sum_{j\neq i}\frac{\sigma_i M_{ji} + \sigma_j M_{ij}}{\sigma_i^2 - \sigma_j^2}\,u_j + \frac{1}{\sigma_i}(I - U_0 U_0^\top)\Delta W v_i, \\ \delta v_i &= \sum_{j\neq i}\frac{\sigma_j M_{ji} + \sigma_i M_{ij}}{\sigma_i^2 - \sigma_j^2}\,v_j. \end{aligned}$$
   当更新主要落在 off-principal 非对角项（$M_{ii}$ 小而跨邻近谱隙项 $M_{ji}$ 显著）时，奇异值谱近稳定而奇异向量框架旋转主导参数变化。
5. **条件性表征假说（[统一几何理论 §2.2](../theory/2026-12-17-后训练统一几何理论与证明.md)）**：仅在等重要度、单位激活、高稀疏度与容量受限的理想叠加条件下，残差流呈近似等角紧框架（ETF-like）结构，且窄域强共现 SFT 可能引发特征坍缩与 Laguerre–Voronoi 边界翻转；真实预训练 Transformer 不满足均匀 ETF。

#### 2. 关键实证数字与 `2026-12-14` RoPE 复核更正提示

> [!WARNING]
> **2026-12-14 RoPE 基数复核更正提示**：[特征学习根因分析](../2026-12-13-OPD特征学习根因分析.md) 原文 CPU 探针使用旧版 Transformers（`4.51.1`），因 `Qwen3-1.7B` 导出配置将 `rope_theta=1000000` 写入 `rope_parameters.rope_theta` 而非顶层，加载时错误回退至默认 `rope_theta = 10000`。经 [Qwen3 探针的旋转位置编码复核](../../infra/model-compatibility/2026-12-14-Qwen3探针的旋转位置编码复核.md) 在同环境 FP32 显式加载正确基数后，**原报告中两组 RKL 的线性外推优劣结论与教师库上的相干度趋势必须撤回并改以下表修正值为准**。

- **线性外推与读出交换更正对照（`16` 题 × 前 `16` 个位置，步长 `h=0.01`，nat/token）**：

| 检查点                 | 到初始 KL（原值 → 更正） | 到线性近似 KL（原值 → 更正，`h=0.05`） | 五层 CKA（更正） | 换回初始输出头（更正） | 换回初始隐藏状态（更正） |
| :--------------------- | :----------------------: | :------------------------------------: | :--------------: | :--------------------: | :----------------------: |
| `RKL current u320`     |   `0.15822 → 0.07121`    |    `0.34809 → 0.06934`（`0.06943`）    |    `0.99375`     |       `0.00031`        |        `0.06839`         |
| `RKL S_0 4K u160`      |   `0.15435 → 0.06950`    |    `0.29284 → 0.04054`（`0.04068`）    |    `0.99415`     |       `0.00013`        |        `0.06694`         |
| `FKL current B64 u160` |   `0.29151 → 0.07527`    |    `2.82869 → 2.96829`（`2.83083`）    |    `0.99588`     |       `0.00042`        |        `0.07224`         |

更正后：`RKL current` 线性预测与直接用初始模型接近（`0.06934` vs `0.07121`），`RKL S_0` 线性预测优于初始模型（`0.04054` vs `0.06950`），`FKL` 长距离外推仍严重失效（`2.96829`），且高 CKA（`0.99588`）不能推出函数级线性化成立。

- **配对梯度探针更正（`32` 题 × `16` 位置，教师回答库）**：`RKL u320` 末层隐藏梯度跨题相干度从原报 `0.07071` 修正为 **`-0.00205`**（`u0` 为 `0.01899`），有效秩从 `5.63` 修正为 **`8.60`**；RMSNorm 软标签跨题投影从原报 `0.04200` 修正为 **`0.00788`**（`u0` 为 `0.02802`），原“教师库相干度上升”解释不再成立。
- **输出矩阵独立检查（与 RoPE 无关）**：`151,936` 词表去均值后 FP64 Gram 检验显示，初始学生中心化 $W_0$ 满列秩 `2,048/2,048`（条件数 `24.47`，`u960` 为 `24.51 / 24.90`），教师满列秩 `2,560`（条件数 `33.02`）；换回初始输出头 $W_0 h_t$ 仅造成 `0.18%–0.55%` 的 KL 差异。
- **Small Transformer 对照与 SVD 换谱实验（[特征学习根因分析](../2026-12-13-OPD特征学习根因分析.md) §3 · [跨模型结果](../../experiments/teacher-transfer/absorption/跨模型结果.md)）**：`32` 维因果 Transformer（`5` seeds、`301` 步）上，把外部 gate 访问从 `3.1%` 提高到 `25%` 与 `92%`，RKL heldout 准确率从 `48.7%` 升至 `100%`（FKL `52.2% → 85% → 90%`）；跨题 minibatch 梯度去均值令 heldout probe 保持 `1.000`，但联合 `gate×正确率` 暴跌至 `4.8%`（`0.048`），证明不能直接删去跨题均值。在 `Math12 / H128` 16 组条件七类投影矩阵上，换回初始奇异值谱 $\Sigma_0$ 几乎 `100%` 恢复拟合，而换回初始奇异框架 $(U_0, V_0)$ 使结果退回初始 `91.4%–99.3%`。
- **L27 线性可读出性反证（[纯 OPD 选题与文献边界 §2.2](../2026-12-16-OPD论文选题、文献边界与判别实验.md)）**：将 FKL LR 从 `1e-6` 推至 `1e-4`，激活 CKA 从 `0.9952` 降至 `0.9014`、MPA 从 `7.36°` 扩至 `23.19°`，Math5 反跌 `49.16% → 37.59%`、OOD3 跌 `40.82% → 20.88%`，且全部训练模型（除 `FKL 1e-6` 持平外）的 L27 题内线性读出 AUC 低于初始 `S0`（`0.8331 → 0.7094–0.7775`）。`30` 个 YAML `8×H800` 矩阵仅完成 HQ dry-run，**未实际提交**。

#### 3. 止损线

1. **保谱/旋转奇异基撞车**：`Pion`（NeurIPS 2026, `arXiv:2605.12492`）已精确提出正交等价保谱优化并在 Qwen3-1.7B RLVR 超越 AdamW/Muon，`He & Cao`（`arXiv:2509.17866`）与 `Zhu et al.`（`arXiv:2511.08567`）已覆盖奇异框架旋转与 off-principal 三门控。
2. **指标不可混淆**：不能用 `CKA > 0.99` 等价 NTK/lazy 区（`FKL u160` 已有反例），也不能把朴素 Welch 界接近度（`Borobia et al. 2605.01192` 已证对随机矩阵同样成立）当作 ETF 特征干涉证据。

#### 4. 重启验证清单

- [ ] **同位移四臂特征因果矩阵**：选择关键对比组（如 `SFT / FKL / RKL / RLVR` 或 `30` 队列中的最小高判别子集），在严格等 token 预算、等主干位移 $\Vert\Delta\theta_{\mathrm{bb}}\Vert$ 下并行评测 `Math5 / OOD3`、逐层 CKA、L27/中间层未见题线性 probe、冻结 `h_0` 重训 head 对照与固定初始 Jacobian 线性化模型。
- [ ] **因果恢复检验**：对宣称“学到新特征”的检查点，执行中间层特征子空间消融/重置，确认恢复旧特征后对应未见题任务增益同步消失，而非仅表面格式或读出头重加权。
- [ ] **加载校验前置**：任何后续 CPU/GPU 探针脚本均须显式校验 `rope_theta` 顶层与 `rope_parameters` 键一致性及逐频率逆频 $\theta^{-2j/d}$，防止再现 `2026-12-14` 类加载失真。

---

### 模块 ③：多阶段非交换 Lie 括号与局部主动伤害三分法

#### 1. 核心精确公式与定义

1. **定理 2(a)：非线性精确 KL 的局部二阶伤害强度与三分法（[统一几何理论 §4.1](../theory/2026-12-17-后训练统一几何理论与证明.md#harm)）**：在假设 A1 与 A3 下，设 $\mathcal{L}_\mu, \mathcal{L}_\nu$ 为共享唯一教师匹配极小点 $\theta_T$ 的精确 RKL/FKL 风险，预条件矩阵 $M = M^\top \succ 0$，匹配点预条件 Hessian $A_\mu := M^{1/2} H_\mu(\theta_T) M^{1/2} \succ 0$、$A_\nu := M^{1/2} H_\nu(\theta_T) M^{1/2} \succ 0$。令 $\theta = \theta_T + M^{1/2} x$，定义跨风险内积与有符号二阶最大伤害率：
   $$C(x) := \big\langle\nabla\mathcal{L}_\nu(\theta_T + M^{1/2} x),\, M\nabla\mathcal{L}_\mu(\theta_T + M^{1/2} x)\big\rangle, \qquad \Gamma := \limsup_{r\downarrow 0}\sup_{\Vert x\Vert_2 = r}\frac{-C(x)}{r^2}$$
   记对称反交换子 $S := \frac{1}{2}(A_\nu A_\mu + A_\mu A_\nu)$，则精确成立：
   $$\Gamma = -\lambda_{\min}(S), \qquad \Gamma > 0 \;\Longleftrightarrow\; \lambda_{\min}(S) < 0$$
   局部主动伤害严格满足三分法：
    - **$\lambda_{\min}(S) < 0$**：$\theta_T$ 的任意充分小邻域内均存在二阶强度非零的主动伤害方向；
    - **$\lambda_{\min}(S) > 0$**（当 $A_\mu A_\nu = A_\nu A_\mu$ 时恒成立）：存在充分小邻域使 $C(x) > 0$ 处处成立（但远离 $\theta_T$ 仍可发生全局非线性伤害，如 $L_\mu(x) = \log\cosh x, L_\nu(x) = \log\cosh(xe^{-x})$ 在 $x > 1$ 时 $L_\mu' L_\nu' < 0$）；
    - **$\lambda_{\min}(S) = 0$（奇异边界）**：二阶信息不足以判定——在完全相同的 $M=I_2, k=1+\sqrt{2}, \kappa=3+2\sqrt{2}, A=\operatorname{diag}(\kappa,1), B=R_{\pi/4}AR_{\pi/4}^\top$（零特征向量 $u = \frac{1}{\sqrt{1+k^2}}(1,-k)^\top$）下，既可构造三阶主动伤害精确 KL 模型 $C(tu) = -\kappa(1+\frac{1}{\sqrt{2}})t^3 + O(t^4) < 0$，也可构造严格无伤害精确 KL 模型 $L_D(x) = \frac{1}{2}x^\top D x$（$C(x) = x^\top S x \ge 0$）。
2. **二维等谱旋转精确判据与有限时间二次伤害（[统一几何理论 §4.1](../theory/2026-12-17-后训练统一几何理论与证明.md#harm)）**：在 $A_\mu, A_\nu$ 的二维不变子空间 $E$ 上，若 $A_\mu|_E = \operatorname{diag}(\lambda_1,\lambda_2)$（$\kappa = \lambda_1/\lambda_2 > 1$）且 $A_\nu|_E = R_\phi(A_\mu|_E)R_\phi^\top$（$\phi \in [0, \pi/2]$），则：
   $$\det(S|_E) = \lambda_1^2\lambda_2^2 - \frac{1}{16}(\lambda_1 - \lambda_2)^4\sin^2(2\phi), \qquad \lambda_{\min}(S|_E) < 0 \;\Longleftrightarrow\; \lvert\sin(2\phi)\rvert > \frac{4\kappa}{(\kappa - 1)^2}$$
   （必要条件为 $\kappa > 3 + 2\sqrt{2} \approx 5.8284$）。在精确二次流下，从 $x_0$ 出发经有限时间 $t$ 后发生留出伤害的精确判据为：
   $$x_0^\top\big[e^{-tA_\mu} A_\nu e^{-tA_\mu} - A_\nu\big]x_0 > 0$$
3. **定理 2(b)：反对称 Lie 括号与多阶段训练顺序非交换性（[统一几何理论 §4.2](../theory/2026-12-17-后训练统一几何理论与证明.md#order)）**：设两阶段自治向量场 $X(\theta), Y(\theta) \in C^2$ 且混合偏导局部 Lipschitz，局部流为 $\Phi_X^s, \Phi_Y^t$，评测函数 $J \in C^2$，则交换两阶段顺序引起的参数终点差与任务收益差满足：
   $$\Phi_Y^t\circ\Phi_X^s(\theta) - \Phi_X^s\circ\Phi_Y^t(\theta) = st\big(DY(\theta)\,X(\theta) - DX(\theta)\,Y(\theta)\big) + O\big(st(\lvert s\rvert + \lvert t\rvert)\big)$$
   $$\Delta J_{\mathrm{order}} := J\big(\Phi_Y^t\circ\Phi_X^s(\theta)\big) - J\big(\Phi_X^s\circ\Phi_Y^t(\theta)\big) = st\,\nabla J(\theta)^\top\big(DY(\theta)\,X(\theta) - DX(\theta)\,Y(\theta)\big) + O\big(st(\lvert s\rvert + \lvert t\rvert)\big)$$
   在二次流 $X(\theta) = -A\theta, Y(\theta) = -B\theta$ 下退化为 BCH 首项 $e^{-tB}e^{-sA} - e^{-sA}e^{-tB} = st(BA - AB) + O(st(\lvert s\rvert + \lvert t\rvert))$。
4. **固定多重集块序非交换复用公式（[选题边界 §5.2](../2026-12-16-OPD论文选题、文献边界与判别实验.md)）**：二次模型（收缩率 $a$、每批最优偏移方差 $\sigma^2$、起始共同误差二阶矩 $P_0$、正曲率 $h$）中，$n$ 批各用 $r$ 次的期望风险降幅为：
   $$G_r = \frac{h}{2}\left(1 - a^{2nr}\right)\left(P_0 - \sigma^2\frac{1 - a^r}{1 + a^r}\right)$$
   当固定新批数、总更新数、数据多重集与每题曝光次数且每批连续用完时，先长后短（`A×8 → B×2`）在所有排列中严格优于先短后长（`B×2 → A×8`）。

#### 2. 关键实证数字

- **切回恢复仅作单路径观测（[统一几何理论 §4.1](../theory/2026-12-17-后训练统一几何理论与证明.md#harm)）**：`Qwen u480 → T u560 → S u640` 在 `initial` 面板上的 RKL 为 `0.2501 → 0.2579 → 0.2413`（对照基线 `0.2407`），展示的是部分风险恢复与终点接近，不能证明参数精确可逆或阶段次序可交换。
- **MiMo 阶段分化数值口径核正（[统一几何理论 §7.1](../theory/2026-12-17-后训练统一几何理论与证明.md)）**：四项难题（AMC23+AIME24/25/26, $n=16$）上，`E71 (Base ← SFT+RL)` 单答 `7.45% → 56.78%`（`+49.34 pp`，CI `[43.55, 55.13]`），`pass@16` `51.67% → 80.21%`（`+28.54 pp`，CI `[20.42, 36.67]`）；`E93 (SFT ← SFT+RL)` 单答 `60.57% → 68.31%`（`+7.73 pp`，CI `[5.35, 10.20]`），`pass@16` `88.33% → 86.88%`（`-1.46 pp`，CI `[-5.42, 2.50]`）。同一 direct-RL 教师下 `E91 / E72` 终点 RKL 比 `93.59×`（`0.261616` vs `0.002795`）对应初始即差 `5.9×`（`0.3810` vs `0.0647`），不能直接解释为单因子主动伤害。
- **动量清除拟合–迁移悖论（[选题边界 §5.2](../2026-12-16-OPD论文选题、文献边界与判别实验.md)）**：`u80–160` 清空一阶矩使前 3 步当前批改善放大 `3.8×`、15 步多降 `63%`，但留出 `I/T` 整轮净降从 `0.00507 / 0.00741` 减至 `0.00423 / 0.00606`（尚未按等效步长 $\eta/(1-\beta_1)$ 严格对齐冻结二阶矩重跑）。

#### 3. 止损线

1. **审计否决过度因果推论**：[理论审计报告](../theory/2026-12-17-gpt-6.3-astra-xhigh审计报告.md) 明确指出，$\phi \neq 0$ 与 $\kappa > 5.8284$ 只证明共享极小点 $\theta_T$ 附近存在瞬时反内积方向，既不保证非共享极小点（异源外师）下仍可套用，也不保证实际训练轨迹落入负锥或形成正高度平台。
2. **缺乏真实控制实验**：当前 Paper 1–3 主线聚焦于单阶段在线 `reuse` 动力学与静态/动态留出分离，均未执行对称换序（`OPD → RLVR` vs `RLVR → OPD` 或 `A×8 → B×2` vs `B×2 → A×8`）实跑。

#### 4. 重启验证清单

- [ ] **对称块序配对实验**：在固定缓存、冻结 AdamW 二阶矩 $v_t$ 条件下，跑通 `A×8 → B×2` 与 `B×2 → A×8` 双向对称配对（先测无动量冻结预条件，再测真实 AdamW 匹配等效步长 $\eta/(1-\beta_1)$），核对终点参数与留出风险排序。
- [ ] **两阶段 Lie 括号方向探针**：在共同母点 $\theta_0$ 上分别计算 `OPD` 与 `RLVR`（或 `SFT`）向量场的有限差分 Jacobian 作用 $DY(\theta_0)X(\theta_0) - DX(\theta_0)Y(\theta_0)$，预测 `OPD→RLVR` 与 `RLVR→OPD` 终点差符号并与实际短程互换训练对照。
- [ ] **非共享极小点扩展**：将定理 2(a) 从共享极小点 $\theta_T$ 推广至非零驻点错位 $\theta_\mu^* \neq \theta_\nu^*$ 情形，加入一阶错位项后再作定量预测。

---

### 模块 ④：联合 ID/OOD 安全学习率区间与奇异 Fisher 塑性–保留前沿

#### 1. 核心精确公式与定义

1. **单步二次系数（[统一几何理论 §5.1](../theory/2026-12-17-后训练统一几何理论与证明.md#rate)）**：随机更新 $\Delta\theta = -\eta U$（满足假设 A4 $\mathbb{E}[\Vert U\Vert_2^2] < \infty$）下，记 ID 风险 $R_I$、OOD 风险 $R_O$ 与任务代理 $J_{\mathrm{task}}$ 的系数：
   $$a_I := \nabla R_I^\top \mathbb{E}[U], \quad c_I := \mathbb{E}[U^\top H_I U], \quad a_O := \nabla R_O^\top \mathbb{E}[U], \quad c_O := \mathbb{E}[U^\top H_O U], \quad b_T := -\nabla J_{\mathrm{task}}^\top \mathbb{E}[U], \quad k_T := \mathbb{E}[U^\top \nabla^2 J_{\mathrm{task}} U]$$
   单步期望 ID 降幅、OOD 增量与任务收益增量为：
   $$G_I(\eta) = \eta a_I - \frac{\eta^2}{2}c_I, \qquad D_O(\eta) = -\eta a_O + \frac{\eta^2}{2}c_O, \qquad G_T(\eta) = \eta b_T + \frac{\eta^2}{2}k_T$$
2. **定理 3：联合可行学习率区间与跨状态对齐修正下界（[统一几何理论 §5.1](../theory/2026-12-17-后训练统一几何理论与证明.md#rate)）**：
    - 若 $a_I > 0, c_I > 0, c_O > 0$，要求 $G_I(\eta) > 0$、$D_O(\eta) \le \delta$（$\delta \ge 0$）且 $G_T(\eta) > 0$，则精确联合可行区间为：
      $$\mathcal{I}_{\mathrm{ID,OOD}} = \left(0, \frac{2a_I}{c_I}\right) \cap \left(0, \frac{a_O + \sqrt{a_O^2 + 2c_O\delta}}{c_O}\right], \qquad \mathcal{I}_{\mathrm{joint}} = \mathcal{I}_{\mathrm{ID,OOD}} \cap \left\{\eta > 0 : b_T + \frac{\eta}{2}k_T > 0\right\}$$
      当 $\delta = 0$ 且 $a_O \le 0$ 时 $\mathcal{I}_{\mathrm{ID,OOD}} = \varnothing$；当 $a_O > 0, c_O > 0$ 时，$0 < \eta < 2a_O / c_O$ 给出相对起点的 OOD 改善（允许先升后降非单调性）。
    - 设 $M_\epsilon = M_\epsilon^\top \succ 0$ 固定且与当前批独立同分布梯度 $g_i$ 无关，$U = M_\epsilon \bar g_B$，$m := \mathbb{E}[g_i] \neq 0$，$S_M := m^\top M_\epsilon m$，$T_M := \mathbb{E}[g_i^\top M_\epsilon g_i]$，批内相干度 $D_Q(M_\epsilon) := S_M / T_M$，跨状态对齐系数 $\alpha_I := \frac{\nabla R_I^\top M_\epsilon m}{S_M}$。若 $H_I \preceq L M_\epsilon^{-1}$、$c_I > 0$ 且 $\alpha_I > 0$，则：
      $$\frac{2a_I}{c_I} \ge \frac{2\alpha_I}{L}\,\rho_{\mathrm{signal}}\big(D_Q(M_\epsilon), B\big), \qquad \rho_{\mathrm{signal}}(D_Q, B) := \frac{B D_Q}{1 + (B-1)D_Q}$$
3. **命题 3.1：奇异 OOD Fisher 与欧氏预算下的精确塑性–保留前沿（[统一几何理论 §5.1.1](../theory/2026-12-17-后训练统一几何理论与证明.md#frontier)）**：对确定性位移 $d \in \mathbb{R}^P$，施加 $\frac{1}{2}d^\top F_O d \le \delta$（$F_O \succeq 0$ 允许秩亏；若 OOD 梯度非零应保留 $\nabla R_O^\top d + \frac{1}{2}d^\top H_O d \le \delta$）与欧氏信赖域 $\Vert d\Vert_2 \le r$，将 $g_I = -\nabla R_I(\theta_c)$ 正交分解至 $\operatorname{range}(F_O)\oplus\ker(F_O)$ 为 $g_I = g_\parallel + g_\perp$，当 $r, \delta > 0$ 时最大一阶 ID 收益 $V := \max_{\frac{1}{2}d^\top F_O d \le \delta,\,\Vert d\Vert_2 \le r} g_I^\top d$ 满足：
   $$V = \max_{\substack{v\in\operatorname{range}(F_O)\\ v^\top F_O v\le 2\delta,\;\Vert v\Vert_2\le r}}\left[g_\parallel^\top v + \Vert g_\perp\Vert_2\sqrt{r^2 - \Vert v\Vert_2^2}\right] = \inf_{\lambda\ge 0,\;\xi > 0}\left[\lambda\delta + \frac{\xi r^2}{2} + \frac{1}{2}g_I^\top(\lambda F_O + \xi I)^{-1}g_I\right] \le \sqrt{2\delta\,g_I^\top F_O^+ g_I} + r\Vert g_\perp\Vert_2$$

#### 2. 关键实证数字与 `archive/04-retention/README.md` 文件覆盖异常提示

> [!CAUTION]
> **仓内文件覆盖异常提示**：根据 [论文总目录](../README.md) 与 [多预算评测复核](../cap-audit/README.md) 的索引引用，[archive/04-retention/README.md](../archive/04-retention/README.md) 原定位为**第四篇研究初稿《保留域外能力的后训练前沿》（跨模型与保留边界）**。经核对硬盘文件，该路径当前内容（`301` 行、`49,464` 字节）已被**意外覆盖**为一份 [后训练与 OPD 理论机制文献全景清单](../theory/2026-12-17-后训练与OPD理论机制文献全景清单.md) 的副本，且该目录此前未入 Git 追踪（`git log` 无历史提交），导致第四篇初稿原有正文缺失。未来重启保留前沿方向时须先从早期日志或外部存档恢复该稿，切勿将当前 `archive/04-retention/README.md` 误认为保留前沿实验报告。

- **OOD3 非单调性与一阶项 $a_O$（[统一几何理论 §5.2](../theory/2026-12-17-后训练统一几何理论与证明.md)）**：`RKL 3e-6` 在 `u160` 时 `OOD3` 较 `1e-6` 高 `+2.19 pp`，直到 `1e-5 / 2e-5` 才崩塌，与 $a_O > 0$ 时二次模型允许的区间内先改善后恶化相容；高 LR 下 `FKL u160` 从 `1e-6` 升至 `1e-4`，`OOD3` 原分从 `40.82` 跌至 `20.88`（严格原生从 `38.67` 跌至 `14.02`，共同 `8K` 从 `34.94` 跌至 `11.75`）。
- **未见词漂移与输出端 $\epsilon=10^{-4}$ 干预（[统一几何理论 §5.2](../theory/2026-12-17-后训练统一几何理论与证明.md) · [选题边界 §3.2](../2026-12-16-OPD论文选题、文献边界与判别实验.md)）**：`Qwen3-1.7B` `151,936` 词表中，`2,105` 万生成 token 扫描有 `141,412` 词（`93.1%`）未在回答中出现；`96` 题 `192` 步短探针中单次回答仅覆盖 `1.04%` 词表（`98.96%` 未见），未见行 $\sqrt{\hat v_t}$ 中位数仅 `2.31×10^{-11}` $\ll \epsilon = 10^{-8}$，吞噬 `embed/lm_head` 位移能量的 `47.5%–65.2%`（FKL 灌入 `embed/lm_head` 能量占比 `6.74%–10.52%`，约为 RKL `3.87%–4.87%` 的 `2` 倍；Muon 亦因辅助 AdamW 保留 `47.7%–49.0%` 未见词漂移）。将 `lm_head` 的 $\epsilon$ 升至 `1e-4` 后，`192u` 未见行位移下降 `12.7×`（`0.04870 → 0.00383`），`dt_emb` 总位移下降 `7.7×`（`0.06944 → 0.00901`），骨干位移（`1.05824` vs `1.05881`）与留出 RKL（`0.33980` vs `0.34058`）基本无损。
- **大批量近零相干度的误差放大（[统一几何理论 §5.2](../theory/2026-12-17-后训练统一几何理论与证明.md)）**：`JustRL u0`（$D_Q = 0.2571$，$B=256$）对应 $\rho_{\mathrm{signal}} = 98.88\%$；`Qwen u320` 的有限样本去对角估计 $\widehat D_Q = 0.00067$（95% CI `[-0.00013, 0.00146]`），因 $\rho_{\mathrm{signal}}'(0) = B = 256$，截断到 `[0,1]` 变换后放大为 $\widehat\rho \approx 14.65\%$（CI `[0, 27.24%]`）。

#### 3. 止损线

1. **文献重合与指标混淆**：单风险 GNS 学习率缩放已被 `McCandlish et al.`（`1812.06162`）与 `Bansal et al.`（`2612.07110` Theorem 1）覆盖；三范式学习–遗忘评测已被 `OPDArena`（`2610.25651`）与 `Piskorz et al.`（`2609.35259`）覆盖；输出嵌入 $\epsilon=10^{-4}$ 在 CPT/SFT 上的减遗忘效果已被 `Han et al.`（`2610.09835`）发表。
2. **实证缺口**：尚未把未见词输出行漂移直接因果连接到 OOD3/通用文本准确率下降；[选题边界 §3.2](../2026-12-16-OPD论文选题、文献边界与判别实验.md) 规划的 `48` 小时 `Untie + Freeze W_U` 4 臂实验尚未运行；且 `archive/04-retention/README.md` 覆盖事故导致该线文档中断。

#### 4. 重启验证清单

- [ ] **解绑与冻结 `lm_head` 四臂对照**：在绑定模型 `Qwen3-1.7B` 与非绑定对照模型（如 `Qwen3-8B`）上运行 `Tied Baseline`、`Tied Freeze`、`Untie + Freeze W_U`（训练前克隆 $W_U \leftarrow W_E.\mathrm{clone}()$）与 `Untie + W_U eps=1e-4`，在 `FKL lr=1e-5`（强 OOD3 退化基线 `-6.11 pp`）下对比 `Math5 / OOD3 / ECE / EOS`。
- [ ] **实测联合区间系数与奇异前沿**：在至少三个 LR 档位与两个检查点上实测 $(a_I, c_I, a_O, c_O)$ 与通用文本 K-FAC / 奇异 Fisher 子空间投影 $g_I^\top (\lambda F_O + \xi I)^{-1} g_I$，验证定理 3 与命题 3.1 能否样本外预测 OOD3 拐点。
- [ ] **恢复或重建 `04-retention` 文档**：找回原初稿或基于 `MiMo / OLMo / Qwen` 全量 OOD 评测重构独立文档，消除路径索引错位。

---

### 模块 ⑤：FSL 泛函缩放律与 3/4 参数幂律降级档案

#### 1. 核心精确公式与定义

1. **命题 1 / 附录 A.1：FSL 谱积分推导（[泛函缩放与平台机理报告 §1, 附录 A.1](../../experiments/offline-fkl-warmup/2026-12-18-OPD与离线FKL的泛函缩放律、噪声地板与滞后崩塌深度分析报告.md)）**：考虑静态、无噪声、欧氏连续时间梯度流 $\dot\theta(t) = -\nabla_\theta\mathcal{L}(\theta)$ 在二次势 $\mathcal{L}(\theta) = L_\infty + \frac{1}{2}(\theta-\theta_*)^\top H(\theta-\theta_*)$ 上的演化（$H = \sum_{k=1}^\infty \lambda_k v_k v_k^\top \succ 0$，初始模态投影 $c_k = v_k^\top(\theta_0 - \theta_*)$）。在幂律谱假设 $\lambda_k = \lambda_{\max} k^{-a}$（$a > 1$）与初始模态能量 $E_k := \frac{1}{2}\lambda_k c_k^2 = E_0 k^{-b}$（$b > 1$）下，令内禀时间 $t_u := \sum_{i=1}^u \eta_i$、有效衰减指数 $\alpha := \frac{b - 1}{a} > 0$，信号超额损失的连续近似为：
   $$\Delta_{\mathrm{sig}}(t_u) = \sum_{k=1}^\infty \frac{1}{2}\lambda_k e_k(u)^2 \approx E_0 \int_1^\infty k^{-b}\,\exp\!\big(-2\lambda_{\max} k^{-a} t_u\big)\,dk = \frac{E_0}{a\,(2\lambda_{\max} t_u)^\alpha}\,\gamma\!\big(\alpha,\; 2\lambda_{\max} t_u\big)$$
   其中初值 $\Delta_{\mathrm{sig}}(0) = E_0\zeta(b)$（积分极限为 $\frac{E_0}{b-1}$），大 $t_u$ 尾部 $\sim \frac{E_0\Gamma(\alpha)}{a(2\lambda_{\max})^\alpha}t_u^{-\alpha}$。**谱可积硬约束**：若要求初始欧氏参数误差范数 $\sum c_k^2 \propto \sum k^{a-b} < \infty$ 有限，必须满足 $b > a + 1$，从而推出 **$\alpha = \frac{b-1}{a} > 1$**。
2. **三参数锚定幂律与四参数幂律（[泛函缩放与平台机理报告 §1, §4.2](../../experiments/offline-fkl-warmup/2026-12-18-OPD与离线FKL的泛函缩放律、噪声地板与滞后崩塌深度分析报告.md)）**：
   $$L(u) = c + (L_0 - c)\left(1 + \frac{u}{\tau}\right)^{-\alpha}, \qquad L(\eta, u) = L_\infty + A(\eta u)^{-\alpha} + C\,\eta^\gamma$$
3. **动态噪声遗忘卷积模型（[泛函缩放与平台机理报告 §4.3](../../experiments/offline-fkl-warmup/2026-12-18-OPD与离线FKL的泛函缩放律、噪声地板与滞后崩塌深度分析报告.md)）**：单模态下稳态方差随变步长 $\eta_k$ 的递推为：
   $$v_{k+1} = (1 - \eta_k m\lambda)^2 v_k + \frac{\eta_k^2 m^2 \sigma^2}{B}$$

#### 2. 关键实证数字

- **41 组跨家族静态配对中期预测（[泛函缩放与平台机理报告 §2.2](../../experiments/offline-fkl-warmup/2026-12-18-OPD与离线FKL的泛函缩放律、噪声地板与滞后崩塌深度分析报告.md)）**：在覆盖 `R1 / Qwen3 / Llama-3` 的全部 `41` 条 `320` 步静态配对轨迹上，仅用 `u ≤ 128` 预测 `u = 320` 留出 RKL：
    - 三参数锚定幂律：SSE $R^2 = 0.98566$，MAE = `0.00620 nats`（较保持 $L_{128}$ 基线 MAE `0.01130` 降低 `45.2%`，在 `33/41` 组胜出；优于锚定单指数 MAE `0.00973`）。
    - 四参数幂律：原脚本限幅版本 SSE $R^2 = 0.9750$，MAE = `0.00734 nats`（`31/41` 胜出）；放宽振幅上限作公平重参数化后，四参数 MAE 达 **`0.00596 nats`**（略优于三参数）。两者均属于有限窗口经验插值工具，且拟合指数 $\alpha \in [0.147, 0.30]$ 全部小于 `1`（如离线 `Base` `0.147`、`Inst` `0.177`，在线 `FKL` `0.166`、`RKL` `0.171`），不满足无限维有界范数谱积分的前提 $\alpha > 1$。
    - 在 `39` 条全段收敛轨迹中，拟合渐近残差比 $L_\infty / L_0$ 中位数随谱系跨度阶梯跃升：同尺寸纯 RL `1.5%`（`u320` 实际残差比 `4.59%`）、同尺寸追加 SFT `9.9%`、同尺寸历史 `18.4%`、跨尺寸纯 RL `35.9%`、跨尺寸追加 SFT `44.0%`、跨尺寸历史 `66.8%`。
- **离线 Full-FKL `t = ηu` 对齐与 WSD 退火（[泛函缩放与平台机理报告 §2.1, §4.3](../../experiments/offline-fkl-warmup/2026-12-18-OPD与离线FKL的泛函缩放律、噪声地板与滞后崩塌深度分析报告.md)）**：在 `67,676` 条教师轨迹（`B=64, reuse=1`）上，16 步分桶粗看 `y(1e-5) - y(1e-6)` 在重叠区间高 `+0.0134 nats`（联合拟合 `Base` $L_\infty = 0.0392, R^2 = 0.9890$；`Inst` $L_\infty = 0.0560, R^2 = 0.9913$），但按更新前步数 $u = \mathrm{step} - 1 \ge 1$ 精细对齐后，差值呈非单调波动（`Base: 7.4 → 22.7 → 19.9 → 5.5 → 10.1 → 8.3 m-nats`，`Inst: 8.8 → 19.5 → 14.7 → 3.4 → 4.5 m-nats`）。在 `Inst (1e-5)` 末期执行 `98` 步 WSD 线性退火（`1e-5 → 1e-6`），末 10 个相同未见批的训练 FKL 均值仅从 `0.133855` 降至 `0.132526`（净降 `-0.00133 nats`，诊断 RKL `-0.00368 nats`），约为静态线性外推 `0.01196 nats` 的 `11.1%`（符合无量纲步长 $x = \eta_{\max} m\lambda \approx 0.003$ 下动态遗忘卷积预测的 `10.3%`）。
- **四参数自由噪声指数 $\gamma$ 的崩塌点敏感性（[泛函缩放与平台机理报告 §4.2](../../experiments/offline-fkl-warmup/2026-12-18-OPD与离线FKL的泛函缩放律、噪声地板与滞后崩塌深度分析报告.md)）**：在 `initial-bank`（`u ≥ 32`）上，Online RKL 全样本（`1e-6..2e-5`）拟合得 $3.29\,\eta^{0.338}$（$R^2 = 0.9650$），剔除 `1e-5 / 2e-5` 崩塌档后稳定子集（`1e-6..5e-6`）暴跌至 **$0.50\,\eta^{0.08}$**（精确 `0.084`；若统一截齐至 `u160` 共同预算则为 `0.277`）；Online FKL 全样本 $10.37\,\eta^{0.511}$（$R^2 = 0.9857$）在剔除 `1e-4` 后移至 $3.96\,\eta^{0.420}$（$R^2 = 0.981$）。
- **条件分布拟合与自由生成脱钩（[泛函缩放与平台机理报告 §2.1](../../experiments/offline-fkl-warmup/2026-12-18-OPD与离线FKL的泛函缩放律、噪声地板与滞后崩塌深度分析报告.md)）**：`Inst` 离线 Full-FKL 将 `train_fkl` 压至 `0.1221`（`train_rkl_diag = 0.256`），但自由生成 `Math5 s24K` 在 `1e-6 u160` 达峰 `41.73%` 后回落（`1e-6 u320: 39.61%, Rep 15.93%`；`1e-5 u1058: 39.17%, Rep 22.47%`）。

#### 3. 止损线

1. **降级定位明确**：Paper 1（方案 A）仅把三参数锚定式与公平四参数式作为第 4 节有限窗口预测的**经验预测工具**（如实对比 MAE `6.2` vs `6.0 m-nats`），正式撤回两项过强主张：① 不宣称三参数因锚定必然优于四参数；② 不将经验指数 $\alpha < 1$ 或四参数自由噪声指数 $\gamma$（`0.338` vs `0.084`）写成无限维 FSL 谱定理或稳定域普适噪声律。
2. **模型失配**：Source–Capacity 谱积分源于静态、无噪声、连续时间欧氏梯度流，无法刻画非平稳分布反馈 $\Gamma$、AdamW 自适应预条件、同批复用 $S$ 相关性以及暴露偏差导致的自由生成坍缩。

#### 4. 重启验证清单

- [ ] **直接谱指数测量**：在固定特征核/Hessian 子空间上直接估计真实教师残差的谱衰减 $a$ 与能量衰减 $b$，检验为何有效衰减率 $\alpha < 1$（究竟源于有限维截断、AdamW 预条件谱均化还是非平稳分布漂移）。
- [ ] **多档稳定 LR + 无重置对照**：在至少 `4` 档严格未崩塌的学习率下，以独立固定留出集（消除训练批抽样方差与样本数差异）重测 $t = \eta u$ 分层与无优化器重置的 `2×2` WSD 退火对照，严格分离瞬态二阶矩响应与真实稳态噪声地板。
- [ ] **双读出映射限制**：任何基于 FSL 幂律截距 $c$ 或 $L_\infty$ 的结论必须限定在“固定条件前缀拟合风险”，禁止直接外推为 Free-Gen `s24K` 上限。

---

## 三、跨模块文档与数据核正索引

1. **`2026-12-14` RoPE 加载基数更正**：凡涉及 `2026-12-13` 之前对 `Qwen3-1.7B` 导出检查点的 CPU 探针线性化、读出交换与教师库配对相干度（`qwen_probe / readout / paired`），一律以 [2026-12-14-Qwen3 探针的旋转位置编码复核.md](../../infra/model-compatibility/2026-12-14-Qwen3探针的旋转位置编码复核.md) 为准。
2. **`archive/04-retention/README.md` 路径内容异常**：[archive/04-retention/README.md](../archive/04-retention/README.md) 当前被 [后训练与 OPD 理论机制文献全景清单](../theory/2026-12-17-后训练与OPD理论机制文献全景清单.md) 副本覆盖，不可当作原始保留前沿实验文档引用。
3. **跨文实验口径隔离**：`current u160`（`16K, B256`）、`S_0 7K`（`7,168`）、`FKL u160`（`B64, 16K`）与 `R512`（指数软降权 `B64`）的历史单点数字不可直接混为单因子消融，统一评测口径以 [lr-and-solutions.md](../../experiments/learning-signal/loss-gradient/lr-and-solutions.md) 与 [cap-audit/README.md](../cap-audit/README.md) 为准。
