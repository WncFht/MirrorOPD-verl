# 后训练与 OPD 理论机制文献全景清单（审计核正版）

2026-12-17 · [目录总览](README.md) · [后训练统一几何理论与证明](2026-12-17-后训练统一几何理论与证明.md) · [gpt-6.3-astra 审计报告](2026-12-17-gpt-6.3-astra-xhigh审计报告.md)

本清单经 `gpt-6.3-astra (xhigh)` 对全部既有 arXiv 编号与正文公式核验，并持续补入审计先例与近期讨论的 SFT/Mid-Training 预算标度、长尾解法覆盖、在线/重要性加权 SFT、经典 OPD 谱系与大规模遗忘测绘文献，按八个专题整理 **104 个文献条目（引用 131 篇核实参考文献）**。所有条目均统一了题名、编号、统计口径与结论边界。

---

## 1. OPD 平台、可达性、动力学与统一梯度方程（20 条）

| 论文与编号 | 核心理论与机制解释 | 与本理论的关系 |
| :--- | :--- | :--- |
| **Not All Teachers Are Reachable** (`arXiv:2612.11322`, Jing et al.)[^reach26] | 集合意义下的统计流形可达性视角，用有限训练残差支持大教师“通常偏离流形”的经验解释，提出 GeoMix。 | 未分离近似误差与有限预算优化/传播误差；本文定理 1(a) 给出不依赖流形外假设的迁移上界。 |
| **Why OPD Sometimes Fails: Vanishing Learning Signals** (`arXiv:2610.11247`, Zhao et al.)[^whyopd26] | 已有半梯度/占用分解、连续流分析与非线性局部恢复 Theorem 5.2（含慢谱残差 $E_\Delta(\delta)$）；将 CKA 标为待验假说。 | 未刻画双风险分离、离散噪声 LR 区间与 L27 可读出性退化；本文定理 1(a)+3 与 LR 扫频补齐离散噪声机制。 |
| **Learning Dynamics of OPD** (`arXiv:2611.08016`, Hong et al.)[^opddyn26] | Eq. (4) 建立 $\Vert u\Vert^2 = PAC$（Request Power × Accessibility × Coherence）分解，Eq. (9) 将跨前缀核接入终局收益。 | 附录将 AdamW 动量/预条件/裁剪留作未来工作；本文补齐预条件相干度与对称/反对称双算子分析。 |
| **Decoupling KL and Trajectories** (`arXiv:2605.16826`)[^decouple26] | Proposition 1 给出 FKL/SFT 与 RKL/RL 式梯度恒等式，解耦前缀来源与 KL 方向。 | **第一优先级先例**：总梯度方程必须正面引用并以此为起点。 |
| **Post-Training is About States, Not Tokens** (`arXiv:2605.22731`)[^states26] | 以状态访问分布统一 SFT、RL 与 OPD，比较温和与激进 SFT 的遗忘。 | **第一优先级先例**：限制“首次统一三类后训练”的原创主张。 |
| **Which Tokens, in What Order, and How Fast?** (`arXiv:2611.23397`)[^whichtok26] | 推导完整序列与逐 token 梯度、future agreement bias、FKL/RKL 优化速度差异与表格型收敛。 | 第 1.2 节 $G_{\mathrm{future}}$ 缺口与漏模速度差异的直接先例。 |
| **When Students Fail to Learn from Teachers** (`arXiv:2611.27125`)[^faillearn26] | 分析采样 OPD 的逐 token 动力学、跨位置影响、终止错配与退化循环。 | 解释 OPD 长程退化与自强化循环。 |
| **On the Geometry of OPD** (`arXiv:2606.07082`, Shen et al.)[^geomopd26] | 发现 OPD 宽松 off-principal 几何，并用约 20% 进度处的 $V_{16}$ 做 rank-16 投影功能充分性干预（Eq. 10）。 | 已有功能干预；本文定理 1(a) 将子空间锁定与留出梯度捕获率 $\gamma_\nu$ 挂钩。 |
| **Proximity over Strength in OPD** (`arXiv:2611.38593`, Ma)[^prox26] | 用初始学生轨迹上的平均教师对数概率排序选师（固定学生与前缀下等价于 $-H(p)-D_{\mathrm{KL}}(p\Vert q)$）。 | 初始距离非充分统计量；本文建议以同协议留一模型族 RMSE 比较初始距离与早期跨状态响应。 |
| **Towards Understanding OPD through Test-Time Scaling** (`arXiv:2608.11829`)[^ttsopd26] | 研究 OPD 的 `pass@k` 反转（测至 `pass@1024`）、训练动态与教师选择。 | **撞车红线**：不单独写 OPD 版 `pass@k` 论文。 |
| **Dense Supervision, Sparse Updates** (`arXiv:2606.13657`, Yu et al.)[^sparseopd26] | 指出更新跨层跨模块分布，矩阵数值上满秩但谱集中（非“仅训稀疏 FFN”）。 | 刻画 OPD 参数更新的谱集中与空间分布特性。 |
| **Sparse Crosscoders for OPD** (`arXiv:2609.35210`)[^crosscoder26] | 稀疏跨编码器分析显示超过 98% 高频特征的 firing rate 变化落在 $\pm 20\%$ 内。 | 佐证常规预算下高频特征触发频率相对稳定。 |
| **Rethinking OPD II: One Training Example** (`arXiv:2609.04172`)[^rethink2] | 同源 RL 对上单样本可恢复主体收益，LR 缩放 `0.5×–2×` 线性拉伸步数轴。 | 界定同源近邻与异源配对的 LR 动力学差异。 |
| **A Formula-Driven Survey and Research Agenda for OPD** (`arXiv:2606.22793`)[^opdsurvey26] | 按直接损失路径与策略梯度路径系统分类 OPD 公式谱系。 | 领域公式分类总参照。 |
| **What Does Cross-Source OPD Transfer? & Transfer-Stratified OPD** (`2612.06556` / `2610.05974`)[^cross26][^tstrat26] | 分别研究不同提示源的跨源迁移边界，以及 RL 教师新增能力向学生的分层传递。 | 跨源迁移与 RL 增量传递的直接对照。 |
| **Recovery, Transfer and Forgetting with OPD** (`arXiv:2612.13544`, Adhikari et al.)[^recovery26] | 报告两族三域上超过 95% 的教师相对起点任务增益恢复且无系统性遗忘。 | 强恢复正面反例（注意：其 95% 为任务增益恢复而非 KL 吸收率）。 |
| **MiniLLM** (`arXiv:2306.08543`, Gu et al., ICLR 2024)[^minillm23] | 最早将序列级反向 KL 引入大语言模型在线蒸馏，指出前向 KL 覆模与反向 KL 寻模的本质差异。 | 现代 LLM 在线蒸馏谱系奠基文献。 |
| **GKD: On-Policy Distillation of Language Models** (`arXiv:2306.13649`, Agarwal et al., ICLR 2024)[^gkd23] | 提出广义知识蒸馏（GKD），在学生自生成轨迹上对齐教师并缓解暴露偏差，支持与 RL 无缝耦合。 | 现代 OPD 范式与自生成前缀训练的经典起点。 |
| **DistiLLM** (`arXiv:2402.03898`, Ko et al., ICML 2024)[^distillm24] | 提出 Skew KL 与自适应 off-policy 学生轨迹调度器，兼顾模式覆盖与算力吞吐（最高 4.3× 加速）。 | 混合在/离线蒸馏与柔化散度的经典基准。 |
| **Qwen3 Technical Report** (`arXiv:2505.09388`, Qwen Team)[^qwen3tech25] | 公开工业级“大规模离线强师蒸馏 + 后续短程在线策略蒸馏”多阶段配方，支撑 0.6B–235B 推理与非推理统一模型族。 | 本仓库主线师生对（Qwen3-1.7B/4B）与离线预热+OPD 预算对比的工业参照。 |

---

## 2. OPD 估计器、采样来源、截断与长度失稳（18 条）

| 论文与编号 | 核心理论与机制解释 | 与本理论的关系 |
| :--- | :--- | :--- |
| **GammaOPD** (`arXiv:2609.16937`)[^gammaopd26] | Proposition 3.1–3.2 区分完整序列与局部半梯度，提出折扣时间信用分配。 | 第 1.2 节 $G_{\mathrm{future}}$ 的核心先例。 |
| **1% of Tokens Can Be Enough** (`arXiv:2609.24432`)[^onepct26] | Theorem 1 给出固定前缀采样 RKL 在 Fisher 信息几何中的最优基线与信噪比。 | 采样 OPD 估计器方差的理论基准。 |
| **Unbiased Top-k Estimation** (`arXiv:2609.34447`)[^unbiasedtopk26] | Theorem 4.1 给出稀疏 top-$k$ 接口下的无偏梯度估计器。 | 连接全词表与稀疏接口的理论桥梁。 |
| **Token-Level Analysis of Sampled-Token RKL OPD** (`arXiv:2608.25643`)[^sampledrkl26] | 给出采样 K2 反向 KL 梯度的精确幅值分解。 | 采样 RKL 梯度幅值分析先例。 |
| **On the Position Bias of OPD** (`arXiv:2606.22600`)[^posbias26] | 从前缀概率、位置偏差与测度变换（change of measure）分析长轨迹位置权重。 | 与本仓库长度权重和前缀分析直接相关。 |
| **Semi-OPD** (`arXiv:2610.11291`, Zhao et al.)[^semi26] | 离线初始学生动作缓存刷新优势，14/17 对胜出并揭示低重叠下在线训练长度膨胀。 | 缺多 eval cap 与评测触顶审计；与 full-vocab 固定前缀 KL 存在估计器差异。 |
| **R-OPD: Teaching a Moving Student** (`arXiv:2609.25048`, Hu et al.)[^ropd26b] | 系统展示 4K–32K 多 eval cap 排名反转与 EOS 屏蔽消融，按梯度漂移切回初始缓存。 | 多预算反转直接先例；本仓库补齐同前缀冻结 EOS 与 8K 交叉接手因果拆分。 |
| **STOPD** (`arXiv:2610.21337`)[^stopd26] | 证明无补偿截断致 Base 学生 32K 触顶 56%–62%；IPW 保证未归一化梯度与 token 数的期望无偏（归一化与 Adam 另有误差界）。 | 截断破坏停止行为的外部交叉复核。 |
| **MPOPD** (`arXiv:2610.36477`, Chen et al.)[^mpopd26] | 几何混合提案分布 + 截断 IS；量化 Base OPD 99.4% 触顶及正确答卷中 95.78% 重复已计分 boxed 答案。 | 揭示异常终止与答案后复读对原始分的污染。 |
| **When EOS Tokens Disagree** (`arXiv:2609.20511`, Yang et al.)[^eos26] | 揭示师生 EOS 偏好错配，以及相对完整序列更新缺失非负停止信号对停止行为的影响。 | 停止失稳与语义 EOS 对齐先例。 |
| **Stable-OPD** (`arXiv:2604.08527`, Luo et al.)[^stable26] | 约 30 步相变窗口：重复尾占 30% token 但反向 KL 优势高 4–9×（针对其 RKL 设定，不直接推广至全词表 FKL）。 | 解释长程重复循环自强化相变。 |
| **Encore & REVO** (`2612.20324` / `2609.37500`)[^encore26][^revo26] | Encore 记录跨批梯度余弦从 `0.98` 降至 `0.15–0.35` 并提锚定复用；REVO 研究多步复用、前缀校正与方差引导重采样。 | 复用先例；本仓库收口于固定多重集块序非交换性与动量拟合 - 迁移悖论。 |
| **ESR & TOPD/POPD** (`2605.27028` / `2605.31490`)[^esr26][^topd26b] | 前缀截断与渐增截断（预设已微调学生，STOPD 复现其在 Base 上 32K 触顶 56%–62%）。 | 短训长测失效边界对照。 |
| **SH-OPD** (`arXiv:2611.20687`)[^sh26] | 幂律随机视界 $H_t$，Table 4 显示不同 $\alpha$ 下训练 EOS 率跨 `54.34%` 至 `0.58%`。 | 缺评测长度与触顶审计。 |
| **CRATER & Pass@k Crossovers** (`2611.05860` / `2609.22547`)[^crater26][^passcross26] | 竞争风险框架建模正确/错误/未完成，以及 `pass@k` 交叉的配对统计推断。 | 命题 4(b) 与多预算统计推断的方法学先例。 |
| **Simple-OPD** (`arXiv:2608.06802`)[^simpleopd26b] | 研究教师兼容 CoT 预热（`B=16 × 150–175` 步预热接 `75` 步 OPD），发现甚至错误教师轨迹在特定条件下也可提供预热收益。 | 零验证器预热与前缀兼容性直接先例。 |
| **Dr. OPD** (`arXiv:2609.38025`)[^dropd26] | 考察高 rollout 密度（`128 prompts × 8 rollouts = 1,024 trajs/step`）下的 OPD 梯度方差与训练预算分配。 | OPD 批量/rollout 预算横向基准。 |
| **Rock Tokens in OPD** (`arXiv:2605.09253`)[^rocktok26] | 定义在 OPD 训练中持续抵抗对齐的“Rock Tokens”，分析局部高顽固分歧位点。 | 与本仓库 `01-token-transfer` 中 Rock-Freeze 审计（跨 G0–G4 覆盖 66%）直接对照。 |

---

## 3. OPD 柔化损失、因果路由、梯度冲突与黑盒/自蒸馏（14 条）

| 论文与编号 | 核心理论与机制解释 | 与本理论的关系 |
| :--- | :--- | :--- |
| **Unmasking On-Policy Distillation** (`arXiv:2605.10889`)[^unmask26] | 推导最大化续写成功概率的理想节点梯度，并提出逐 token 的 gradient alignment score。 | **第一优先级先例**：直接覆盖命题 4(a) 的局部任务对齐思路。 |
| **When Sparse Reward Meets Dense Distillation** (`arXiv:2609.34849`)[^sparsedense26] | 建立 Cross-signal NTK 分析奖励与蒸馏梯度冲突、幅值淹没与联合退化。 | **第一优先级先例**：解释 OPD 与 RLVR 联合训练冲突。 |
| **O³PD: Order-Only OPD** (`arXiv:2611.02112`, Han et al.)[^o3pd26] | 只监督 top-$K$ 相对排序、对教师温度不变，在所测配对中避免了后期退化。 | 说明去尖锐化有益稳态，但不消除良性同义词首选排序冲突。 |
| **BinaryOPD** (`arXiv:2609.33791`)[^binaryopd26] | 采用二值方向奖励，实际改变期望更新方向（不能简单归入外层标量 $\phi'$ 重加权）。 | 方向化粗粒度监督先例。 |
| **TOP-D** (`arXiv:2607.04751`)[^topd26] | 采用概率空间算术混合教师（并解释为何不用 log 空间），结合 future mean、标准化与 PPO。 | 本仓库续训其算术目标至 `u480` 达 `47.71%`、极低重复 `0.24%`（微平均）。 |
| **EOPD** (`arXiv:2603.07079`)[^eopd26] | Eq. (9) 为 clipped RKL 基础项叠加教师高熵门控 FKL 项。 | 熵门控混合对照基线。 |
| **ResOPD & ErrOPD** (`2610.04882` / `2605.08737`)[^resopd26][^erropd26] | ResOPD 给出无偏尾残差与方差分解（`5e-6` 末点略降但轨迹 AUC 反升）；ErrOPD 新版指出 RKL 延迟而非永久阻止教师错误传播。 | LR 稳定性与错误传播对照。 |
| **TS-OPSD** (`arXiv:2606.00755`, EMNLP 2026 Findings)[^tsopsd26] | 高温 scaling 构造柔和自教师重热熵坍塌策略，为后续 RL 铺路。 | 温度柔化防熵塌陷先例。 |
| **TA-OPD / TISD / CD-OPD / When to Follow** (`2605.26844` / `2609.30878` / `2612.08461` / `2610.31563`)[^taopd26][^tisd26][^cdopd26b][^wft26] | 分别为可教性筛选、Trajectory-Intervention Self-Distillation（亦观察到教师引导可提续写成功）、因果去重与动作价值判别。 | **拥堵区边界**：不以启发式 token 过滤为主贡献。 |
| **SCOUT & SPTA** (`2609.38360` / `2611.03133`)[^scout26][^spta26] | 在学生前缀上适配教师缓解失配；SCOUT 给出 `reuse=1` 下的 LR 消融网格。 | 教师侧适应坐标系错位的代表。 |
| **ROPD & OmniOPD** (`2605.07396` / `2606.01476`)[^ropd26][^omniopd26] | ROPD Table 10 测得回答级长度归一化教师对数似然的正确性 AUC 在 ROPD/LOPD/Base 上分别为 `0.351 / 0.524 / 0.658`（Rubric 为 `0.86–0.90`）；OmniOPD 在高熵分叉做语义验证。 | 代理指标与任务正确性脱钩的外部证据。 |
| **OPSD / SDPO / MinCPSD** (`2601.18734` / `2601.20802` / `2612.17933`)[^opsd26][^sdpo26][^mincpsd26] | OPSD 用同参数模型的条件化构建自教师；SDPO 含 EMA/插值教师；MinCPSD 为 Minimal Contrastive OPSD（含 placebo 校准）。 | 把远端指导翻译回学生近邻的代表路线。 |
| **Learning without Overwriting** (`arXiv:2610.05200`)[^nooverwrite26] | DAG 模型下 Theorem 3–4 给出自蒸馏保留与 SFT 遗忘的理论条件。 | **第一优先级先例**：自蒸馏保留理论支撑。 |
| **OPRD & Coverage vs. Reliability** (`2606.06021` / `2610.08448`)[^oprd26][^ctcov26] | 中间层低秩表征桥与跨词表 1:1 可靠性优先原则。 | 跨词表/隐状态蒸馏参照。 |

---

## 4. SFT / OPD / RLVR 多阶段协同、预算缩放、Rank Inversion 与上限（19 条）

| 论文与编号 | 核心理论与机制解释 | 与本理论的关系 |
| :--- | :--- | :--- |
| **Does RL Really Incentivize Reasoning Beyond Base?** (`arXiv:2504.13837`, Yue et al., NeurIPS 2025)[^yue25] | 经典 `pass@k` 叙事：RLVR 主要提升采样效率，大 $k$ 下基座追平或反超。 | 叙事范本；本仓库展示 Base 起点 OPD 扩 `pass@k`、SFT 起点仅提可靠性。 |
| **The Invisible Leash** (`arXiv:2507.14843`, v5)[^leash25] | 正式题名 *Why RLVR May or May Not Escape Its Origin*，研究有限预算下的经验支持集扩张与收缩（非严格绝对支集上限）。 | 修正过强支集表述的必引基准。 |
| **Sequential Beats Joint** (`arXiv:2609.04108`, Li et al., EMNLP 2026 Findings)[^seqjoint26] | 等总步数下两阶段 `OPD → RLVR` 在其逻辑与数学任务占优；Table 3 测得不同方法累计参数更新符号冲突。 | 支持顺序两阶段强基线与定理 2(b) 非交换视角。 |
| **RL Starts before RL** (`arXiv:2609.28145`, Dong et al.)[^rlbefore26] | **两类 OPD 均在 RL 之前**：RKL 初始化进入 RL 前分更高（`60.66` vs `60.17`），但 FKL 初始化接相同 RL 后终点更高（`64.87` vs `63.02`），且两者 RL 前 `pass@64` 同为 `92.68%`。 | 证明单纯 `pass@k` 不能决定后续 RL 可训练性。 |
| **Understanding Synergy between SFT, RLVR, and OPD** (`arXiv:2609.31900`, Acikgoz et al.)[^synergy26] | 系统分析三阶段组合交互与师生兼容性变化。 | 与本仓库 MiMo 阶段交叉直接呼应。 |
| **OPD Before RL** (`arXiv:2610.02781`)[^opdbeforerl26] | OPD 预热显著抬高 Rubric-based RL 终点表现。 | 顺序串联佐证。 |
| **SFT Overtraining Predicts Rank Inversion** (`arXiv:2606.18487`)[^rankinv26] | 理论证明 SFT 过训经熵坍塌使二值奖励 GRPO 组内方差退化，触发 RL Rank Inversion。 | **第一优先级先例**：补齐 SFT→RLVR 退化机制。 |
| **Quagmires in SFT-RL Post-Training** (`arXiv:2510.01624`)[^quagmire25] | 大规模实证揭示更高 SFT 成绩常对应更差 RL 终点。 | Rank Inversion 实证基准。 |
| **Good SFT Optimizes for SFT, Better SFT Prepares for RL** (`arXiv:2602.01058`)[^goodSFT26] | 揭示 SFT 数据分布与后续在线探索失配（Rank Inversion 替代机制），提出 PEAR。 | 补齐 SFT 作为 RL 接口的理论视角。 |
| **SFT Long-Tail Method Coverage** (`arXiv:2611.14912`)[^sftlongtail26] | 浅层 Transformer 条件下证明头部解法垄断 SFT 梯度致尾部 OOD 封顶 $\le 1/2$，配平预算与数据源覆盖后 SFT 追平 RL。 | 修正“RL 泛化、SFT 记忆”的刻板二分。 |
| **ProRL & BroRL** (`2505.24864` / `2510.01180`)[^prorl25][^brorl25] | 长程参考重置与 $N=512$ 广度探索突破常规 RLVR 平台。 | RLVR 自身破局参照。 |
| **What Outcome RL Buys** (`arXiv:2610.34894`, Yang)[^outcomesrl26] | 将结果 RL 收益拆解为 finishing、reliability 与 reach。 | 与命题 4(b) 评测分解呼应。 |
| **Predicting Reward Hacking in RLVR** (`arXiv:2612.24033`)[^hackgeom26] | 从梯度几何角度刻画验证器代理错误与真实任务梯度的错位。 | 与命题 4(a) 代理 - 任务梯度错位呼应。 |
| **iw-SFT: Curated SFT is RL** (`arXiv:2507.12856`, Qin & Springenberg)[^iwsft25] | 证明筛选数据上的 SFT 构成稀疏奖励 RL 的下界，引入重要性加权（iw-SFT）收紧目标并显著提升推理泛化。 | 证明 SFT 数据分布/权重调整可系统性逼近 RL。 |
| **Towards On-Policy SFT & On-Policy SFT for Efficient Reasoning** (`2602.12222` / `2602.13407`)[^idft26][^opsft26] | 前者提出分布判别理论（IDFT）弥合离/在线 SFT 状态访问鸿沟；后者证明在截断惩罚下复杂多奖励 RL 可简化为自生成筛选的 On-Policy SFT。 | 支撑“状态访问对齐优先于损失形式”的命题 4(c) 论断。 |
| **OpenThoughts: Data Recipes for Reasoning Models** (`arXiv:2506.04178`, Guha et al.)[^openthoughts25] | 大规模系统消融证明在高质量题池上每题多采（最高 16×）教师轨迹，等算力下可追平或超越 16× 唯一题数。 | 本仓库 `16,919 × 4 = 67,676` 离线多路径 Full-FKL 采样配方的直接实验依据。 |
| **Data Repetition Beats Data Scaling in Long-CoT Distillation** (`arXiv:2602.11149`, Kopiczko et al.)[^rep26] | 长 CoT 蒸馏中总梯度步数与累计位移至关重要，适度多 epoch 重复在固定预算下常优于单纯扩题。 | 为本仓库离线 Full-FKL 1 epoch 后是否续跑第 2 epoch 提供缩放律基准。 |
| **OctoThinker & Midtraining Bridges Distributions** (`2506.20512` / `2510.14865`)[^octo25][^midbridge25] | 前者展示两阶段 Mid-Training（20B–200B）决定 Llama 等基座的 RL 可塑性上限；后者证明 Mid-Training 充当预训练与后训练的分布桥梁并显著减缓遗忘。 | 界定 Mid-Training（十亿–百亿级）与离线 Full-FKL Warmup（~0.4B 级）的塑性区间位置。 |
| **Scaling Near-Optimal SFT-RL Budget Allocation** (`arXiv:2609.01573`, Wang et al.)[^budgetalloc26] | 研究固定总预算下 SFT 与 RL 的最优配比，发现近最优比例可从小代理模型稳定外推至大模型。 | 回答“离线预热 vs 在线训练”公平预算分配的标度律基准。 |

---

## 5. 后训练权重谱、奇异框架、低秩子空间与三门控（9 条）

| 论文与编号 | 核心理论与机制解释 | 与本理论的关系 |
| :--- | :--- | :--- |
| **Understanding Post-Training Structural Changes** (`arXiv:2509.17866`, He & Cao)[^he25] | 发现后训练权重呈近一致奇异值几何缩放（及部分模块异常缩放），主要功能变化由奇异向量框架旋转承载。 | 与本仓库 16/16 换谱/换框架干预互相印证。 |
| **RL Fine-Tuning Heals OOD Forgetting in SFT** (`arXiv:2509.12235`, Jin et al., v3)[^jin25] | 发现 OOD 常在 SFT 早期达峰后下降；RL 仅在**有限 SFT 恢复窗口**内修复部分 OOD 遗忘，通常不超早期 SFT 峰值。 | 补全 SFT→RLVR 恢复窗口机制。 |
| **Rotation-Preserving SFT (RPSFT)** (`arXiv:2605.10973`, ICML 2026 CATS)[^rpsft26] | Eq. (3) 惩罚 $\Vert U_{0,k}^\top(W_\ell-W_{0,\ell})V_{0,k}\Vert_F^2$（作为 Fisher 敏感方向代理，同时约束部分奇异值）。 | 奇异基块投影正则的代表先例。 |
| **Pion & POET-X** (`2605.12492` NeurIPS 2026 / `2603.05500` ICML 2026)[^pion26][^poetx26] | Pion Table 3 展示正交等价保谱优化在 RLVR 上超越 AdamW/Muon；POET-X 主打预训练显存与效率（两篇定位不同）。 | **算法撞车红线**：不将保谱仅转奇异基作为新算法。 |
| **The Path Not Taken: RLVR Provably Learns Off the Principals** (`arXiv:2511.08567`, Zhu et al.)[^zhu25] | 提出三门控理论（KL 锚定、曲率门控、数值精度），解释 RLVR 偏向 off-principal 低曲率保谱更新。 | 补全正式 arXiv 编号；支撑第 2.1 节三类范式子空间分化。 |
| **Sparsity Curse in RLVR Model Merging** (`arXiv:2606.18521`, Wu et al., KDD 2026)[^spcurse26] | 补全正式编号；RLVR 稀疏 off-principal 更新形成近正交向量，致线性合并失效，需 Fisher 仲裁。 | 印证 RLVR 与 SFT 参数空间几何差异。 |
| **Decouple before Integration (DoTS)** (`arXiv:2605.00610`, Yuan et al.)[^dots26] | 量化 SFT 与 RLVR 任务向量存在约 30× 幅值差与约 **45% 符号干涉**（修正原版单位误写），提出测试时解耦合成。 | 佐证联合训练的符号冲突。 |
| **DFT: On the Generalization of SFT** (`arXiv:2508.05629`, Wu et al., ICLR 2026)[^dft26] | 补全正式编号与题名；Eq. (9) 用停止梯度的学生概率重加权 CE，弥合 SFT 与 RL 泛化落差。 | SFT 梯度重加权代表。 |
| **Understanding LLM Parameter Update Sparsity via Fisher** (`arXiv:2609.36262`)[^fishersparse26] | Proposition 1 给出多个后训练目标的通用 Fisher 梯度界，统一解释更新稀疏度。 | **第一优先级先例**：与第 1.3 节 Fisher 形式直接相关。 |

---

## 6. Superposition、Tight Frames (ETF) 与特征干涉（6 条）

| 论文与编号 | 核心理论与机制解释 | 与本理论的关系 |
| :--- | :--- | :--- |
| **Toy Models of Superposition** (Elhage et al., 2022)[^elhage22] | 提出激活稀疏性与非线性驱动的特征叠加机制。 | 条件性表征假说起点。 |
| **Superposition Yields Robust Neural Scaling** (`arXiv:2505.10465`, Liu, Liu & Gore)[^liu25] | 借 Welch 界与 ETF-like 重要特征结构导出 $L\propto 1/m$ 标度律（不推出真实 LLM 残差流严格满足 ETF）。 | 弱/强叠加几何背景。 |
| **Pervasive Capability Degradation from Feature Interference** (`arXiv:2611.05003`, Chen, Zhu & Wang)[^chen26] | 在等重要度/强共现/容量受限等条件下推导特征坍缩与 Laguerre–Voronoi 边界翻转，提出 AEGIS。 | 窄域 SFT 退化的条件性微观假说。 |
| **Sparsity, Superposition, and Forgetting** (`arXiv:2606.20431`, Wasilewski et al.)[^wasilewski26] | 指出持续学习遗忘由容量分配与表征强度主导，而非单纯叠加重叠率。 | 持续学习表征保留参照。 |
| **Near-Floor Geometry Is Generic** (`arXiv:2605.01192`, Borobia et al.)[^welch26] | 证明朴素 Welch 界接近度对随机矩阵亦成立，应改用 leverage dispersion。 | **方法学红线**：禁用朴素 Welch 界接近度。 |
| **Mechanistic Origins of Catastrophic Forgetting & SFT Conflicts, RL Coexists** (`2605.28860` / `2608.03573`)[^mechforget26][^sftconflict26] | 分别从电路级机制解释遗忘与 RL 保留，以及 SFT 多任务梯度干涉 vs RL 共存。 | 补齐电路级遗忘与多任务梯度干涉视角。 |

---

## 7. 学习率、遗忘、Hessian 曲率与优化器几何（17 条）

| 论文与编号 | 核心理论与机制解释 | 与本理论的关系 |
| :--- | :--- | :--- |
| **RL's Razor: Why Online RL Forgets Less** (`arXiv:2509.04259`, Shenfeld et al., ICLR 2026)[^rlrazor25] | Lemma 5.1 / Theorem 5.2 在理想策略空间证明在线 RL 隐式偏向 KL 最小最优解 $\pi^\dagger$（终点解选择问题，与单步 OOD 曲率不同层）。 | 终点隐式偏置核心基准。 |
| **Distillation Dynamics** (`arXiv:2609.35259`, Piskorz et al.)[^dd26] | Theorem C.1–C.2 证明 FKL 稳定性与 RKL 无分布无关界；实证 LR 高度影响遗忘与稀疏度；另报 on-policy 收益在后续 RLVR 后未必延续。 | 必须完整引用其理论与负结果。 |
| **OPDArena** (`arXiv:2610.25651`)[^opdarena26] | 联合比较 SFT、RLVR 与 OPD 的学习与遗忘，强调 OOD 分布偏移。 | **第一优先级先例**：三范式学习 - 遗忘联合评测。 |
| **Retention-Aware Hyperparameter Selection** (`arXiv:2611.34579`)[^retention26] | 低 LR + 小 BS 的联合学习 - 保留选参使原版 SFT 追平 GRPO/SDFT，指出遗忘集中于生成式任务。 | 佐证小 LR 兼容 SFT 低遗忘条件。 |
| **(How) Learning Rates Regulate Catastrophic Overtraining** (`arXiv:2604.13627`, Rofin et al., COLM 2026)[^rofin26] | 揭示 WSD Cooldown 锐度跃升放大下游微调漂移，并观测单步 loss 凸性与 MPA 近线性。 | 解释基座锐度对下游 LR 窗口的压缩。 |
| **A Deafening Silence** (`arXiv:2610.09835`, Han et al.)[^deafening26] | 主实验七个稳定设置中输出端 $\epsilon=10^{-4}$ 降低词表赤字遗忘 `39.4%–67.9%`（特定 replay 下达 `72.1%`）。 | 未见词漂移直接先例。 |
| **An Empirical Model of Large-Batch Training** (`arXiv:1812.06162`, McCandlish et al.)[^mccandlish18] | Eq. (2.6)–(2.9) 建立 $\eta_{\mathrm{opt}} = \eta_{\max}/(1 + B_{\mathrm{noise}}/B)$ 与简单 GNS $B_{\mathrm{simple}}=\operatorname{tr}\Sigma/\Vert G\Vert^2$。 | **直接经典先例**：定理 3 必须明确引用，不将简单 GNS 标度当作新定理。 |
| **Critical Batch Size Revisited & for LLM Policy Optimization** (`2505.23971` / `2612.07110`)[^cbs25][^cbsrl26] | 前者测动态 CBS 增长；后者（Bansal et al. Theorem 1）给出区分题间/题内曲率加权噪声的最优 LR 公式（**注意**：CBS、简单 GNS 与曲率加权噪声三者不等价）。 | **直接碰撞先例**：须正面区分定理 3 的 ID–OOD 联合区间与纯 GNS 标度。 |
| **From Gradients to Capabilities & MoLS** (`2610.02179` / `2605.05794`)[^gradcap26][^mols26] | 前者研究 Adam 一阶矩、聚合方式与 BF16 稀疏假象；后者研究模块级 SNR、Adam 信号衰减与学习率缩放。 | 优化器动力学直接先例。 |
| **Non-Euclidean GNS & Variance-Aware RLVR** (`2602.03001` / `2511.23310`)[^noneucgns26][^varrlvr26] | 分别研究 signSGD/Muon 非欧几里得噪声尺度，以及 RLVR 无偏估计、方差与自适应步长。 | 非欧优化器与方差自适应步长参照。 |
| **Every Batch Is Its Own Validation Set** (`arXiv:2610.00436`)[^ownval26] | 分析 Gram 对角自相关偏差与 leave-one-out 梯度估计。 | 与本仓库去对角相干度 $D_Q$ 估计直接呼应。 |
| **Why Transformers Need Adam & WSD River Valley** (`2402.16788` / `2410.05192`)[^zhang24][^wen24] | Transformer 分块 Hessian 异质性与 WSD 河谷损失景观。 | 预条件与预训练起点几何背景。 |
| **General-Text K-FAC Fisher Norm** (`arXiv:2612.02912`, Jin)[^kfac26] | 在 LoRA 与特定 Llama 模型上用通用文本 K-FAC Fisher 范数跨优化器预测遗忘（非全参数普适定理）。 | 对应定理 3 中的 OOD 曲率项。 |
| **Power Lines & Muon Convergence Bounds** (`2505.13738` / `2507.01598`)[^powerlines25][^muoncbs25] | 前者发现最优时间尺度 $\tau = B/(\eta\lambda D)$ 随 tokens-per-parameter 变化；后者给出 Muon 收敛界与 CBS 下界。 | 优化器标度律参照。 |
| **Kernel-Based Fine-Tuning, Learning Dynamics & Linearization** (`2210.05643` / `2407.10490` / `2601.04670` / `2602.08239` / `2602.13942`)[^malladi23][^ren25][^rldyn26][^linft26][^earlystop26] | 奠基性核视角（含 Adam 扩展）、LLM 微调动力学（ICLR 2025）、RL 后训练经验 NTK、正则线性化距离与 NTK 谱衰减早停理论。 | 切空间核分析的基础谱系。 |
| **Scaling Laws for Forgetting with Pretraining Data Injection** (`arXiv:2502.06042`, Béthune et al.)[^forgetscale25] | 建立微调过拟合与灾难性遗忘的定量标度律，证明仅混入 **1% 预训练数据**即可在不损伤目标任务的前提下有效屏蔽通用能力遗忘。 | 离线大规模蒸馏/SFT 防 OOD 遗忘的定量基准。 |
| **Mapping Post-Training Forgetting at Scale** (`arXiv:2510.17776`, Harmon et al.)[^mapforget25] | 提出样本级状态转移（$1\to 0$ 遗忘与 $0\to 1$ 反向迁移）测绘范式，超越聚合均分揭示后训练遗忘的微观结构，并指出朴素模型合并难以可靠消除遗忘。 | 与本仓库样本级 `G0–G4` 及多预算留存追踪直接呼应。 |

---

## 8. 经典矩阵分析基础（1 条）

| 论文与出处 | 核心结论 | 与本理论的关系 |
| :--- | :--- | :--- |
| **The Angle of an Operator and Positive Operator Products** (Gustafson, Bull. AMS 1968)[^gustafson68] | 建立正定算子乘积正性、算子角与对称反交换子谱的经典矩阵理论。 | 定理 2(a) 二维旋转判据的矩阵分析基础出处。 |

---

### 参考文献

[^reach26]: Jing et al. Not All Teachers Are Reachable: A Statistical Manifold View of On-Policy Distillation. arXiv 2026. [arXiv:2612.11322](https://arxiv.org/abs/2612.11322)
[^whyopd26]: Zhao, Zhao, Zuo, Zhan. Why On-Policy Distillation Sometimes Fails: Vanishing Learning Signals. arXiv 2026. [arXiv:2610.11247](https://arxiv.org/abs/2610.11247)
[^opddyn26]: Hong et al. Learning Dynamics of On-Policy Distillation. arXiv 2026. [arXiv:2611.08016](https://arxiv.org/abs/2611.08016)
[^decouple26]: Decoupling KL and Trajectories. arXiv 2026. [arXiv:2605.16826](https://arxiv.org/abs/2605.16826)
[^states26]: Post-Training is About States, Not Tokens. arXiv 2026. [arXiv:2605.22731](https://arxiv.org/abs/2605.22731)
[^whichtok26]: Which Tokens, in What Order, and How Fast? arXiv 2026. [arXiv:2611.23397](https://arxiv.org/abs/2611.23397)
[^faillearn26]: When Students Fail to Learn from Teachers. arXiv 2026. [arXiv:2611.27125](https://arxiv.org/abs/2611.27125)
[^geomopd26]: Shen et al. On the Geometry of On-Policy Distillation. arXiv 2026. [arXiv:2606.07082](https://arxiv.org/abs/2606.07082)
[^prox26]: Ma. Proximity over Strength in On-Policy Distillation: Evidence from Teacher Swaps in Code and Math. arXiv 2026. [arXiv:2611.38593](https://arxiv.org/abs/2611.38593)
[^ttsopd26]: Towards Understanding On-Policy Distillation through the Lens of Test-Time Scaling. arXiv 2026. [arXiv:2608.11829](https://arxiv.org/abs/2608.11829)
[^sparseopd26]: Yu et al. Dense Supervision, Sparse Updates: Understanding On-Policy Distillation. arXiv 2026. [arXiv:2606.13657](https://arxiv.org/abs/2606.13657)
[^crosscoder26]: Sparse Crosscoders for Mechanistic Analysis of On-Policy Distillation. arXiv 2026. [arXiv:2609.35210](https://arxiv.org/abs/2609.35210)
[^rethink2]: Rethinking On-Policy Distillation II: One Training Example. arXiv 2026. [arXiv:2609.04172](https://arxiv.org/abs/2609.04172)
[^opdsurvey26]: A Formula-Driven Survey and Research Agenda for On-Policy Distillation. arXiv 2026. [arXiv:2606.22793](https://arxiv.org/abs/2606.22793)
[^cross26]: Lu et al. What Does Cross-Source On-Policy Distillation Transfer? arXiv 2026. [arXiv:2612.06556](https://arxiv.org/abs/2612.06556)
[^tstrat26]: Transfer-Stratified On-Policy Distillation. arXiv 2026. [arXiv:2610.05974](https://arxiv.org/abs/2610.05974)
[^recovery26]: Adhikari et al. Recovery, Transfer and Forgetting with On-Policy Distillation. arXiv 2026. [arXiv:2612.13544](https://arxiv.org/abs/2612.13544)
[^gammaopd26]: GammaOPD. arXiv 2026. [arXiv:2609.16937](https://arxiv.org/abs/2609.16937)
[^onepct26]: 1% of Tokens Can Be Enough. arXiv 2026. [arXiv:2609.24432](https://arxiv.org/abs/2609.24432)
[^unbiasedtopk26]: Unbiased Top-k Estimation. arXiv 2026. [arXiv:2609.34447](https://arxiv.org/abs/2609.34447)
[^sampledrkl26]: A Token-Level Analysis of Sampled-Token Reverse-KL OPD. arXiv 2026. [arXiv:2608.25643](https://arxiv.org/abs/2608.25643)
[^posbias26]: On the Position Bias of On-Policy Distillation. arXiv 2026. [arXiv:2606.22600](https://arxiv.org/abs/2606.22600)
[^semi26]: Zhao et al. When Do We Need On-Policy Distillation? Distilling on Offline Student Rollouts Is Often Better. arXiv 2026. [arXiv:2610.11291](https://arxiv.org/abs/2610.11291)
[^ropd26b]: Hu et al. Teaching a Moving Student: Rethinking the Curriculum of On-Policy Distillation (R-OPD). arXiv 2026. [arXiv:2609.25048](https://arxiv.org/abs/2609.25048)
[^stopd26]: STOPD: Unbiased Truncated On-Policy Distillation. arXiv 2026. [arXiv:2610.21337](https://arxiv.org/abs/2610.21337)
[^mpopd26]: Chen et al. Proposing Better Rollouts for On-Policy Distillation (MPOPD). arXiv 2026. [arXiv:2610.36477](https://arxiv.org/abs/2610.36477)
[^eos26]: Yang et al. When EOS Tokens Disagree. arXiv 2026. [arXiv:2609.20511](https://arxiv.org/abs/2609.20511)
[^stable26]: Luo et al. Demystifying OPD / Stable-OPD. arXiv 2026. [arXiv:2604.08527](https://arxiv.org/abs/2604.08527)
[^encore26]: Fei et al. Why Use Rollouts Only Once? Encore: Efficient On-Policy Distillation with Anchored Rollout Reuse. arXiv 2026. [arXiv:2612.20324](https://arxiv.org/abs/2612.20324)
[^revo26]: Yang et al. REVO: Rollout-Efficient Off-Policy Distillation via Variance-Guided Reuse. arXiv 2026. [arXiv:2609.37500](https://arxiv.org/abs/2609.37500)
[^esr26]: Zhou et al. Less is More (ESR). arXiv 2026. [arXiv:2605.27028](https://arxiv.org/abs/2605.27028)
[^topd26b]: Zhang et al. Are Full Rollouts Necessary for On-Policy Distillation? (TOPD / POPD). arXiv 2026. [arXiv:2605.31490](https://arxiv.org/abs/2605.31490)
[^sh26]: Rethinking Supervision Scaling in On-Policy Distillation (SH-OPD). arXiv 2026. [arXiv:2611.20687](https://arxiv.org/abs/2611.20687)
[^crater26]: Jiang, Fang, Yu. Right, Wrong, or Unfinished: A Competing Risks Framework for Language-Model Reasoning under Token Budgets (CRATER). arXiv 2026. [arXiv:2611.05860](https://arxiv.org/abs/2611.05860)
[^passcross26]: Yang. When Pass@k Crossovers Are Real—and Why. arXiv 2026. [arXiv:2609.22547](https://arxiv.org/abs/2609.22547)
[^simpleopd26b]: Simple-OPD. arXiv 2026. [arXiv:2608.06802](https://arxiv.org/abs/2608.06802)
[^unmask26]: Unmasking On-Policy Distillation. arXiv 2026. [arXiv:2605.10889](https://arxiv.org/abs/2605.10889)
[^sparsedense26]: When Sparse Reward Meets Dense Distillation. arXiv 2026. [arXiv:2609.34849](https://arxiv.org/abs/2609.34849)
[^o3pd26]: Han et al. Order-Only On-Policy Distillation (O³PD). arXiv 2026. [arXiv:2611.02112](https://arxiv.org/abs/2611.02112)
[^binaryopd26]: BinaryOPD: Direction Matters More Than Magnitude in On-Policy Distillation. arXiv 2026. [arXiv:2609.33791](https://arxiv.org/abs/2609.33791)
[^topd26]: Trust Region Policy Distillation (TOP-D). arXiv 2026. [arXiv:2607.04751](https://arxiv.org/abs/2607.04751)
[^eopd26]: Entropy-Gated On-Policy Distillation (EOPD). arXiv 2026. [arXiv:2603.07079](https://arxiv.org/abs/2603.07079)
[^resopd26]: ResOPD. arXiv 2026. [arXiv:2610.04882](https://arxiv.org/abs/2610.04882)
[^erropd26]: ErrOPD. arXiv 2026. [arXiv:2605.08737](https://arxiv.org/abs/2605.08737)
[^tsopsd26]: Yang et al. Internalize the Temperature: On-Policy Self-Distillation as Policy Reheater for Reinforcement Learning (TS-OPSD). EMNLP 2026 Findings. [arXiv:2606.00755](https://arxiv.org/abs/2606.00755)
[^taopd26]: Wang et al. Not All Disagreement Is Learnable: Token Teachability in On-Policy Distillation (TA-OPD). arXiv 2026. [arXiv:2605.26844](https://arxiv.org/abs/2605.26844)
[^tisd26]: Lee et al. On-Policy Self-Distillation with Trajectory Intervention (TISD). arXiv 2026. [arXiv:2609.30878](https://arxiv.org/abs/2609.30878)
[^cdopd26b]: Chen et al. Causally De-duplicated On-Policy Distillation (CD-OPD). arXiv 2026. [arXiv:2612.08461](https://arxiv.org/abs/2612.08461)
[^wft26]: When to Follow the Teacher in On-Policy Distillation. arXiv 2026. [arXiv:2610.31563](https://arxiv.org/abs/2610.31563)
[^scout26]: Huang et al. On the Off-Policy Teacher in On-Policy Distillation (SCOUT). arXiv 2026. [arXiv:2609.38360](https://arxiv.org/abs/2609.38360)
[^spta26]: Zhang et al. Meet Students Where They Are: Student-Prefix Teacher Adaptation (SPTA). arXiv 2026. [arXiv:2611.03133](https://arxiv.org/abs/2611.03133)
[^ropd26]: Hong et al. ROPD: Rubric-Based On-Policy Distillation. arXiv 2026. [arXiv:2605.07396](https://arxiv.org/abs/2605.07396)
[^omniopd26]: Zhou et al. OmniOPD: Logit-Free On-Policy Distillation via Speculative Verification. arXiv 2026. [arXiv:2606.01476](https://arxiv.org/abs/2606.01476)
[^opsd26]: Zhao et al. On-Policy Self-Distillation (OPSD). ICML 2026. [arXiv:2601.18734](https://arxiv.org/abs/2601.18734)
[^sdpo26]: Hübotter et al. Self-Distillation Policy Optimization (SDPO). ICML 2026. [arXiv:2601.20802](https://arxiv.org/abs/2601.20802)
[^mincpsd26]: Li et al. MinCPSD: Minimal Contrastive On-Policy Self-Distillation. arXiv 2026. [arXiv:2612.17933](https://arxiv.org/abs/2612.17933)
[^nooverwrite26]: Learning without Overwriting. arXiv 2026. [arXiv:2610.05200](https://arxiv.org/abs/2610.05200)
[^oprd26]: Yang et al. OPRD: On-Policy Representation Distillation. arXiv 2026. [arXiv:2606.06021](https://arxiv.org/abs/2606.06021)
[^ctcov26]: Hou et al. Rethinking Cross-Tokenizer On-Policy Distillation: Coverage vs. Reliability. arXiv 2026. [arXiv:2610.08448](https://arxiv.org/abs/2610.08448)
[^yue25]: Yue et al. Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? NeurIPS 2025. [arXiv:2504.13837](https://arxiv.org/abs/2504.13837)
[^leash25]: Why RLVR May or May Not Escape Its Origin (The Invisible Leash). arXiv 2025. [arXiv:2507.14843](https://arxiv.org/abs/2507.14843)
[^seqjoint26]: Li et al. Sequential Beats Joint: On the Interplay between On-Policy Distillation and RLVR. EMNLP 2026 Findings. [arXiv:2609.04108](https://arxiv.org/abs/2609.04108)
[^rlbefore26]: Dong et al. RL Starts before RL: On-Policy Distillation for Better Reinforcement Learning. arXiv 2026. [arXiv:2609.28145](https://arxiv.org/abs/2609.28145)
[^synergy26]: Acikgoz et al. Understanding the Synergy between SFT, RLVR, and OPD in LLM Post-Training. arXiv 2026. [arXiv:2609.31900](https://arxiv.org/abs/2609.31900)
[^opdbeforerl26]: OPD Before RL: Warm-Starting Rubric-Based RL with On-Policy Distillation. arXiv 2026. [arXiv:2610.02781](https://arxiv.org/abs/2610.02781)
[^rankinv26]: SFT Overtraining Predicts Rank Inversion via Entropy Collapse Under RLVR. arXiv 2026. [arXiv:2606.18487](https://arxiv.org/abs/2606.18487)
[^quagmire25]: Quagmires in SFT-RL Post-Training. arXiv 2025. [arXiv:2510.01624](https://arxiv.org/abs/2510.01624)
[^goodSFT26]: Good SFT Optimizes for SFT, Better SFT Prepares for RL. arXiv 2026. [arXiv:2602.01058](https://arxiv.org/abs/2602.01058)
[^sftlongtail26]: Long-Tail Method Coverage in SFT vs. RL Generalization. arXiv 2026. [arXiv:2611.14912](https://arxiv.org/abs/2611.14912)
[^prorl25]: Liu et al. ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models. arXiv 2025. [arXiv:2505.24864](https://arxiv.org/abs/2505.24864)
[^brorl25]: BroRL: Scaling Reinforcement Learning via Broadened Exploration. arXiv 2025. [arXiv:2510.01180](https://arxiv.org/abs/2510.01180)
[^outcomesrl26]: Yang. What Outcome RL Buys: Finishing, Reliability, Rarely Reach. arXiv 2026. [arXiv:2610.34894](https://arxiv.org/abs/2610.34894)
[^hackgeom26]: Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry. arXiv 2026. [arXiv:2612.24033](https://arxiv.org/abs/2612.24033)
[^he25]: He, Cao. Understanding Post-Training Structural Changes in Large Language Models. arXiv 2025. [arXiv:2509.17866](https://arxiv.org/abs/2509.17866)
[^jin25]: Jin et al. RL Fine-Tuning Heals OOD Forgetting in SFT. arXiv 2025. [arXiv:2509.12235](https://arxiv.org/abs/2509.12235)
[^rpsft26]: Jin et al. Rotation-Preserving Supervised Fine-Tuning (RPSFT). ICML 2026 CATS. [arXiv:2605.10973](https://arxiv.org/abs/2605.10973)
[^pion26]: Shi et al. Pion: A Spectrum-Preserving Optimizer via Orthogonal Equivalence Transformation. NeurIPS 2026. [arXiv:2605.12492](https://arxiv.org/abs/2605.12492)
[^poetx26]: Qiu et al. POET-X: Scalable Orthogonal Equivalence Training. ICML 2026. [arXiv:2603.05500](https://arxiv.org/abs/2603.05500)
[^zhu25]: Zhu et al. The Path Not Taken: RLVR Provably Learns Off the Principals. arXiv 2025. [arXiv:2511.08567](https://arxiv.org/abs/2511.08567)
[^spcurse26]: Wu et al. Sparsity Curse: Understanding RLVR Model Parameter Space from Model Merging. KDD 2026. [arXiv:2606.18521](https://arxiv.org/abs/2606.18521)
[^dots26]: Yuan et al. Decouple before Integration: Test-time Synthesis of SFT and RLVR Task Vectors (DoTS). arXiv 2026. [arXiv:2605.00610](https://arxiv.org/abs/2605.00610)
[^dft26]: Wu et al. On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification (DFT). ICLR 2026. [arXiv:2508.05629](https://arxiv.org/abs/2508.05629)
[^fishersparse26]: Understanding LLM Parameter Update Sparsity through the Lens of Fisher Information. arXiv 2026. [arXiv:2609.36262](https://arxiv.org/abs/2609.36262)
[^elhage22]: Elhage et al. Toy Models of Superposition. Transformer Circuits Thread 2022. [Transformer Circuits](https://transformer-circuits.pub/2022/toy_model/index.html)
[^liu25]: Liu, Liu, Gore. Superposition Yields Robust Neural Scaling. arXiv 2025. [arXiv:2505.10465](https://arxiv.org/abs/2505.10465)
[^chen26]: Chen, Zhu, Wang. Unifying and Beyond the Theory of Pervasive Capability Degradation in LLM Post-training SFT from Feature Interference. arXiv 2026. [arXiv:2611.05003](https://arxiv.org/abs/2611.05003)
[^wasilewski26]: Wasilewski et al. Sparsity, Superposition, and Forgetting: A Mechanistic Study of Representation Retention in Continual Learning. arXiv 2026. [arXiv:2606.20431](https://arxiv.org/abs/2606.20431)
[^welch26]: Borobia, Seguí-Mas, Tormo-Carbó. Near-Floor Geometry Is Generic: Leverage Dispersion in Trained Overcomplete Codes. arXiv 2026. [arXiv:2605.01192](https://arxiv.org/abs/2605.01192)
[^mechforget26]: Mechanistic Origins of Catastrophic Forgetting. arXiv 2026. [arXiv:2605.28860](https://arxiv.org/abs/2605.28860)
[^sftconflict26]: SFT Conflicts, RL Coexists. arXiv 2026. [arXiv:2608.03573](https://arxiv.org/abs/2608.03573)
[^rlrazor25]: Shenfeld, Pari, Agrawal. RL's Razor: Why Online Reinforcement Learning Forgets Less. ICLR 2026. [arXiv:2509.04259](https://arxiv.org/abs/2509.04259)
[^dd26]: Piskorz, Berthon, van der Schaar. On-Policy or Off-Policy Learning? A Systematic Study of Distillation Dynamics. arXiv 2026. [arXiv:2609.35259](https://arxiv.org/abs/2609.35259)
[^opdarena26]: OPDArena. arXiv 2026. [arXiv:2610.25651](https://arxiv.org/abs/2610.25651)
[^retention26]: Retention-Aware Post-Training Hyperparameter Selection. arXiv 2026. [arXiv:2611.34579](https://arxiv.org/abs/2611.34579)
[^rofin26]: Rofin, Varre, Flammarion. (How) Learning Rates Regulate Catastrophic Overtraining. COLM 2026. [arXiv:2604.13627](https://arxiv.org/abs/2604.13627)
[^deafening26]: Han, Song, Park. A Deafening Silence: Catastrophic Forgetting Lives in the Output Embeddings of Tokens the Data Never Speaks. arXiv 2026. [arXiv:2610.09835](https://arxiv.org/abs/2610.09835)
[^mccandlish18]: McCandlish et al. An Empirical Model of Large-Batch Training. arXiv 2018. [arXiv:1812.06162](https://arxiv.org/abs/1812.06162)
[^cbs25]: Merrill et al. Critical Batch Size Revisited. arXiv 2025. [arXiv:2505.23971](https://arxiv.org/abs/2505.23971)
[^cbsrl26]: Bansal, Mohri, Abreu, Alvarez-Melis, Kakade. Critical Batch Size for LLM Policy Optimization. arXiv 2026. [arXiv:2612.07110](https://arxiv.org/abs/2612.07110)
[^gradcap26]: From Gradients to Capabilities. arXiv 2026. [arXiv:2610.02179](https://arxiv.org/abs/2610.02179)
[^mols26]: Wen et al. MoLS: Module-wise Learning Rate Scaling via Gradient SNR. arXiv 2026. [arXiv:2605.05794](https://arxiv.org/abs/2605.05794)
[^noneucgns26]: Non-Euclidean Gradient Noise Scales. arXiv 2026. [arXiv:2602.03001](https://arxiv.org/abs/2602.03001)
[^varrlvr26]: Variance-Aware Baselines and Adaptive Learning Rates for RLVR. arXiv 2025. [arXiv:2511.23310](https://arxiv.org/abs/2511.23310)
[^ownval26]: Every Batch Is Its Own Validation Set. arXiv 2026. [arXiv:2610.00436](https://arxiv.org/abs/2610.00436)
[^zhang24]: Zhang et al. Why Transformers Need Adam: A Hessian Perspective. arXiv 2024. [arXiv:2402.16788](https://arxiv.org/abs/2402.16788)
[^wen24]: Wen et al. Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective. arXiv 2024. [arXiv:2410.05192](https://arxiv.org/abs/2410.05192)
[^kfac26]: Jin. What Predicts Forgetting Across Optimizers? General-Text K-FAC Fisher Norm. arXiv 2026. [arXiv:2612.02912](https://arxiv.org/abs/2612.02912)
[^powerlines25]: Bergsma et al. Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training. arXiv 2025. [arXiv:2505.13738](https://arxiv.org/abs/2505.13738)
[^muoncbs25]: Sato et al. Convergence Bounds for Muon and Critical Batch Size Scaling. arXiv 2025. [arXiv:2507.01598](https://arxiv.org/abs/2507.01598)
[^malladi23]: Malladi et al. A Kernel-Based View of Language Model Fine-Tuning. ICML 2023. [arXiv:2210.05643](https://arxiv.org/abs/2210.05643)
[^ren25]: Ren, Sutherland. Learning Dynamics of LLM Finetuning. ICLR 2025. [arXiv:2407.10490](https://arxiv.org/abs/2407.10490)
[^rldyn26]: Learning Dynamics in RL Post-Training. arXiv 2026. [arXiv:2601.04670](https://arxiv.org/abs/2601.04670)
[^linft26]: Linearization Explains Fine-Tuning. arXiv 2026. [arXiv:2602.08239](https://arxiv.org/abs/2602.08239)
[^earlystop26]: LLM Fine-Tuning Early Stopping Theory. arXiv 2026. [arXiv:2602.13942](https://arxiv.org/abs/2602.13942)
[^gustafson68]: Gustafson. The Angle of an Operator and Positive Operator Products. Bulletin of the AMS 1968. [DOI:10.1090/S0002-9904-1968-11974-3](https://doi.org/10.1090/S0002-9904-1968-11974-3)
[^minillm23]: Gu et al. MiniLLM: Knowledge Distillation of Large Language Models. ICLR 2024. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)
[^gkd23]: Agarwal et al. On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (GKD). ICLR 2024. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)
[^distillm24]: Ko et al. DistiLLM: Towards Streamlined Distillation for Large Language Models. ICML 2024. [arXiv:2402.03898](https://arxiv.org/abs/2402.03898)
[^qwen3tech25]: Qwen Team. Qwen3 Technical Report. arXiv 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
[^dropd26]: Dr. OPD: High-Rollout On-Policy Distillation. arXiv 2026. [arXiv:2609.38025](https://arxiv.org/abs/2609.38025)
[^rocktok26]: Rock Tokens in On-Policy Distillation. arXiv 2026. [arXiv:2605.09253](https://arxiv.org/abs/2605.09253)
[^iwsft25]: Qin, Springenberg. Supervised Fine Tuning on Curated Data is Reinforcement Learning (and can be improved) (iw-SFT). arXiv 2025. [arXiv:2507.12856](https://arxiv.org/abs/2507.12856)
[^idft26]: Towards On-Policy SFT: Distribution Discriminant Theory and its Applications in LLM Training. arXiv 2026. [arXiv:2602.12222](https://arxiv.org/abs/2602.12222)
[^opsft26]: Zhao et al. On-Policy Supervised Fine-Tuning for Efficient Reasoning. arXiv 2026. [arXiv:2602.13407](https://arxiv.org/abs/2602.13407)
[^openthoughts25]: Guha et al. OpenThoughts: Data Recipes for Reasoning Models. arXiv 2025. [arXiv:2506.04178](https://arxiv.org/abs/2506.04178)
[^rep26]: Kopiczko et al. Data Repetition Beats Data Scaling in Long-CoT Distillation. arXiv 2026. [arXiv:2602.11149](https://arxiv.org/abs/2602.11149)
[^octo25]: Wang et al. OctoThinker: Mid-training Incentivizes Reinforcement Learning Scaling. arXiv 2025. [arXiv:2506.20512](https://arxiv.org/abs/2506.20512)
[^midbridge25]: Liu et al. Midtraining Bridges Pretraining and Posttraining Distributions. arXiv 2025. [arXiv:2510.14865](https://arxiv.org/abs/2510.14865)
[^budgetalloc26]: Wang et al. Scaling Near-Optimal SFT-RL Annotation Budget Allocation from Small to Large LLMs. arXiv 2026. [arXiv:2609.01573](https://arxiv.org/abs/2609.01573)
[^forgetscale25]: Béthune, Grangier, Busbridge, Gualdoni, Cuturi, Ablin. Scaling Laws for Forgetting during Finetuning with Pretraining Data Injection. arXiv 2025. [arXiv:2502.06042](https://arxiv.org/abs/2502.06042)
[^mapforget25]: Harmon, Hochlehnert, Bethge, Prabhu. Mapping Post-Training Forgetting in Language Models at Scale. arXiv 2025. [arXiv:2510.17776](https://arxiv.org/abs/2510.17776)
