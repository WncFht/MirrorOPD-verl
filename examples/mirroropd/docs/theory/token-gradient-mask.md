# 任意 token mask 的梯度效用

本文在固定 rollout 历史上建模非连续的 token loss mask：**保留完整 causal context，只选择哪些预测位置接受监督。** 文献依据先见[预训练、梯度选择与蒸馏调研](../literature/learning-signal/token-gradient-selection.md)；这里推导精确对象、可训练目标和低成本近似，不报告 Qwen 上已验证的收益。接入合同及待验收项见[工程提案](../../.agents/notes/proposed/architecture/2026-12-02-梯度效用TokenMask.md)。

阅读顺序：[目标](#固定轨迹上的目标) → [选择准则](#从目标改善推出选择准则) → [近似计算](#怎样避免逐-token-全参数-backward) → [训练目标](#mask-怎样变成普通可训练目标) → [验证](#怎样检验算法是否选对)。

## 固定轨迹上的目标

对一个 logical optimizer batch 的所有有效 response 预测位置编号 $i=1,\ldots,N$。$h_i=(x,y_{<i})$ 是冻结采样历史；$p_\theta(\cdot\mid h_i)$ 是当前 student，$q_i$ 是固定 teacher target。当前 Qwen 的 `mirror/mdpo`、$\eta=1$、full-vocab、future=none 设置对应

$$
\ell_i(\theta)=D_{\mathrm{KL}}(p_\theta(\cdot\mid h_i)\Vert q_i),
\quad L_B(\theta)=\frac1N\sum_i\ell_i(\theta),
\quad g_i=\nabla_\theta\ell_i(\theta).
$$

这里 $\eta$ 是镜像目标参数，与 optimizer learning rate 无关。目标是 conditional KL 的固定状态经验平均，不对生成历史的概率求导；它不是完整 sequence KL 的无偏 policy gradient，详见[固定前缀计算图](fixed-prefix.md)。每个“token 梯度”是该预测位置的**完整词表损失对共享模型参数的梯度**，不是实际采样 token 的 NLL 梯度。

令 $m_i\in\{0,1\}$、$K=\sum_i m_i$。未选位置的 token ID 仍保留，因此后面的 $h_j$ 不变。$m_i=0$ 只取消该位置的直接 loss；该 token 的 embedding、hidden 以及注意力计算仍可能经后续位置收到梯度。不能删除中间 token 后拼接输入，也不能把 mask=0 解释为该位置不参与模型计算。

```mermaid
flowchart LR
  A[完整采样轨迹] --> B[固定 causal histories]
  B --> C[逐位置 RKL 与梯度效用特征]
  C --> D[跨 prompt 参考与预算选择]
  D --> E[detach token loss mask]
  B --> F[完整上下文 Transformer]
  E --> G[选择输出监督行]
  F --> G
  G --> H[普通加权 RKL backward]
```

### 全局梯度必须指定目标

设参考目标为 $J(\theta)$、$G=\nabla J(\theta)$。至少有三种不同问题：

- $J=L_B$：保留当前 full-batch OPD 的下降方向，回答“能否压缩完整监督”。
- $J=L_C$，$C$ 为独立训练 probe：回答“哪些位置能帮助其他训练样本”。这更接近可迁移效用，但 probe 仍只是训练分布的有限样本。
- $J$ 为一个独立 development 目标或多目标组合：目标随之变化，不再是纯训练共识。正式 heldout bank 和最终 benchmark 不用于选择、校准阈值或刷新 mask。

若想优化多个域的 macro loss，应先定义 $J=\sum_d\omega_d L_d$，而不是默认用 token 数加权的总梯度。这个选择改变算法；对总目标有益也不保证每个域都受益。KL probe 的下降不自动保证数学正确率和自然停止概率的改善。

## 从目标改善推出选择准则

### 一阶：为什么用内积

先考虑固定、对称半正定的预条件矩阵 $P$，令候选梯度平均为

$$
g_m=\frac1K\sum_i m_i g_i,\qquad
\theta'=\theta-\alpha P g_m.
$$

这里 $P$ 在选择与该次更新期间固定，$\alpha>0$。Taylor 展开得到

$$
J(\theta')=J(\theta)-\frac\alpha K\sum_i m_i\underbrace{g_i^\top P G}_{s_i}
+O(\alpha^2\|P g_m\|^2).
$$

因此

$$
\boxed{s_i=g_i^\top P G}
$$

是该位置对参考目标的局部一阶贡献。等价地，沿 full/reference 下降方向 $d=P G$ 更新时，$\ell_i(\theta-\epsilon d)=\ell_i(\theta)-\epsilon s_i+O(\epsilon^2)$。这种“参考更新能否降低该位置 loss”的对称解释依赖 $P=P^\top$。

当所有候选使用**同一个** $G,P$ 且 $K$ 固定时，选分数最大的 K 个位置，精确最大化上式的一阶改善项。它不保证任意有限步长后的下降，更不保证最优子集 cosine。若必须恰好保留 K 个，低分中可能包含负值；若仅允许“最多 K 个且为正”，得到的是截断正分排序。后一问题若分母仍是实际保留数，会改变平均分数的最优解，不能把固定 K 的命题直接套到可变 K。

为保持解释简单，首轮预算比较采用固定 K、训练用 $1/K$；正分不足时记录被迫保留的非正分位置数。另做 positive-only 诊断时采用固定 $1/N$ 分母，并记录实际保留数与梯度尺度，不和固定 K 混为同一实验。

### dot 与 cosine 各回答什么

$$
c_i=\frac{g_i^\top P G}{\sqrt{g_i^\top P g_i}\sqrt{G^\top P G}}
$$

是 $P$ 度量下的方向 cosine。$s_i$ 同时含幅度和方向，$c_i$ 去掉候选幅度。一个很小、方向完全一致的梯度可以有 cosine=1，贡献却很小；大梯度也可能因含自身项而获得高 dot。应把 dot、cosine、候选范数作为可区分的对照，不以“归一化总是更好”代替目标选择。

LESS 的 cosine 主要缓解序列平均梯度的长度偏好；我们这里的单位置梯度没有同一个序列均值分母。完整参数范数本身也有获取成本，不能只为 cosine 再做 N 次 backward。

### 为什么概率异常不是梯度效用的充分统计

令 $\Phi_i=\partial z_i/\partial\theta$、$\delta_i=\partial\ell_i/\partial z_i$，则 $g_i=\Phi_i^\top\delta_i$。若 $G=\sum_j\omega_jg_j$，有

$$
s_i=\sum_j\omega_j\delta_i^\top
\underbrace{\Phi_i P\Phi_j^\top}_{\text{参数响应与跨位置 kernel}}\delta_j.
$$

P/Z/R/KL/Top16 描述采样异常或概率差异，通常没有这个跨位置参数响应项；与本项目[参数响应和跨 batch 传播](2026-11-09-PAC与跨batch传播诊断.md)的区分一致。相同 KL 或同样的 logits residual，可以因为 hidden/参数 Jacobian 不同而具有相反的参考效用。这是研究新选择器的动机；不是说已有信号没有相关性，而是相关性需要在实际模型中测量，不能从概率差异大小直接推出。

### 自身项和跨 prompt 参考

若 $G=N^{-1}\sum_jg_j$，则

$$
s_i=\frac1N g_i^\top P g_i+\frac1N\sum_{j\ne i}g_i^\top P g_j.
$$

第一项不是错误，它属于当前 batch 的目标；但它不能证明该位置能帮助其他样本。仅去掉该 token 仍会保留同一回答内高度相关的近邻。实际测量应按 **prompt 身份分组**：一个 prompt 的多条回答归同组，按组划分 folds，使用其他 folds 的参考 $G_{-f(i)}$。token-mean 与 sequence-mean 的归约要先确定。

$\tilde s_i=g_i^\top P G_{-f(i)}$ 测量的是 out-of-fold 效用。各 fold 的参考不同，因此不再直接满足上面“同一个 J”的固定 K 最优化命题；选择后需用独立共同 probe 审计聚合方向。第一轮同时保留 in-batch 与 out-of-fold 分数，量化自身项带来的差异，而非默认把后者称作无偏泛化梯度。

### 单个位置分数高，不等于整组监督好

若 J 是 $\beta$-smooth，则有充分条件

$$
J(\theta-\alpha P g_m)
\le J(\theta)-\alpha G^\top P g_m
+\frac{\beta\alpha^2}{2}\|P g_m\|^2.
$$

因此即使 $G^\top P g_m>0$，步长也需满足 $\alpha<2G^\top P g_m/(\beta\|P g_m\|^2)$ 才由这个界保证下降。实际 $\beta$ 未知，不能据此直接选 Qwen learning rate。

一个二维反例说明 top-K 的局限：参考方向 $G=(1,0)$，候选 $g_1=g_2=(2,10)$、$g_3=(1,-10)$。dot 排序在 K=2 时选择 1、2，聚合方向为 (2,10)；选择 1、3 则为 (1.5,0)，与参考完全同向。前者的一阶 dot 更大，后者的 cosine 和某些曲率下的最优步长效用更好。两种目标没有矛盾。

若要控制冗余，可借鉴 Grad-Match，求

$$
\min_{w\ge0,\,\|w\|_0\le K}
\left\|P^{1/2}\left(\sum_iw_i g_i-G\right)\right\|^2
+\lambda\|w\|^2.
$$

这更接近“复现 full 更新”，但多了子集及权重求解成本。首轮不必从全 token OMP 开始，可先分块做残差选择或比较简单 top-K；不能用它的理论为简单排序背书。

### 与 ADWIN 的精确关系

对局部正定二次 surrogate，沿方向 d 优化非负步长后有

$$
U_M(d)=\frac{[G^\top d]_+^2}{2d^\top Md},\qquad
\frac{U_M(d)}{\tfrac12G^\top M^{-1}G}
=\left[\cos_M(d,M^{-1}G)\right]_+^2.
$$

任意 mask 的聚合方向 $d=P g_m$ 可代入，但单位置 dot 排序并不最大化这个比值。ADWIN 仅搜索 prefix 候选，搜索空间更小；它的 0.707 不自动成为单位置阈值。

### AdamW：先明确近似，再测真实位移

使用 $P=\mathrm{diag}((\sqrt{v}+\epsilon)^{-1})$ 可表达冻结二阶状态的预条件几何，但 AdamW 还含历史动量、当前梯度对二阶状态的影响、clipping 与 weight decay。改变 mask 后真实更新不是一般的固定线性函数。

因此先用 $P=I$ 或冻结预条件做数学诊断，再报告真实 optimizer 位移 $\Delta\theta_m$ 的参考改善 $-G^\top\Delta\theta_m$ 与实测 $J(\theta+\Delta\theta_m)-J(\theta)$。在真实 Adam 位移方向上测 $g_i^\top(-\Delta\theta)$ 只能说明该次位移降低哪些位置 loss，不能自动解释成“单独保留该 token 对 Adam 的边际影响”。比较 checkpoint 位移还应报告 decay 与 clipping。

## 怎样避免逐 token 全参数 backward

### 全参数基准：JVP 或成对 loss 差

令 $\boldsymbol\ell(\theta)=(\ell_1,\ldots,\ell_N)$、$d=P G$，对 d detach，则

$$
\boldsymbol s=J_{\boldsymbol\ell}(\theta)d.
$$

一次向量 loss 的 JVP 可以同时得到所有分数，不需要 N 次独立 backward，也不用构造 $N\times|\theta|$ Jacobian。但是获取 G 仍需参考梯度计算，forward-mode AD 要覆盖 Transformer、自定义 head、FlashAttention、FSDP/sharding。当前代码未验证这些条件；“一次 JVP”不等于“一次普通 forward”或零额外成本。

仅作小规模测量还可用中心差分：

$$
s_i\approx\frac{\ell_i(\theta+\epsilon d)-\ell_i(\theta-\epsilon d)}{2\epsilon}.
$$

在三阶光滑条件下误差为 $O(\epsilon^2)$；两次额外 forward，d、teacher、输入、mask 与 RNG 固定。BF16 的参数舍入、两次 loss 的消减误差、FSDP 参数临时改写是实际障碍，需步幅扫描和 FP32 对照，不能直接给长期训练就地扰动权重。反向嵌套自动微分也可算 mixed derivative，但会引入额外计算图与内存，适合作基准而非默认训练路径。

### 输出头解析梯度：精确的子空间对象

设某位置 logits 为 $z_i=W a_i$，$a_i\in\mathbb R^D$ 是最后隐藏状态，$W\in\mathbb R^{V\times D}$ 是独立输出投影。对归一化 p、q 的 reverse KL，

$$
\delta_i(v)=\frac{\partial\ell_i}{\partial z_i(v)}
=p_i(v)\left[\log p_i(v)-\log q_i(v)-\ell_i\right],
\qquad g_i^W=\delta_i a_i^\top.
$$

由 $\partial p(v)/\partial z(w)=p(v)(\mathbf1[v=w]-p(w))$，对 $\sum_vp(v)(\log p(v)-\log q(v))$ 求导，常数 1 的项因归一化相消，得到上述中心化残差。**不能使用 CE 的 $p-q$ 替代。** 两位置在输出头中的精确内积为

$$
\langle g_i^W,g_j^W\rangle_F
=(\delta_i^\top\delta_j)(a_i^\top a_j).
$$

只算 logits residual 的内积缺少 hidden 相似度，不等于参数梯度对齐。若参考头梯度为 $G_W$，则 $s_i^W=\delta_i^\top G_W a_i$，无需显式物化逐位置 $V\times D$ 梯度；但完整 $G_W$ 仍可能很大，其生成、通信与额外投影要计时。

单位置头梯度范数也有解析形式 $\|g_i^W\|_F=\|\delta_i\|\|a_i\|$，可以用分块标量归约获得，便于比较 head dot、head cosine 与 norm-only。

输出头空间的精确性不等于全参数精确性。若参数分为独立头与其余部分，在欧氏度量下

$$
s_i=s_i^W+\langle g_i^{\mathrm{rest}},G^{\mathrm{rest}}\rangle.
$$

遗漏项最多可由 $\|g_i^{\mathrm{rest}}\|\|G^{\mathrm{rest}}\|$ 控制，但当前未测这些范数。若 embedding 与输出头绑权，以上解析式只是 output 分支贡献，缺少相同参数通过输入分支的梯度，不能称作 tied 参数的完整梯度。冻结 Adam 的非均匀逐参数 P 也不能直接由欧氏头内积替代。

### 用双侧 sketch 获取 compact 特征

为了不存 $N\times V\times D$，取相互独立、与当前数据无关且固定种子的随机矩阵

$$
A\in\mathbb R^{V\times r_v},\quad B\in\mathbb R^{D\times r_h},
\qquad \mathbb E[AA^\top]=I_V,\quad\mathbb E[BB^\top]=I_D.
$$

例如元素独立为 $\pm1/\sqrt{r_v}$ 和 $\pm1/\sqrt{r_h}$。定义

$$
x_i=A^\top\delta_i,\quad \beta_i=B^\top a_i,\quad
\phi_i=\operatorname{vec}(x_i \beta_i^\top)\in\mathbb R^{r_v r_h}.
$$

这里 $\beta_i$ 是 projected hidden，与异常信号中的背景 $b_i=\mathbb E_q u_i$ 无关。因为两组投影独立，

$$
\mathbb E_{A,B}\langle\phi_i,\phi_j\rangle
=(\delta_i^\top\delta_j)(a_i^\top a_j)
=\langle g_i^W,g_j^W\rangle_F.
$$

对固定参考权重 $\omega_j$，$\bar\phi_C=\sum_{j\in C}\omega_j\phi_j$，估计 $\hat s_i=\langle\phi_i,\bar\phi_C\rangle$。同一套特征同时支持 batch 参考、跨 prompt folds、norm-only 对照和子集聚合审计，通信只需固定维度的参考和/计数。

这是**输出头欧氏内积的随机近似**，并非 full-parameter influence；双侧投影也不自动继承普通 iid 高维 JL 的同一维数界。其无偏结论只针对固定位置及固定参考，**经过 top-K 自适应选择后的子集效用不再因此无偏**，近零分数的符号尤其不稳。需要多个种子/维度测 sign agreement、rank correlation 和选择重合率。

如果在全部候选上能得到一致误差界 $|s_i^W-\hat s_i|\le\varepsilon$，则固定 K 的 sketch 排序相对于精确头排序，分数总和损失至多 $2K\varepsilon$；这只是在已知误差界下的代数结论，尚未给出 Qwen 上的 $\varepsilon$。

### 融入词表分块，不落盘整词表梯度

将 $r_i(v)=\log p_i(v)-\log q_i(v)$，可把投影残差改写为

$$
x_i
=\underbrace{\sum_v p_i(v)r_i(v)A_{v,:}}_{u_i^{\mathrm{sketch}}}
-\ell_i\underbrace{\sum_v p_i(v)A_{v,:}}_{v_i^{\mathrm{sketch}}}.
$$

在词表分块归约时累计两个 $r_v$ 维向量，整行 KL 得到后再中心化。这样无需先物化所有 $\delta_i$，也无需仅为减去未知的行 KL 再跑一次全词表 head。上式是归一化 p、q 下的精确代数分解；实际 fused kernel 要审计归一化、支持集修正和数值精度。

每位置特征只需 $r_v r_h$ 个数；若 N=100,000、$r_vr_h=512$，FP32 特征约 195 MiB，N=1,000,000 时约 1.91 GiB，不能笼统说内存可忽略。也可分块写 CPU、分 fold 归约，但必须计入传输时间。稠密随机投影的额外算术为约 $O(NVr_v+NDr_h)$，不是零 FLOPs；结构化 sketch 是否更快需实测，不能未经验证替换其精度结论。

## mask 怎样变成普通可训练目标

在选择参数 $\theta_0$ 下计算分数与 mask，然后冻结 m：

$$
\boxed{L_m(\theta;\theta_0)=\frac1K\sum_i
\operatorname{stopgrad}(m_i(\theta_0))\,
D_{\mathrm{KL}}(p_\theta(\cdot\mid h_i)\Vert q_i).}
$$

对当前训练参数只需普通一阶 backward；没有 N 次 backward，也不对梯度分数或 top-K 求导。每次刷新 mask 改变 surrogate，整个过程不是在优化一个已证明全局光滑的固定目标。若直接把 $g_i^\top G$ 写进训练 loss 并对其反传，就变成另一种含 Hessian 项的二阶算法，不是这里的选择器。

以等权固定预算为例：完整 rollout → teacher/scorer 输出每位置 compact 特征 → 跨 prompt 归约参考 → 排序得到 K 个 loss rows → 冻结 mask → 普通 full-vocab RKL update。prompt/padding 不进入候选，所有 rank 对 global K 和分母达成一致。某 rank 可没有被选位置而其他 rank 有，必须保持 collective 调用一致；全局 K=0 时跳过完整 optimizer step，包含 weight decay。

### reuse 与刷新

目前预算实验在 outer 开始时选一次 prefix，reuse16 固定。新算法可以先以同一节奏对齐比较，但 $s_i(\theta_0)>0$ 不保证第 16 次更新仍为正。记录 mask age、抽样重新评分的 sign/rank agreement 和独立 probe 的实际损失变化，再判断是否值得中途刷新；不先额外计算每一步的完整参考。

如果选用 EMA/上一 outer 的参考，需保存参考模型版本、采样身份及 age；它是便宜的滞后近似，不能标成当前精确梯度。

### 有意选择与保持原目标的抽样不能混同

确定性 top-K 有意改变监督权重。若目的是保持 full 目标，可取每位置 $\pi_i>0$、随机 $M_i$ 且用

$$
\widehat L(\theta)=\frac1N\sum_i
\operatorname{stopgrad}\!\left(\frac{M_i}{\pi_i}\right)\ell_i(\theta).
$$

条件于固定当前损失与保留概率，$\mathbb E[\nabla\widehat L]=N^{-1}\sum_i g_i$，即使概率由当前 detach 分数产生也成立。N 是固定 full-token 分母，不能随意改成随机保留数。确定性删除对应 $\pi_i=0$，不能被逆概率权重修复。HT 的无偏 gradient 仍不意味着 Adam 更新无偏；更高方差可能增加 clip。

在独立 Bernoulli 抽样和固定期望 token 数下，若以 $P$ 度量最小化梯度估计方差，最优概率具有 $\pi_i\propto\|P^{1/2}g_i\|$ 的截顶形式，而不是按正对齐筛选。这解释了两类目的不同：**保真抽样保护全部方向，效用选择主动偏向某些方向。**

## 怎样检验算法是否选对

第一阶段只做冻结轨迹诊断，不把所有训练消融一次铺开。使用同模型对、同 checkpoint、同 batch，保留完整生成长度；扫描相同 K，对比：

1. Full、已有 R512 prefix，以及匹配该 batch 实际 retained-token 总数的随机 mask。
2. 保留相同逐回答数量和位置分桶分布的随机 mask，分离“选择了更多后段”与“在相同区域选得更好”。
3. exact/近似梯度 norm-only、dot、cosine；in-batch 与按 prompt out-of-fold；小样本 full-parameter 基准与 head/sketch。

诊断至少报告：负分比例、dot/cosine/范数分位数，随位置的选择概率，逐回答保留数与最长未监督间隔，后段和自然 EOS 预测状态的覆盖；再测聚合 gradient cosine、幅度比、参考方向分数及实际小步 probe loss 改善。mask 的“最晚保留位置”不是 prefix length，不能复用原 prefix 统计伪装成一条截断曲线。

EOS 方面，应区分自然 EOS、评测到 cap、训练到 cap。RKL 在每个保留状态都含 EOS 这个词表维度；问题是自然结束附近的状态是否得到足够监督，不是 EOS 概率完全没有梯度。若当前 full-gradient 共识本身缺少结束状态，alignment mask 也可能继续忽略结束需求，因此应测 teacher/student EOS 概率、按位置归一化的结束状态保留率及终止校准。不要把 cap 最后一位伪造为 EOS 标签，也不把任意后缀保留写成算法的必要结构。

第二阶段才在小规模训练中固定模型对、数据、actual optimizer updates 与 teacher target，比较相同保留总量和相同总墙钟两条轴；记录 scorer/selection/teacher/head/backbone/rollout 成本。完整生成后稀疏 loss 不节省既付 rollout，普通 Transformer 对非连续 mask 通常也保留绝大部分 backbone forward/backward。效果收益与速度收益需要分别成立。

对同一批完整输入，若 U 次 reuse 的主要可省部分是输出头，以 $T_h(N)$ 和 $T_h(K)$ 表示 full/selected head 时间，则粗略净收益条件为

$$
T_{\mathrm{feature}}+T_{\mathrm{select}}+T_{\mathrm{extra\ I/O}}
< U\,[T_h(N)-T_h(K)].
$$

这只是核算关系，不是吞吐预测；实际还需计入调度、重新评分与缓存。R-prefix 物理截短输入，能同时减少 backbone 工作，所以相同 retained tokens 的非连续 mask 可能比 prefix 更慢。若它能改善质量，需要在质量—总墙钟曲线上证明值得，而不是仅展示 selected-token/s。

CPU 双精度验算脚本见`verify_token_alignment.py` (`ff7b2ecd0:examples/mirroropd/research/checks/objectives/verify_token_alignment.py`)，核对 RKL logit/头梯度、JVP/中心差分、sketch 分块恒等式和排序反例；本次 10 个种子的最大绝对误差：解析/JVP/分块恒等式小于 $2\times10^{-15}$，中心差分小于 $9\times10^{-11}$。它只核验局部代数，不代表 GPU 算子支持或真实模型 proxy 质量已经通过。
