# TIM 与离策略校正：统一符号下的算法参考

这份参考提取 TIM、IS、SC、KL 约束及 prefix/sequence 加权论文中真正改变更新的部分。按“改了什么”分类，每项给出核心公式、反向传播方式及原始来源。论文索引见[分类清单](../paper-list.md)，prefix IS 的完整条件、反例和经典 RL 背景见[专题调研](2026-11-16-prefix与sequence-IS调研.md)。

最关键的区别是：**IS 改变样本权重，SC 减去条件平均 score，KL 正则增加可微成本，mask 决定是否接受更新，执行对齐则减少分布差异的来源。** 它们可以组合，但解决的问题不同。

本页的总览图和七组分解图是按公式绘制的**合成示例**，用于解释操作，不代表训练实测或论文推荐超参数。图中分别画校正系数、gate、梯度系数或更新向量；纵轴含义随方法注明。图旁解释使用中文，图片同时保存 PNG 与可编辑 SVG。

复现全部图片：

```bash
python examples/mirroropd/research/studies/learning_signal/off_policy/plot_corrections.py
```

绘图源码见 `plot_corrections.py` (`ff7b2ecd0:examples/mirroropd/research/studies/learning_signal/off_policy/plot_corrections.py`)。

## 1. 统一符号与阅读约定

沿用项目[符号约定](../../theory/符号约定.md)。以下均在给定 prompt $x$ 下讨论，$Y_i=(a_{i1},\ldots,a_{iH_i})$ 是第 $i$ 个回答，$h_{it}=(x,a_{i,<t})$ 是当前前缀，$H_i$ 为回答长度。动作包含 EOS；工具和环境的转移由各方法自己的设置决定。

| 符号                                                     | 含义                                                                        |
| -------------------------------------------------------- | --------------------------------------------------------------------------- |
| $p=p_\theta$                                             | 当前 learner 的条件 token 分布                                              |
| $\beta$                                                  | 实际产生数据的 behavior 分布；混合版本 rollout 时随位置变化                 |
| $q_g$                                                    | 生成时那一版权重在 trainer 上的分布，用于隔离同权重 TIM                     |
| $q$                                                      | 一段优化期间冻结的 proximal / KL 参照，未必等于 $q_g$                       |
| $w_{it}=p(a_{it}\mid h_{it})/\beta(a_{it}\mid h_{it})$   | 当前 token 的完整行为比率                                                   |
| $u_{it}=p(a_{it}\mid h_{it})/q(a_{it}\mid h_{it})$       | learner 相对 proximal 参照的更新比率                                        |
| $b_{it}=q(a_{it}\mid h_{it})/\beta(a_{it}\mid h_{it})$   | 冻结行为校正，满足 $w=bu$                                                   |
| $k_{it}=q_g(a_{it}\mid h_{it})/\beta(a_{it}\mid h_{it})$ | 同权重 train/inference 校正；当 $q=q_g$ 时 $b=k$                            |
| $\psi_{it}=\nabla_\theta\log p(a_{it}\mid h_{it})$       | 参数 score                                                                  |
| $\widehat A_i$                                           | 从回答奖励计算、反向时冻结的 advantage；可依论文改成 $\widehat A_{it}$      |
| $A^\beta(h,a)=Q^\beta(h,a)-V^\beta(h)$                   | 按 behavior 继续生成的真实条件 advantage，不等同于单条回答的 $\widehat A_i$ |
| $\operatorname{sg}[z]$                                   | stop-gradient：每步可以重算，反向时视作常数                                 |
| $\lambda_{\rm reg}$                                      | KL 正则系数；$\beta$ 始终保留给行为策略                                     |

累计比率及其几何平均分别为：

$$
W_{i,<t}=\prod_{j<t}w_{ij},\qquad
W_{i,\le t}=\prod_{j\le t}w_{ij},\qquad
W_i=\prod_{j=1}^{H_i}w_{ij},\qquad
G_i=W_i^{1/H_i}.
$$

$W_{<t}$ 校正前缀，$W_{\le t}$ 校正前缀加当前动作，$W_i$ 校正整条轨迹；$G_i$ 是几何平均，不是整条轨迹的 likelihood ratio。

对总和为正的非负 batch 权重 $v_1,\ldots,v_N$，统一定义 $\operatorname{ESS}(v)=(\sum_iv_i)^2/\sum_iv_i^2$，归一化 ESS 为 $e(v)=\operatorname{ESS}(v)/N$。必须注明权重是 token 还是 sequence、原始还是截断后的权重；把所有权重变平就能提高 ESS，但这本身不证明梯度更准确。

**TIM 与 weight lag 的分解。** 用对数写最直接：

$$
\log w_{it}
=\underbrace{\log p_{it}-\log q_{g,it}}_{\text{权重版本变化}}
+\underbrace{\log q_{g,it}-\log\beta_{it}}_{\text{同权重执行差异}}.
$$

这里的概率必须对应实际 sampler。Temperature、top-p、top-k、token mask 会改变行为分布；若记录的是处理前 logprob，公式只能解释其代理比率。精确换测度还要求目标分布对 behavior 绝对连续。

### 1.1 Loss、梯度与平均方式

正文的 $\mathcal L$ 均为**最小化 loss**，$g$ 为最大化奖励的 ascent gradient。常见的 detached-weight 实现是

$$
\mathcal L_{\rm score}
=-\mathcal R\!\left[\operatorname{sg}[C_{it}\widehat A_i]\log p_{it}\right],
\qquad
g=\mathcal R[C_{it}\widehat A_i\psi_{it}].
$$

$C$ 可以是 $w$、截断权重、mask 乘权重、prefix 代理或 sequence 权重。对这个 loss，**不要再对 $C$ 求导**。PPO、GSPO、CTPO 的原始 ratio surrogate 另行注明，不自动套用 detached-score 形式。

平均方式也属于算法：

$$
\mathcal R_{\rm tok}[z]=\frac{\sum_{i,t}z_{it}}{\sum_iH_i},\qquad
\mathcal R_{\rm resp}[z]=\frac1B\sum_i\frac1{H_i}\sum_tz_{it}.
$$

它们对不同长度回答的权重不同。以下省略 prompt 外层平均；没有指定 reduction 的梯度公式只表示单位置贡献。

## 2. 总览：各方法实际改了哪里

```mermaid
flowchart TD
    A[真实 behavior beta 与 learner p 不同] --> B[减少差异来源]
    A --> C[在旧数据上修改更新]
    B --> B1[REINFORCE Zero：执行对齐]
    C --> D[乘法权重与接受规则]
    C --> E[加性 score 修正]
    C --> F[限制策略漂移]
    D --> D1[TIS / IcePop / KPop / CIS]
    D --> D2[CTPO / MinPRO：prefix 信息]
    D --> D3[GSPO / VESPO / TETPO：sequence 权重]
    E --> E1[SC / DLC]
    F --> F1[RSC：局部条件 KL]
    F --> F2[Proximal KL：未来 KL credit]
```

**RSC = SC + 条件 reverse-KL，可再组合 TIS。KPop = 用 binary KL 产生 mask。VESPO = 从辅助分布优化推导 sequence 权重形状。** 三者都出现 KL，但 KL 放置的位置、参与反向传播的变量完全不同。

### 2.1 一张图看不同规则与基线

![Token 与 sequence 校正规则、共同样本权重及 RSC 更新的总览对比](figures/is-corrections/08-comparison-atlas.png)

先看 **A、B 的曲线形状**，再看 **C 中哪些位置被放大或丢弃**；D 单独比较 RSC 的加性更新。

**A：固定 token ratio，比较局部处理规则。** 假设没有 weight lag，即 $p=q_g$，固定 sampled token 的 trainer 概率 $x=0.2$，改变 behavior 概率得到 $w=x/y$。No correction 的系数恒为 1；token IS 为 $w$；TIS 压住上尾；token MIS 在区间外置零。KPop 画报告的纯 gate，因此接受时系数为 1；CIS 用置信度相关 cap。它们都作用于给定前缀上的当前动作，尚未乘 prefix ratio。

这里 **MIS 指 masked importance sampling，不是 multiple importance sampling**。为便于对照，图中采用双侧接受区间 $[0.5,2]$：token MIS 为 $w\mathbf1[0.5\le w\le2]$；sequence MIS 为 $W\mathbf1[0.5\le W\le2]$。实际文献或代码也可能使用单侧 mask、纯 gate 或其他阈值，需按公式区别。

**B：固定完整 sequence ratio，比较回答级处理。** Sequence IS 直接使用 $W$；sequence TIS 使用 $\min(W,2)$；sequence MIS 在区间外丢掉整条回答。GSPO 曲线是长度 $H=8$ 时的 $W^{1/8}$，尚未加 PPO clipping；VESPO 曲线是正 advantage 的 $W^2e^{3(1-W)}$。TETPO 的青色点来自同一组八个回答，指数由整组 ESS 决定，不能当成一个只依赖当前 $W$ 的固定函数。B 的纵轴采用含零的 symlog 尺度。

**C：把同一 prompt 的四条等长回答交给各个方法。** 每条 8 个 token，advantage 依次为 $+1,-1,+1,-1$；各位置 sampled token 的 $p=q_g=0.2$。第一行给出原始 ratio；四种轨迹分别是小幅连续放大、单点异常、连续减小、上下交替：

$$
\begin{aligned}
\mathbf w_1&=(1.3,1.3,1.3,1.3,1.3,1.3,1.3,1.3),\\
\mathbf w_2&=(0.95,0.95,0.95,3.5,0.95,0.95,0.95,0.95),\\
\mathbf w_3&=(0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8),\\
\mathbf w_4&=(1.5,0.7,1.5,0.7,1.5,0.7,1.5,0.7).
\end{aligned}
$$

热图显示**去掉 advantage 符号和方法整体归一化常数后的 score 系数**，浅灰表示零贡献；四条回答等长，因此 GSPO 的 $1/H$ 与其他 reduction 差异只作为方法整体常数略去。它用于比较相对样本权重，不比较不同 loss 的绝对学习率或实际参数梯度范数。Prefix IS 行使用 detached $W_{\le t}$ 乘当前 score，区别于 CTPO 对累计 ratio 本身反传。GSPO 和 TETPO 的最终行包含符号相关的 PPO clip，示意区间均为 $[0.8,1.2]$；VESPO 按正负 advantage 使用对应参数。

这组输入能看出三个区别：**连续的温和 token ratio 也能积成很大的 sequence ratio；token MIS 只丢一个异常位置，sequence MIS 会丢整条；提高权重 ESS 不保证最终 PPO 梯度不被置零。** TETPO 分别画 clip 前、后两行，正是为了展示最后一点。

**D：RSC 通过实际期望更新比较。** 使用后文 RSC 图的独立二元动作例子，固定 behavior 概率 0.3、$Q(a)=a$、baseline 为 0，比较 no-IS、精确 token IS、SC、RSC 对 learner logit 的期望 ascent update。它不沿用 C 的四条轨迹，因为 SC center 与 KL 需要同一前缀下的其他动作概率，单条 rollout 的 sampled-token ratio 不足以确定它们。

这张图统一的是比较协议，而不是把各方法说成同一个目标。各方法的真实 loss、分母、stop-gradient 与 reduction 继续以下文公式为准。

## 3. 执行对齐与 token 级 IS

### 3.1 REINFORCE Zero：先对齐执行，再用不截断 token IS

**核心操作：让同权重、同前缀下 trainer 与 rollout 返回相同概率，再用 $w$ 处理剩余版本差异。** TII 对齐计算 kernel 及影响数值结果的执行路径；仅把两边 dtype 设成一样不足以得到 TII。

其 unclipped 更新可以写成：

$$
\widehat A_i=R_i-\frac1{n_{\rm resp}}\sum_jR_j,\qquad
\mathcal L_{\rm RZ}
=-\mathcal R_{\rm resp}\!\left[
\operatorname{sg}[w_{it}\widehat A_i]\log p_{it}\right].
$$

使用 group-mean baseline，不做组内标准差归一化；不加 token ratio cap，也不使用样本拒绝门控。理想对齐时 $k=1$，但训练更新后仍然可以有 $w\ne1$。它采用 token surrogate，没有加入 $W_{<t}$；因此“不截断 IS”在这里指 token 系数，不等于精确恢复整条轨迹的 on-policy 梯度。

来源：[REINFORCE Zero 原文](https://github.com/hijkzzz/REINFORCE-Zero/blob/a22153de4b8c4b47faf5bf88a598d6d54801bfc7/REINFORCE-Zero.pdf)，§2–3；[官方算法说明](https://github.com/hijkzzz/REINFORCE-Zero/blob/a22153de4b8c4b47faf5bf88a598d6d54801bfc7/ALGORITHM.md)。

### 3.2 PPO / GRPO：ratio surrogate 的符号相关 clipping

定义需要最大化的单 token payload：

$$
P_\epsilon(u,A)=\min\!\left(uA,
\operatorname{clip}(u,1-\epsilon_{\rm low},1+\epsilon_{\rm high})A\right).
$$

在 $q\ne\beta$ 的解耦形式中，可以先写：

$$
\mathcal L_{\rm PPO+corr}
=-\mathcal R\!\left[\operatorname{sg}[b_{it}]
P_\epsilon(u_{it},\widehat A_i)\right].
$$

此处对 $u$ 求导，对 $b$ 不求导。不触发 clipping 时，ascent 系数是 $bu=w$；触发 clipping 时，$A>0$ 的过大 $u$ 或 $A<0$ 的过小 $u$ 不再产生该项梯度。**这不同于把 $w$ 截断后作为 detached 系数：后者在区间外通常仍有梯度。** GRPO 另指定 group-relative advantage，原始版本按回答平均；DAPO 改用 token 平均及非对称 clip 等配方。

来源：[PPO，arXiv:1707.06347](https://arxiv.org/abs/1707.06347)，Eq. (7)；[DeepSeekMath / GRPO，arXiv:2402.03300](https://arxiv.org/abs/2402.03300)，§4；[DAPO，arXiv:2503.14476](https://arxiv.org/abs/2503.14476v2)。

### 3.3 TIS：截断 IS 系数的上尾

**核心操作：把乘在 score 前面的比率改为 $\min(w,c)$。**

$$
f_{\rm TIS}(w)=\min(w,c),\qquad
\mathcal L_{\rm TIS}
=-\mathcal R[\operatorname{sg}[f_{\rm TIS}(w)\widehat A]\log p].
$$

若 TIM correction 与 PPO 分开，则截断的是 $k=q_g/\beta$，再乘 $P_\epsilon(u,A)$；若直接对当前策略做 token IS，则截断的是 $w=p/\beta$。两种公式在有 weight lag 时不同，应注明使用哪一种。

TIS 以截断偏差换取尾部方差控制。它没有校正前缀；token、sequence TIS 的区别在于被截断的对象是 $w_{it}$ 还是 $W_i$，不能只看方法名。

来源：[Yao 等，Your Efficient RL Framework Secretly Brings You Off-Policy RL Training](https://fengyao.notion.site/off-policy-rl)；可直接核对的公式见 [RSC，arXiv:2611.21791](https://arxiv.org/abs/2611.21791v1)，§3.3，以及 [CIS，arXiv:2609.32444](https://arxiv.org/abs/2609.32444v1)，§2.2。TIS、IcePop、KPop 的原始 Notion 页面未取得可读取正文，以下公式以链接的论文、技术报告及实现为依据。

### 3.4 IcePop：区间外丢弃，而非压到边界

**核心操作：对异常 ratio 进行双侧 mask。** 要区分文献里的两种组合。

Ling/Ring 2.6 报告回顾的 IcePop Eq. (5) 是同权重 TIM gate 乘 PPO payload：

$$
M_{\rm Ice}(k)=\mathbf1[l\le k\le c],\qquad
\mathcal L=-\mathcal R_{\rm resp}[M_{\rm Ice}(k)P_\epsilon(u,\widehat A)],
\quad q=q_g.
$$

CIS 的相关工作与当前 verl 的 IS correction 路径则使用**带 ratio 的区间 mask**：

$$
f_{\rm Ice}(w)=w\mathbf1[l\le w\le c],\qquad
\mathcal L=-\mathcal R[\operatorname{sg}[f_{\rm Ice}(w)\widehat A]\log p].
$$

也可以将后式中的 $w$ 换成冻结的 $k$，作为 PPO 外层校正。报告的 gate 形式和 weighted-mask 形式应分别按式实现，不能凭名称补入或删掉一个 ratio。当前 verl 的系数置零不会自动改变 loss reduction 的有效 token 分母。

来源：[IcePop 技术博客](https://ringtech.notion.site/icepop)；[Ling and Ring 2.6，arXiv:2606.15079](https://arxiv.org/abs/2606.15079v1)，§3.2.3 Eq. (5)；[CIS](https://arxiv.org/abs/2609.32444v1)，§2.2；仓库 [rollout_corr_helper.py](../../../../../verl/trainer/ppo/rollout_corr_helper.py) 的 TIS/IcePop 分支。

![TIS 与 weighted IcePop 的 ratio 处理](figures/is-corrections/01-tis-icepop.png)

**读图：** 横轴是同权重 TIM ratio $k$，纵轴是处理后的校正系数。示例 TIS 上限为 2；weighted IcePop 接受区间为 $[0.5,2]$。输入 $k=3.5$ 时，TIS 输出 2，IcePop 输出 0。后者的 0 表示丢弃该校正贡献；若采用报告的纯 gate 形式，区间内 gate 为 1，而不是 $k$。

### 3.5 KPop：用 binary KL 产生接受区域

**核心操作：用 token 对“其余所有 token”的二元 KL 取代固定 ratio 阈值。** 令 $x=q_g(a\mid h)$、$y=\beta(a\mid h)$：

$$
d_B(x\Vert y)
=x\log\frac{x}{y}+(1-x)\log\frac{1-x}{1-y},
$$

$$
M_{\rm KPop}
=\mathbf1[d_B(x\Vert y)\le\phi]
\mathbf1[d_B(y\Vert x)\le\phi].
$$

报告用 $M_{\rm KPop}$ 替换上一节 Eq. (5) 的 $M_{\rm Ice}$；也讨论只检查一个方向的变体。mask 不求导。

因此 KPop **没有添加可微 KL loss**，也没有计算完整词表 KL；它根据 token 概率调整容许失配区域。同样的 $x/y$ 在不同置信度下可有不同 binary KL。通过二元划分观察到的 KL 小，也不意味着整个词表的 KL 小。

来源：[KPop 技术博客](https://ringtech.notion.site/kpop)；一手公式见 [Ling and Ring 2.6，arXiv:2606.15079](https://arxiv.org/abs/2606.15079v1)，§3.2.3。

![KPop 随 token 置信度变化的接受区域](figures/is-corrections/02-kpop.png)

**读图：** 固定 trainer 概率 $x$，令 rollout 概率 $y=x/k$，只绘制 $y\le1$ 的可行区域。左图是两方向 binary KL 的最大值，低于 $\phi=0.05$ 就接受；右图是对应的 0/1 gate。相同 $k=2$，$x=0.01$ 时接受，$x=0.5$ 和 $0.9$ 时拒绝。右图画的是 gate，不能当成处理后的 IS 权重。

### 3.6 CIS：对 log-odds 位移截断，得到置信度相关 cap

**核心操作：不使用统一的 ratio cap，而是对同权重引擎差异的 log-odds 位移设置统一上界。** 仍令 $x=q_g(a\mid h)$、$y=\beta(a\mid h)$：

$$
e=\operatorname{logit}(x)-\operatorname{logit}(y),\qquad
k=\frac{x}{y}=x+(1-x)e^e.
$$

将 $e^e$ 的上界设为 $1+\delta_{\rm CIS}$，得到

$$
\widetilde k
=x+(1-x)\min(e^e,1+\delta_{\rm CIS})
=\min\!\left(k,1+\delta_{\rm CIS}(1-x)\right).
$$

实际 loss 为 $-\mathcal R_{\rm resp}[\widetilde kP_\epsilon(u,\widehat A)]$，$q=q_g$，$\widetilde k$ 冻结。高置信度 token 的 ratio cap 更靠近 1；仅改上尾。CIS 处理的是 $k$，不是把整个 $p/\beta$ 无区别代入。它与 MiniMax 的 CISPO 是不同方法。

来源：[Rethinking Training–Inference Mismatch，arXiv:2609.32444](https://arxiv.org/abs/2609.32444v1)，Eq. (1)–(5)。

![CIS 的置信度相关 ratio cap](figures/is-corrections/03-cis.png)

**读图：** 示例 $\delta_{\rm CIS}=2$。$x=0.01,0.5,0.9$ 对应 cap 分别为 $2.98,2,1.2$。与 TIS 的统一 cap 相比，CIS 在高置信度处对放大比率限制更紧；它仍是连续截断，不是 KPop 那样的二元拒绝。

### 3.7 CISPO：截断权重后继续训练该 token

**核心操作：把 ratio clipping 从可微 surrogate 改成 detached 的梯度系数。**

$$
f_{\rm CISPO}(w)=\operatorname{clip}(w,l,c),\qquad
\mathcal L_{\rm CISPO}
=-\mathcal R_{\rm tok}[\operatorname{sg}[f_{\rm CISPO}(w)\widehat A]\log p].
$$

原报告用旧策略作为分母；用本页符号写成 $w$，以强调分母应是对应的数据策略。与 PPO 不同，大 ratio 不会因为对 clip 求导为零就完全失去梯度；与 IcePop 不同，区间外权重压到边界而非丢弃。$l=0$ 时退化成单侧 TIS。

来源：[MiniMax-M1，arXiv:2506.13585](https://arxiv.org/abs/2506.13585)，CISPO 算法小节及其 detached clipped-IS loss。

### 3.8 AIS：根据失配和方差在 no-IS 与 TIS 之间插值

**核心操作：用 $1-\alpha+\alpha\bar w$ 替代单一 IS 系数。**

$$
\bar w=\min(w,c),\qquad
f_{\rm AIS}(w)=1-\alpha+\alpha\bar w,\qquad \alpha\in[0,1].
$$

$\alpha=0$ 是旧数据上的无修正 score update，$\alpha=1$ 是 TIS。论文根据 batch 统计选择 $\alpha$：ESS 越差、加权 advantage 的方差越大，越倾向减弱 IS；实测失配很小时也减少修正。其规则可统一记为

$$
r_{\rm ESS}=(1+\operatorname{CV}^2(\bar w))^{-1/2},\quad
r_{\rm mis}=\min(1,\overline{|\Delta\log p|}/d_0),
$$

$$
r_{\rm var}=\max\!\left(0,
\frac{\operatorname{std}(\widehat A\bar w)/(\operatorname{std}(\widehat A)+\varepsilon)-\gamma_0}{\gamma_0}\right),
\quad
\alpha=\operatorname{clip}(r_{\rm ESS}-c_{\rm var}r_{\rm var},0,1)r_{\rm mis}.
$$

$\alpha$ 和权重均 detached。用于量化 GRPO 的具体 wrapper 时，论文也以同版 trainer / quantized sampler 的 ratio 作为校正对象；这与对完整 $w$ 插值需分清。该规则是根据统计量控制偏差—方差取舍，不是精确 prefix 校正。

来源：[AIS，arXiv:2605.13907](https://arxiv.org/abs/2605.13907v1)，Eq. (9)–(17)。

### 3.9 ALP：训练时扰动各层 hidden states，改变 ratio 的分子

**核心操作：在 trainer 各层输入加入可学习尺度的噪声，用扰动后的策略计算统一行为比率。** 对层 $\ell$、位置 $t$：

$$
\delta_t^{(\ell)}=\sigma_\ell\epsilon_t^{(\ell)},\quad
\epsilon_t^{(\ell)}\sim\mathcal N(0,I),\qquad
w^{\rm ALP}_{it}=\frac{p_{\theta,\sigma}(a_{it}\mid h_{it},\delta_{it})}{\beta(a_{it}\mid h_{it})},
$$

$$
\mathcal L_{\rm ALP}
=-\mathbb E_\delta\frac1B\sum_{i,t}P_\epsilon(w^{\rm ALP}_{it},\widehat A_i).
$$

对模型及噪声尺度优化，扰动仅在训练端使用；论文也给出 sequence ratio 变体。它试图平滑对失配敏感的训练几何，既不是把两边执行严格对齐，也不是在原有固定策略上单独换一个 IS cap。

来源：[Adaptive Layerwise Perturbation，arXiv:2603.19470v3](https://arxiv.org/abs/2603.19470v3)，§2.2、Eq. (2)–(3)。

## 4. SC 与 KL：加性修正和漂移控制

### 4.1 SC：减掉同一前缀下的平均 weighted score

**核心操作：把 $f(w)\psi$ 替换为它在 behavior 下的中心化版本。** 定义

$$
m_f(h)=\mathbb E_{a\sim\beta(\cdot\mid h)}[f(w(h,a))\psi(h,a)].
$$

SC 的单 token ascent update 是

$$
g^{\rm SC}_{it}=\widehat A_i\big[f(w_{it})\psi_{it}-m_f(h_{it})\big].
$$

no-IS 时取 $f=1$；SC+TIS 时取 $f(w)=\min(w,c)$。若给出完整条件分布，一个产生上述梯度的 loss 是

$$
\mathcal L^{\rm SC}_{it}
=-\operatorname{sg}[\widehat A_i f(w_{it})]\log p_{it}
+\operatorname{sg}[\widehat A_i]
\sum_a\operatorname{sg}[\beta(a\mid h_{it})f(w(h_{it},a))]\log p(a\mid h_{it}).
$$

center 项必须与 sampled-token 项使用**同一个 $f$**。完整无截断 IS 下 $m_w=\sum_a p_a\psi_a=0$；截断后这个恒等式一般不成立，SC 才重新起作用。

实现有两种主要估计：原 SC 用 rollout top-$k$ 加 trainer 尾部近似；RSC 用同一前缀下独立的辅助动作 Monte Carlo。辅助动作只需计算概率，不必继续生成到 reward。使用同一个动作充当其自身唯一 center 样本会把有效信号一起消掉。

SC 让 action-independent baseline 在期望中不再推动更新；它保留 behavior 的前缀和后续生成分布，不恢复整条 on-policy 梯度。

固定 $h$ 后，最直观的分解是

$$
\mathbb E_\beta[\widehat A f(w)\psi\mid h]
=\operatorname{Cov}_\beta(\widehat A,f(w)\psi\mid h)
+\mathbb E_\beta[\widehat A\mid h]m_f(h).
$$

SC 减去右边第二项，保留第一项。它中心化的是 **score 向量**，不是简单地再从所有回答的 reward 减去一个 batch 均值。

来源：[Score Centering，arXiv:2609.20807](https://arxiv.org/abs/2609.20807v1)，§4、Appendix A；[RSC](https://arxiv.org/abs/2611.21791v1)，Eq. (3)；[官方 SC 实现](https://github.com/martin-marek/score-centering)。

### 4.2 RSC：SC 上增加 learner 对 behavior 的条件 reverse-KL

**核心操作：在每个观测前缀上，为 next-token 分布增加 $\mathrm{KL}(p\Vert\beta)$ loss。** 精确 KL 形式为

$$
\mathcal L_{\rm RSC}
=\mathcal R[\mathcal L^{\rm SC}_{it}]
+\lambda_{\rm reg}\mathcal R\!\left[
\mathrm{KL}(p(\cdot\mid h_{it})\Vert\beta(\cdot\mid h_{it}))\right].
$$

KL 是完整条件分布上的量；不是只对已采到的那个 token 计算一个二元 KL。采样实现估计其梯度，未截断时

$$
\nabla_\theta\mathrm{KL}(p\Vert\beta)
=\mathbb E_{a\sim\beta}[w\log w\,\psi],
$$

其中 $+1$ 项因 $\mathbb E_p\psi=0$ 消失。论文实际允许对 KL 权重独立加 cap：

$$
g^{\rm RSC}_{it}
=g^{\rm SC}_{it}
-\lambda_{\rm reg}\widehat{\mathbb E}_{a\sim\beta}
[w^{\rm KL}\log w^{\rm KL}\,\psi],\qquad
w^{\rm KL}=\min(w,c_{\rm KL}).
$$

reward 的 $f$ 和 KL 的 cap 分开设置；有限 $c_{\rm KL}$ 下应称为论文的 capped penalty update，不再直接等同于精确 reverse-KL 梯度。

**为什么这不等于 prefix IS？** RSC 在 $h\sim\beta$ 的旧前缀上比较 $p(\cdot\mid h)$ 与 $\beta(\cdot\mid h)$，限制下一步怎么变；$W_{<t}$ 则改变哪些前缀占多少训练权重。前者通过控制漂移保持旧数据仍有参考价值，后者直接换测度。

从 KL 的链式分解也能看到差别。对同一初始 prompt、共同环境转移下的完整回答分布，有

$$
\mathrm{KL}(p(Y)\Vert\beta(Y))
=\mathbb E_{Y\sim p}\sum_tD(h_t)
=\mathbb E_{Y\sim\beta}\sum_tW_{<t}D(h_t),\qquad
D(h)=\mathrm{KL}(p(\cdot\mid h)\Vert\beta(\cdot\mid h)).
$$

RSC 的局部正则使用旧前缀上的 $D(h_t)$，没有这里的 $W_{<t}$。即使写出了右式，若对 $W_{<t}$ 停止梯度，也尚未得到完整 sequence KL 的梯度。

来源：[Regularized Score Centering，arXiv:2611.21791](https://arxiv.org/abs/2611.21791v1)，Eq. (3)–(7)、§5.2、Appendix C.3.2。group-mean baseline 的有限组修正与辅助样本独立性按原文实现。

![RSC 的 score centering 与 KL 梯度分解](figures/is-corrections/07-rsc.png)

**读图：** 取一个固定前缀，动作为 $a\in\{0,1\}$，behavior 概率 $\beta(a=1)=0.3$，条件 reward 为 $Q(a)=a$，learner 用 $p=\sigma(z)$ 参数化，故 score 为 $a-p$。这是 $f=1$、无 IS、精确条件中心化、未截断 KL 的 RSC 示例；$b_{\rm base}$ 是独立于动作的 reward baseline。

左图固定 $p=0.6$：朴素 ascent update 为 $0.12+0.3b_{\rm base}$，仅改变 baseline 就会改变更新；SC 的 $\mathbb E_\beta[(a-b_{\rm base})(\psi-\mathbb E_\beta\psi)]$ 始终为 $0.21$。设 $\lambda_{\rm reg}=1$，再减去 KL 梯度 $0.30066$，RSC 更新约为 $-0.09066$。负号表示该处 KL 拉回的力量超过 reward 推力。

右图改变当前 $p$：橙线是 $-\lambda_{\rm reg}p(1-p)(\operatorname{logit}p-\operatorname{logit}0.3)$，在 $p<0.3$ 时向上推，在 $p>0.3$ 时向下拉；绿线是它与 SC reward 更新的和。纵轴是对 **logit $z$ 的 ascent update**，不是 ratio 映射，也不是直接的概率改变量。

### 4.3 Baselines and SC：把修正写成 surrogate 的梯度

这篇主要贡献是分析 baseline、SC 和 regularized IS 的关系，而非额外增加一个命名 loss。其核心可用下面的统一形式理解：

$$
\mathcal S_f(p)
=\mathbb E_{h\sim d_\beta,\,a\sim\beta}
[A^\beta(h,a)F(w(h,a))],\qquad F'(w)=\frac{f(w)}w.
$$

例如，no-IS 对应 $F(w)=\log w$；完整 IS 对应 $F(w)=w-1$。通过条件中心化，回答 reward 可以在期望中变成 $A^\beta$，消去公共 value / baseline 的作用。改变 $f$ 就改变了 surrogate，并非所有中心化方法都在估计同一个 on-policy 梯度。

来源：[Baselines and Score Centering in Policy Gradient Estimation，arXiv:2610.22263](https://arxiv.org/abs/2610.22263v1)；上述 $F'$ 表达也见 [RSC](https://arxiv.org/abs/2611.21791v1)，Eq. (5)–(6)。

### 4.4 Origin/Evolution 与 DLC：对 clipped PPO 的实际 score 做中心化

**核心操作：把 clipping 后仍存活的 weighted score 中心化，并根据 lag 决定何时刷新。** 令 $q=q_g$，$u=p/q_g$，$M_{\rm clip}(h,a;\widehat A)$ 为给定 advantage 符号下 PPO / dual-clip 的梯度接受区域。核心更新可写成

$$
g^{\rm DLC}_{it}
=\widehat A_i\left[
M_{\rm clip,it}u_{it}\psi_{it}
-\mathbb E_{a\sim\beta}
[M_{\rm clip}(h_{it},a;\widehat A_i)u(h_{it},a)\psi(h_{it},a)]
\right].
$$

这里按论文的 $p/q_g$ payload 记号写，不能直接替换成 $p/\beta$ 并仍称为同一个算法。center 包含 clip gate，且 gate 可依 advantage 的正负不同。实现用 top-128 与尾部近似估计 center；这是对 SC 思路的 clipped-surrogate 扩展。

论文区分相对稳定的同权重数值失配与会随训练累积的 lag，并用其定义的 raw token lag ESS 控制 behavior/reference 刷新，实验阈值为 0.5。**刷新不是 IS：它通过重新采样缩短失配时间。**

来源：[On the Origin and Evolution of Training-Inference Mismatch，arXiv:2610.40945](https://arxiv.org/abs/2610.40945v1)，TIM 分解、DLC 与 ESS-refresh 小节。

### 4.5 Proximal KL：让当前 score 承担未来 KL 成本

**核心操作：用 reward advantage 减去从当前 token 开始的未来 KL credit，再乘 token IS。** $q$ 是独立冻结、周期更新的 proximal 参照：

$$
C_{it}^{(K)}=\lambda_{\rm reg}
\sum_{j=t}^{\min(H_i,t+K-1)}
\operatorname{clip}(\log u_{ij},-\epsilon_F,\epsilon_F),
$$

$$
\mathcal L_{\rm prox}
=-\mathcal R_{\rm tok}\!\left[
\operatorname{sg}[w_{it}(\widehat A_i-C_{it}^{(K)})]\log p_{it}
\right].
$$

$K$ 是未来窗口长度，窗口求和不除以 $K$；$w=p/\beta$ 与 $u=p/q$ 的分母不同。每次更新重算未来成本，但对该次 score loss 的系数停止梯度；不采用 PPO ratio clipping。

与 RSC 的区别是：RSC 直接对固定旧前缀上的条件 KL 求梯度；本法还让前面 token 为进入高 KL 的后续路径承担 credit。无窗口截断、on-policy 的 Future-KL 表达对应响应级 KL 正则的梯度；实际 token-IS、有限窗口和成本截断是其可训练近似。论文进一步分析 token 更新场的驻点，而非声称该近似等于精确 trajectory IS。

来源：[Enabling Token-wise Importance Sampling in Off-Policy RLVR with Proximal KL Regularization，arXiv:2610.18738](https://arxiv.org/abs/2610.18738v1)，Eq. (1)–(6)、Algorithm 1、Appendix D.2。

## 5. Prefix 与 sequence：改的是哪一层测度

### 5.1 精确 prefix IS：先区分被积函数依赖到哪里

给定目标 / behavior 的公共环境转移，对仅依赖前缀的量 $F(h_t)$，有

$$
\mathbb E_{h_t\sim d_p}[F(h_t)]
=\mathbb E_{h_t\sim d_\beta}[W_{<t}F(h_t)].
$$

若还依赖当前动作，权重为 $W_{\le t}$。若使用旧轨迹上的最终 reward $R(Y)$，一般仍需后缀修正，或把 reward 替换为正确的 $Q^p(h_t,a_t)$。不能因为 score 在 $t$ 时刻可计算，就断言 $R(Y)\psi_t$ 也仅依赖前缀。

作为参照，reward 不显式依赖参数、baseline 仅依赖 prompt 时，精确终局奖励梯度为

$$
\nabla_\theta J(p)
=\mathbb E_{Y\sim\beta}\!\left[
W(Y)(R(Y)-b_{\rm base}(x))\sum_t\psi_t\right].
$$

给 full-vocab 固定前缀梯度乘 $\operatorname{sg}[W_{<t}]$，只是在当前步换了 state 权重，属于半梯度；若声称优化一个随 $p$ 改变 state 分布的完整标量目标，还要处理 state 分布本身的导数。完整推导和反例见[专题调研](2026-11-16-prefix与sequence-IS调研.md)及[项目 prefix 理论](../../theory/prefix-is.md)。

### 5.2 CTPO：累计 token ratio 加位置自适应 clipping

**核心操作：把 PPO 的 $w_t$ 换成 $W_{\le t}$，并让 log-space clip 窗口随位置放宽。**

$$
l_t=\exp(-\epsilon_{\rm low}t^{\nu}),\qquad
c_t=\exp(\epsilon_{\rm high}t^{\nu}),\qquad \nu=\tfrac12\ \text{为主要设置},
$$

$$
\mathcal L_{\rm CTPO}
=-\mathcal R_{\rm resp}\!\left[
\min\!\left(W_{i,\le t}\widehat A_i,
\operatorname{clip}(W_{i,\le t},l_t,c_t)\widehat A_i\right)
\right].
$$

原文 ratio surrogate 中累计乘积参与求导：$\nabla W_{\le t}=W_{\le t}\sum_{j\le t}\psi_j$。所以它不仅给当前 token 一个 detached prefix 权重；某位置的项也会反传到此前 token。实现若改成 $-\operatorname{sg}[W_{\le t}A]\log p_t$，就换了更新场。

原文无偏 prefix identity 的条件是对应的 token advantage / 被积函数；实际训练用同一个 outcome-level group advantage 代替，并加 clipping。$\sqrt t$ 窗口来自 log-ratio 独立、同尺度时的标准差增长动机，不是长轨迹严格独立的断言。

来源：[CTPO，arXiv:2605.07331](https://arxiv.org/abs/2605.07331v1)，§3.1–3.3、最终 CTPO objective。

### 5.3 MinPRO：最小历史 token ratio 代替累计 prefix ratio

**核心操作：不用历史 ratio 的乘积，而用历史最小值作为 prefix 代理。**

$$
m_{it}^{\rm min}=\min_{j<t}w_{ij},\qquad
\widetilde W_{it}=m_{it}^{\rm min}w_{it},
$$

首 token 的空历史取中性系数 1。v2 原文的 loss 为

$$
\mathcal L_{\rm MinPRO}
=-\mathcal R_{\rm tok}\!\left[
\operatorname{sg}[\operatorname{clip}(\widetilde W_{it},l,c)]
\widehat A_i\log p_{it}\right].
$$

这里对**完整的截断系数**停止梯度，避免累计乘积及跨前缀反传。它是带 prefix 信息的有偏代理，不能把 minimum 当作真正的 likelihood ratio；也不是 $m^{\rm min}$ 乘 PPO clip。

来源：[MinPRO，arXiv:2601.22718v2](https://arxiv.org/abs/2601.22718v2)，§4.2。此处按 v2 公式整理，早期版本与二手摘要不替代该式。

### 5.4 GSPO：sequence 几何平均 ratio 进入 PPO surrogate

**核心操作：用 $G_i=W_i^{1/H_i}$ 作为一个回答共享的 ratio。**

$$
\mathcal L_{\rm GSPO}
=-\frac1B\sum_i
\min\!\left(G_i\widehat A_i,
\operatorname{clip}(G_i,l,c)\widehat A_i\right).
$$

对 $G_i$ 求导，$\nabla G_i=(G_i/H_i)\sum_t\psi_{it}$，因此其未被 clip 的 token 梯度天然带 $1/H_i$。它通过长度归一化控制 sequence 权重的尺度，但 $G_i$ 不是精确的 $p(Y_i)/\beta(Y_i)$。

来源：[Group Sequence Policy Optimization，arXiv:2507.18071](https://arxiv.org/abs/2507.18071v2)，§3。

![GSPO 的几何平均 ratio 与 clipping 后梯度](figures/is-corrections/04-gspo.png)

**读图：** 左图固定完整 sequence ratio $W$，展示不同长度 $H$ 下的 $G=W^{1/H}$；长度越大，$G$ 越靠近 1。这是同一 $W$ 的函数比较，不表示真实长回答具有相同的 $W$。右图使用示意 clip 区间 $[0.8,1.2]$，画 $A=\pm1$ 时的有符号 token score 系数，并乘以 $H$ 去掉 $1/H$ 尺度。正 advantage 在 $G>1.2$ 后梯度为零；负 advantage 在 $G<0.8$ 后为零。clip 上下界本身是分段函数的拐点。

### 5.5 VESPO：按 advantage 符号对完整 sequence 权重做软重塑

**核心操作：先计算真正的 sequence product，再用 gamma 形权重函数替代它。**

$$
W_i=\exp\!\left(\sum_t\log w_{it}\right),\qquad
\Phi_{\pm}(W)=W^{a_\pm}\exp\!\left(c_\pm(1-W)\right),
$$

$$
\mathcal L_{\rm VESPO}
=-\mathcal R_{\rm tok}\!\left[
\operatorname{sg}[\Phi_{\operatorname{sign}(\widehat A_i)}(W_i)\widehat A_i]
\log p_{it}\right].
$$

正负 advantage 可用不同 $a_\pm,c_\pm$，且 $\Phi(1)=1$。官方 loss 接口允许不同 reduction，默认 token-mean；系数在同一回答内共享，但这不自动意味着 loss 按回答平均。若实现的分母是 trainer old policy，它计算的是相对 old 的 sequence ratio；要解释为完整 behavior ratio，还需与实际 sampler 一致或另行校正。

论文从辅助 proposal 分布推导

$$
Q(Y)\propto\beta(Y)W(Y)^a e^{-cW(Y)}.
$$

这里的 KL 是选择 $Q$ 时的变分代价，**没有直接作为 $\mathrm{KL}(p\Vert\beta)$ 加到 learner loss**。原始 $W$ 是精确 trajectory ratio；重塑后的 $\Phi(W)$ 一般不是，因此实际 VESPO 更新主动改变了权重目标。它保留 sequence 信息来做方差控制，而不是无偏恢复 prefix 测度。

来源：[VESPO，arXiv:2602.10693v3](https://arxiv.org/abs/2602.10693v3)，Eq. (4)、(10)–(14)；[官方实现](https://github.com/FloyedShen/VESPO)。

![VESPO 的软权重重塑与正负 advantage 梯度系数](figures/is-corrections/05-vespo.png)

**读图：** 横轴始终是完整 sequence product $W$。示例正 advantage 用 $(a_+,c_+)=(2,3)$，负 advantage 用 $(a_-,c_-)=(3,2)$，两者都满足 $\Phi(1)=1$，但峰值分别在 $W=2/3$ 和 $1.5$。极大 ratio 的权重逐渐趋近 0，区别于 TIS 截断后维持常数。右图取 $A=+1$ 或 $-1$，展示实际 detached score 系数 $A\Phi(W)$；曲线下降不意味着应对 $\Phi$ 反向求导。

### 5.6 TETPO：以目标 ESS 选择 sequence 权重指数

**核心操作：对每个 prompt 的回答组，选择尽可能接近 1、又能满足 ESS 下限的指数。**

$$
\widetilde W_i(\gamma)
=\frac{W_i^\gamma}{\frac1{n_{\rm resp}}\sum_jW_j^\gamma},\qquad
\operatorname{ESS}(\gamma)
=\frac{(\sum_iW_i^\gamma)^2}{\sum_iW_i^{2\gamma}},
$$

$$
\gamma^*=\max\{\gamma\in[0,1]:
\operatorname{ESS}(\gamma)\ge e_0n_{\rm resp}\}.
$$

用二分求 $\gamma^*$；同 prompt 内归一化，不跨 prompt 混合。论文的实际更新还保留 PPO clip，并使用 straight-through surrogate：令 $\ell_i=\sum_t\log p_{it}$，

$$
s_i=\operatorname{sg}[\widetilde W_i(\gamma^*)]
\exp(\ell_i-\operatorname{sg}[\ell_i]),\qquad
\mathcal L_{\rm TETPO}=-\frac1B\sum_iP_\epsilon(s_i,\widehat A_i).
$$

forward 的 $s_i$ 等于归一化权重，backward 为 $s_i\sum_t\psi_{it}$。不能直接对 $W_i^{\gamma^*}$ 求导，否则会额外带入 $\gamma^*$ 和归一化导数。$\gamma=1$ 为组内 self-normalized IS；$\gamma=0$ 是旧数据上的均匀系数，不是 on-policy。tempering 不产生零权重，但最终 PPO clipping 仍可令梯度为零。

来源：[TETPO，arXiv:2610.14440](https://arxiv.org/abs/2610.14440v1)，Eq. (3)–(7)。

![TETPO 按目标 ESS 选择指数并压平回答组权重](figures/is-corrections/06-tetpo.png)

**读图：** 一个 prompt 下有八个回答，原始 sequence ratio 为 $[0.05,0.1,0.2,0.4,0.8,1.5,4,30]$。左图显示 exponent 从 0 增至 1 时，归一化 ESS 从 1 下降到约 $18.7\%$；若目标为 $75\%$，最大可行指数为 $\gamma^*\approx0.262$。右图比较三种按组均值归一化后的权重：完整指数、选定指数、全均匀。选定指数压低占主导的回答，并提高小权重回答的相对贡献。图画的是 **最终 PPO clipping 前** 的权重；它不保证 clipping 后每个回答仍有非零梯度。

### 5.7 SPIRE：partial rollout 的 segment-wise ratio

**核心操作：记录分段 behavior 版本，用 segment ratio 处理回放和部分生成。** 对 segment $s=[a_s,b_s]$，正文的局部乘积为

$$
W_i^{(s)}=\prod_{t=a_s}^{b_s}
\frac{p(a_{it}\mid h_{it})}{\beta_{it}(a_{it}\mid h_{it})}.
$$

这个量能校正给定 segment 起点后的动作分布，但单独使用时不会校正进入 segment 起点的前缀。若目标是从 prompt 开始的完整轨迹 / prefix 测度，还需要之前 segment 的累计因子。

SPIRE 正文的 segment weighting 与附录涉及完整 prefix 的推导不完全一致，不能压缩成“segment IS 自动等于 exact prefix IS”。其逐式对照、反例及 reduction 的证据边界集中见[专题调研](2026-11-16-prefix与sequence-IS调研.md)。

来源：[SPIRE，EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1613/)，segment weighting 小节及附录。

## 6. 接受规则与批次自适应：相关但不直接补 prefix

### 6.1 M2PO：按 log-ratio 二阶矩预算删除少量异常 token

**核心操作：按 $(\log w)^2$ 排序，逐步 mask 最大异常值，直到剩余受控集合满足预算。** 受控集合只包含会沿 advantage 方向推动策略远离 behavior 的 token：

$$
\mathcal T=\{(i,t):\widehat A_i>0,w_{it}>1\}
\cup\{(i,t):\widehat A_i<0,w_{it}<1\},
\qquad z_{it}=(\log w_{it})^2.
$$

在 $\mathcal T$ 内按 $z$ 从大到小排除，直到剩余均值不超过 $\tau_{M_2}$；其他 token 保留。得到 mask $M$ 后，单 token ascent 为 $M_{it}w_{it}\widehat A_i\psi_{it}$。loss 仍除以原始 token 总数，不只对存活 token 重新平均。

它约束的是 log-ratio 二阶矩，不是直接对 $w^2$ 加正则，也不是完整 prefix ratio。论文给出与 $\chi^2$ 的联系时附带 ratio 有界条件。

来源：[Prosperity before Collapse / M2PO，arXiv:2510.01161v2](https://arxiv.org/abs/2510.01161v2)，§5、Eq. (4)–(5)、Algorithm 1。

### 6.2 ENTR：用 behavior entropy 标准化 log-ratio 后 gate

**核心操作：低熵位置使用更紧的接受区域，高熵位置容许更大的 log-ratio。** 令 $\mathsf H_{\beta,it}$ 为 rollout 时保存的条件 entropy：

$$
S_{it}=\frac{(\log w_{it})^2}{\mathsf H_{\beta,it}+\varepsilon},\qquad
M_{it}=\mathbf1[S_{it}\le\tau_{\rm ENTR}],
$$

$$
\mathcal L_{\rm ENTR}
=-\mathcal R_{\rm tok}[M_{it}P_\epsilon(w_{it},\widehat A_i)].
$$

这是 entropy-scaled gate 加 PPO clip；不是把 entropy 作为 loss 加进去。需要 behavior entropy，但无需为它额外跑 learner forward。

来源：[Deconstructing Off-Policy Ratios，arXiv:2607.22186v5](https://arxiv.org/abs/2607.22186v5)，Eq. (10)–(15)。

### 6.3 LGPO：不用 IS，按当前回答 likelihood gate

**核心操作：丢弃当前 learner 已给予过高平均 likelihood 的回答，保留 score update。**

$$
\bar\ell_i=\frac1{H_i}\sum_t\log p_{it},\qquad
M_i=\mathbf1[\bar\ell_i\le\tau_{\rm LGPO}],
$$

$$
\mathcal L_{\rm LGPO}
=-\frac1B\sum_i\operatorname{sg}[M_i]\sum_t\widehat A_{it}\log p_{it}.
$$

该式按论文展示的 sequence score 和表达；接到不同 GRPO reduction 时需另行注明。方法省掉 old-policy probability 与 ratio 计算；它研究“在小更新数条件下，可否用 gate 保住稳定性”，没有恢复离策略采样的精确测度。

来源：[Is the Importance Ratio Necessary for Stable Reinforcement Learning in LLMs?，arXiv:2611.15404](https://arxiv.org/abs/2611.15404v1)，§4、Algorithm 1。

### 6.4 VCPO：ESS 控制学习率，梯度范数决定 baseline

**核心操作：不只压权重尾部，还降低不可靠 batch 的优化步幅，并减少 reward baseline 引起的方差。** 用 sequence 权重计算归一化 ESS $e_{\rm off}$，以实测近 on-policy 的 $e_{\rm on}$ 为参照：

$$
\alpha_{\rm opt,eff}
=\alpha_{\rm opt}\sqrt{e_{\rm off}/e_{\rm on}}.
$$

令 $s_i=\sum_t\psi_{it}$ 为回答 score，论文的经验 off-policy optimal baseline 为

$$
\widehat b_{\rm OPOB}
=\frac{\sum_iW_i^2\|s_i\|^2R_i}{\sum_iW_i^2\|s_i\|^2},\qquad
\widehat g=\frac1B\sum_iW_i(R_i-\widehat b_{\rm OPOB})s_i.
$$

论文用单次 backward 的分样本梯度统计形成 reward buffer 和 score buffer，再组合 baseline；并在实际配方中结合 sequence-TIS。学习率缩放、baseline、IS 截断是三个不同操作。最优 baseline 的总体推导针对 action-independent 常数；同批次估计出的 $\widehat b$ 与样本相关，不能不加条件宣称有限样本更新仍无偏。

来源：[VCPO，arXiv:2602.17616v2](https://arxiv.org/abs/2602.17616v2)，Eq. (4)–(8)、§3.4–3.5；[官方实现](https://github.com/mit-han-lab/vcpo)。

### 6.5 Let the Batch Decide / P3O：ESS 同时决定 cap 和 KL 强度

**核心操作：用 batch token 归一化 ESS $e$ 作为 IS cap，并用 $1-e$ 作为 behavior-KL 系数。** 论文的理想形式是

$$
\mathcal L_{\rm P3O}
=\mathcal R_{\rm tok}\!\left[
-\operatorname{sg}[\min(w_{it},e)\widehat A_i]\log p_{it}
+(1-e)\mathrm{KL}(p(\cdot\mid h_{it})\Vert\beta(\cdot\mid h_{it}))
\right],\quad e=\operatorname{sg}[e(\{w_{it}\})].
$$

$e\le1$，所以它的 cap 可以低于 1，而非通常 $c>1$ 的 TIS cap。论文实现在只有 sampled-token behavior logprob 时，用

$$
\widehat D_{it}=\log w_{it}+w_{it}^{-1}-1
$$

近似 KL；该标量参与求导。因为动作采自 $\beta$，它不等于精确 reverse-KL 的无偏估计，论文注明只在近策略处二阶吻合。这里采用较早 P3O 的结构并移植到 LLM；它与 RSC 共享局部 KL 控制思路，但没有 SC center。

来源：[Let the Batch Decide, On- or Off-Policy，arXiv:2605.12380v2](https://arxiv.org/abs/2605.12380v2)，Eq. (11)–(12)、Appendix A。

## 7. 经典 RL 的补充路线

### 7.1 TRPO：用局部 KL 约束控制 surrogate 的误差

核心形式为

$$
\max_p\ \mathbb E_{h\sim d_q,a\sim q}
\left[\frac{p(a\mid h)}{q(a\mid h)}A^q(h,a)\right],\qquad
\mathbb E_{h\sim d_q}\mathrm{KL}(q(\cdot\mid h)\Vert p(\cdot\mid h))\le\delta.
$$

保留旧策略 state 分布并限制策略移动，是“不用显式 prefix product 仍能构造改进算法”的经典路线。原始理论界涉及更强的 state-wise divergence 控制，实践的平均 KL 是近似；它不意味着局部 KL 等于 prefix IS。

来源：[Trust Region Policy Optimization，PMLR 37](https://proceedings.mlr.press/v37/schulman15.html)，§3–4。

### 7.2 V-trace / Retrace：截断乘积主要用于修正 value target

V-trace 定义 $\rho_t=\min(\bar\rho,w_t)$、$c_t=\min(\bar c,w_t)$，并构造

$$
v_s=V(h_s)+\sum_{t=s}^{s+n-1}
\gamma_{\rm disc}^{t-s}\left(\prod_{j=s}^{t-1}c_j\right)
\rho_t\left(r_t+\gamma_{\rm disc}V(h_{t+1})-V(h_t)\right).
$$

这里累计乘积是 value correction 的 trace，actor 再使用对应 advantage；$\bar\rho$ 会影响其 value fixed point，$\bar c$ 主要影响 trace / 收敛性质。Retrace 则对 $Q$ 的 TD residual 使用 $c_t=\lambda_{\rm trace}\min(1,w_t)$ 等安全 trace 系数。

这条路线通过 critic 和多步 return 控制离策略误差，不能把 trace 中出现乘积就等同于给 LLM full-vocab loss 乘 prefix IS。

来源：[IMPALA / V-trace，PMLR 80](https://proceedings.mlr.press/v80/espeholt18a.html)，§4；[Retrace，arXiv:1606.02647](https://arxiv.org/abs/1606.02647v2)。

### 7.3 Occupancy-ratio 方法：直接估计 state 分布比率

若能估计 $\omega(h)=d_p(h)/d_\beta(h)$，则

$$
\mathbb E_{h\sim d_p,a\sim p}[F(h,a)]
=\mathbb E_{h\sim d_\beta,a\sim\beta}
[\omega(h)w(h,a)F(h,a)].
$$

这是用边际 state ratio 替代逐轨迹 prefix product 的思路。DICE 类方法用流量守恒条件估计分布校正；它们需要额外估计器、覆盖与优化条件，不是一个无需成本的 token-IS 替代。

来源：[Breaking the Curse of Horizon，arXiv:1810.12429](https://arxiv.org/abs/1810.12429v1)；[DualDICE，arXiv:1906.04733](https://arxiv.org/abs/1906.04733v2)。

### 7.4 ACER：截断 IS 后显式补回尾部

**核心操作：不只截断大 ratio，还用当前策略下的动作期望补回被截掉的贡献。** 固定前缀，令 $F(a)$ 为需要积分的向量，例如冻结 advantage 乘 score：

$$
\mathbb E_{a\sim\beta}[w(a)F(a)]
=\mathbb E_{a\sim\beta}[\min(w(a),c)F(a)]
+\mathbb E_{a\sim p}\!\left[\left(1-\frac c{w(a)}\right)_+F(a)\right].
$$

第二项正是 TIS 丢掉的尾部。ACER 结合这个 bias-correction 思路、Retrace critic 与 trust-region 更新；它不是单纯的 clipped ratio。若动作空间允许完整求和，尾部也可做条件积分，但仍只修正当前动作，不改变旧前缀。这个恒等式解释了为什么“截断”与“无法避免偏差”之间还隔着是否补尾这一选择。

来源：[Sample Efficient Actor-Critic with Experience Replay，arXiv:1611.01224v2](https://arxiv.org/abs/1611.01224v2)，Truncated Importance Sampling with Bias Correction 小节。

## 8. 放回我们的问题：哪些东西能组合

把一个候选方案拆成五个独立问题，最容易避免名称混用：

1. **执行是否一致？** 测同权重的 $k=q_g/\beta$，REINFORCE Zero / VeXact 处理或隔离这层问题；不能用训练之后的 $w$ 单独判定 TIM。
2. **固定前缀上的动作积分是否正确？** sampled-token 的无截断 $w$ 和 full-vocab 精确求和可表达同一个条件期望；TIS 是它的截断近似。full-vocab 不是字面上的 TIS，它可以不引入 TIS 的截断偏差。
3. **baseline 是否引入额外 drift？** 检查实际 weighted score 的条件均值是否为零，再决定是否需要 SC。完整 IS / 精确条件积分的零均值恒等式，与有截断、有限词表或近似 tail 的路径应分别核对。
4. **旧前缀和旧 continuation 仍否适用？** prefix IS 改前缀权重；RSC / TRPO 限制漂移；Proximal KL 加未来成本；refresh 更新数据。仅修好 token 动作积分并不自动解决这一层。
5. **权重方差和实际目标怎么取舍？** GSPO、MinPRO、VESPO、TETPO 主动改变权重；使用它们时要保留各自的 stop-gradient、clipping 和 reduction，不能仅把所有方法统一成一个 ratio cap。

[Anatomy of Off-Policy Policy Gradient，arXiv:2610.25725](https://arxiv.org/abs/2610.25725v1) 提供一个有用的判断框架：**“当前更新是否等于 on-policy 梯度”和“其驻点是否指向正确策略”是两个问题。** KL、baseline 和 IS 可以影响后者，不能据此倒推出前者成立。

[VeXact，arXiv:2605.14220](https://arxiv.org/abs/2605.14220v2) 则提供零失配参照，用于把数值 TIM 与 surrogate 本身的偏差分开诊断。这两篇在这里作为分析工具，不额外虚构一个新的权重公式。

本页维护外部算法；MirrorOPD 的固定前缀目标与 weighted teacher 推导见[目标函数](../../theory/mirror-descent/objectives.md)，当前数值执行路径见[工程目录](../../infra/README.md)。外部论文中的 reward、behavior 与 KL reference 必须先对应到这些定义，再判断某个退化情形是否相同。
