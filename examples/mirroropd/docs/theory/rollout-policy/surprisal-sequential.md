# 累计惊讶度的序贯检验

原始累计偏差适合表示预算，但固定的 nats 阈值没有自动的误报率解释。若目标是在 teacher 自采样路径上控制任意时刻触发的概率，可以构造非负超鞅，再由 Ville 不等式确定边界。以下是候选数学构造，尚未部署；实际累计曲线及数据条件见[实验报告](../../experiments/rollout-policy/prefix-stopping/teacher-surprisal.md#cumulative-excess-comparison)。

## 原始累计量的基准

设历史为 $\mathcal F_{i-1}=(x,y_{<i})$，零假设是每步 $y_i\mid\mathcal F_{i-1}\sim q_i$，其中 $q_i$ 为未经过温度或截断变换的 teacher 条件分布。用自然对数定义

$$
e_i=-\log q_i(y_i)-H_i,\quad d_i=|e_i|,\quad
C_t=\sum_{i\le t}e_i,\quad D_t=\sum_{i\le t}d_i.
$$

全词表精确统计给出

$$
\mathbb E_q[e_i\mid\mathcal F_{i-1}]=0,\qquad
\mathbb E_q[e_i^2\mid\mathcal F_{i-1}]=\sigma_i^2.
$$

因此 $C_t$ 是鞅。令 $m_i=\mathbb E_q[|e_i|\mid\mathcal F_{i-1}]$，则 $D_t-\sum_{i\le t}m_i$ 是鞅，原始 $D_t$ 自带正漂移。正部累计 $P_t=\sum_{i\le t}\max(e_i,0)$ 的条件增量均值为 $m_i/2$。这不是 student 失配才出现的现象。

例如固定二元分布 $q=(0.99,0.01)$ 有 $H\approx0.0560$、$\sigma\approx0.4572$、$m\approx0.0910$。即使每步从这个 teacher 原样采样，1000 步的预期 $D$ 也约为 91 nats。若用 $D$ 做失配检验，需要处理这部分背景；若只把它当双侧偏差预算，可以接受背景消耗，但预算大小属于效用选择。

$H$ 和 $\sigma$ 一般不能唯一确定 $m$；精确 $m$ 需要额外的全词表绝对偏差归约。不过 Cauchy–Schwarz 给出 $m_i\le\sigma_i$，可直接用于下面的保守构造。

## 用已有 H 与方差构造累计证据

分别考虑单侧超额惊讶和双侧偏差：

$$
X_i^{(e)}=\frac{e_i}{H_i+\sigma_i},\qquad
X_i^{(d)}=\frac{|e_i|}{\sigma_i}-1.
$$

在分母非零的状态，二者都满足 $X_i\ge-1$，并且

$$
\mathbb E_q[X_i^{(e)}\mid\mathcal F_{i-1}]=0,\qquad
\mathbb E_q[X_i^{(d)}\mid\mathcal F_{i-1}]
=\frac{m_i}{\sigma_i}-1\le0.
$$

第一个下界来自 $-\log q_i(y_i)\ge0$，所以 $e_i\ge-H_i$。第二个来自绝对值非负。$\sigma_i=0$ 时，teacher 支持集上的惊讶度为常数，故 $e_i=d_i=0$，将相应退化因子设为中性 $X_i=0$。支持集外 $q_i(y_i)=0$ 的事件在零假设下不可能发生，应单独处理为无限惊讶；不能用数值下限掩盖它。

取在看到当前动作前确定的 $\lambda_i\in[0,1]$，定义

$$
M_0=1,\qquad M_t=\prod_{i=1}^t(1+\lambda_iX_i).
$$

因子非负，且

$$
\mathbb E_q[M_t\mid\mathcal F_{t-1}]
=M_{t-1}\bigl(1+\lambda_t\mathbb E_q[X_t\mid\mathcal F_{t-1}]\bigr)
\le M_{t-1}.
$$

因此 $M_t$ 是非负超鞅。$H_i$、$\sigma_i$ 可依赖当前 prefix，但必须在采样当前 token 前由同一 $q_i$ 定义；不能看完 $e_i$ 再挑本步下注强度。

固定某个 $\lambda$ 是一种选择。也可事先指定常数 $\lambda$ 的概率分布 $\pi$，用

$$
M_t^{\mathrm{mix}}=\int_0^1\prod_{i=1}^t(1+\lambda X_i)\,\pi(d\lambda).
$$

非负超鞅的固定混合仍是非负超鞅。混合减少了挑单个 $\lambda$ 的需求，但归一化、混合先验及其数值离散仍是设计选择，不存在无需目标就能推出的唯一最优方案。双侧构造使用 $\sigma$ 上界可能很保守，控制误报不等于具有足够检测能力。

## 阈值由风险含义确定

Ville 不等式给出

$$
\Pr_q\!\left(\sup_{t\ge0}M_t\ge\frac1\alpha\right)\le\alpha.
$$

故可以在 $\log M_t\ge\log(1/\alpha)$ 时停止。这里累加的是 $\sum_i\log(1+\lambda_iX_i)$，不是原始 $C_t$ 或 $D_t$。例如 $\alpha=0.05$ 对应约 2.996 的 **log 证据**边界；这只是风险到阈值的换算示例，并未选定实验超参数。直接令 $M_t=\exp(C_t)$ 一般不满足上述超鞅条件，不能照搬这个阈值。

这给出了明确决策顺序：先确定要检测单侧反常还是双侧非典型性，再确定允许的 teacher 路径误报概率 $\alpha$，最后选择有足够检测能力的归一化和下注方案。$\alpha$ 表示每条路径的风险；若要求整个 batch 或所有训练 outer 的总体误报控制，需要另外分配风险，例如预先使各路径 $\alpha_j$ 之和不超过总预算。

## 适用边界

- 零假设是 teacher 原始分布生成路径，不是答案正确，也不是 student 必须逐 token 模仿 teacher。合法的 student 解法分支也可能拒绝这个零假设。
- 这是累计统计证据，可以回落；不要求分数单调。首次越界一旦停止，未来回落不影响任意时刻的风险界。直接把 A/B 重置、重复启动新检验，会改变整体风险，需事先设计变点混合或分配风险。
- 当前轨迹的全词表统计经过有限精度计算和 FP32 存储；一致性核验不等于已认证误差界。上述严格保证适用于精确条件统计，部署前需要处理数值误差、退化状态及实际采样变换。
- 熵接近零的重复尾段可能没有新偏差，既有 C/D 可能平台，序贯检验也不保证抓到循环。重复检测与答案验证有独立作用。

基础结果可参见 Howard 等人的 [Time-uniform, nonparametric, nonasymptotic confidence sequences](https://arxiv.org/abs/1810.08240)。本页的两个因子由上述条件均值与下界直接构造，未声称它们对当前模型具有最优检测能力。
