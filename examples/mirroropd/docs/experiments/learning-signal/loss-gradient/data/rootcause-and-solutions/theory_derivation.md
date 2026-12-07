# OPD plateaus: coupled operators, loss geometry, attribution, and interventions

**Status and scope.** This is a self-contained mathematical study, dated 2026-12-07. “Exact identity” means an identity for the specified nonlinear model or probability distributions. “Linear theorem” means exact for an explicitly frozen-feature quadratic surrogate, and only locally predictive for a neural network. “Asymptotic theorem” specifies its expansion variable. Mechanistic interpretations of the supplied experiments are hypotheses unless separately identified. No new training or log reanalysis was performed.

The request calls these “five” analyses but enumerates four top-level sections. We organize them as five results: $I$ coupled rollout operators; (II) unified loss/occupancy operators; (III) three-level loss separation; (IV) quantitative attribution; $V$ five intervention coordinates.

## 0. Evidence, conventions, and what must not be inferred

The supplied experimental premises exclude **global capacity insufficiency as a universal explanation**. In particular, a same-architecture teacher parameter vector can exist while training stalls. Parameter counts alone do not establish function inclusion for different architectures, but that issue is unnecessary for the same-architecture counterevidence. These premises do not exclude local reachability, finite-time conditioning, estimator bias, regularization, or state-dependent interference.

The reported reversible Qwen forks establish opposing bank movements under the specified switches; the 18-run suite establishes pair-dependent sensitivity; fixed-occupancy P3c establishes that occupancy changes are not necessary for loss separation. Neither accuracy nor cap-hit rate follows from a conditional KL alone. We take the numerical premises as supplied, rather than claiming to have independently reproduced their extraction.

### 0.1 Local sources inspected

All paths below are relative to `/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/MirrorOPD-verl`:

- `examples/mirroropd/docs/theory/teacher-learnability.md`, especially §§7, 10, 11: local Fisher response, target-weighted spectra, and cross-bank transfer.
- `examples/mirroropd/docs/theory/distillation-geometry.md`: exact probability/logit gradients, shared-parameter interference, common free-distribution optima, and limits of coordinatewise reasoning.
- `examples/mirroropd/docs/theory/fixed-prefix.md`: current/frozen signals, action importance sampling, stop-gradient semantics, clipping, and finite-cache reuse.
- `examples/mirroropd/docs/theory/mirror-descent/objectives.md`: original teacher versus frozen proximal target versus inner fitting objective.
- `examples/mirroropd/docs/theory/rollout-policy/objectives.md`: prefix occupancy ratios, action ratios, sequence normalization, and frozen-source semigradients.

To resolve method names, we also inspected the definitions in `docs/paper/2026-12-06-rprox-renyi-paper-draft.md`, the EOPD description in `docs/paper/2026-12-07-给OPD读者的通俗推导手册.md`, and the TOP-D comparison in `docs/experiments/learning-signal/weighted-targets.md` (all under `examples/mirroropd/`). These local descriptions are definitions/evidence boundaries here, not a new independent verification of external papers.

### 0.2 Spaces and normalization

A state $h$ is a prompt plus generated prefix. Fix a finite vocabulary, compatible token semantics, finite horizon $H$, and strictly positive conditional distributions on the common support. EOS is absorbing with zero subsequent cost. Use a probability measure over states, including time in the state; multiply by $H$ when converting uniform-time averages to horizon sums. Any token/sequence normalization must be declared separately. Random sequence-length normalization is not interchangeable with fixed per-prefix weighting.

Write teacher $q_h$, student $p_{\theta,h}$, initial student $p_{0,h}$, logits $z_{\theta}(h)$, and $J_h=D_{\theta}z_{\theta}(h)$. Throughout, RKL means $D_{\mathrm{KL}}(p\Vert q)$, and FKL means $D_{\mathrm{KL}}(q\Vert p)$. The Fisher logit matrix is $A(p)=\operatorname{diag}(p)-pp^{\top}$. Teacher $q$ is not the frozen student anchor, which we call $a$.

## I. Coupled rollout-policy operators

### Theorem 1. Frozen-score train/test evolution [linear theorem]

Let $\psi_0(h,v)=\nabla_\theta\log p_{\theta,h}(v)|_{\theta_0}$, and define

\[
\mathcal H_\mu=L^2(\mu(dh)p_0(dv|h)),\quad
S_\mu\delta=\psi_0^\top\delta,\quad
S_\mu^*u=\mathbb E_{\mu p_0}[\psi_0u].
\tag{1}
\]

Each score has conditional mean zero. Work in that centered output space, or retain the unlearnable constant directions explicitly. For fixed symmetric positive definite preconditioner $M$,

\[
F_\mu=S_\mu^*S_\mu,\qquad
\mathcal K_{\mu\mu}=S_\mu M S_\mu^*,\qquad
\mathcal K_{\nu\mu}=S_\nu M S_\mu^*.
\tag{2}
\]

The cross operator maps $\mathcal H_\mu\to\mathcal H_\nu$. Its adjoint is $\mathcal K_{\mu\nu}$; it has no positive-semidefinite sign property between different spaces.

Define the fixed target function

\[
f_h=C_{p_{0,h}}\log(q_h/p_{0,h}),\quad
Q_\rho(\delta)=\tfrac12\|f_\rho-S_\rho\delta\|_\rho^2,\quad
e_\rho=f_\rho-S_\rho\delta.
\tag{3}
\]

The definition of $f$ is exact. The identification of $Q$ with nonlinear conditional KL is local: if teacher and student log-ratio perturbations are uniformly $O(\epsilon)$, with bounded requisite derivatives, then $L_\rho=Q_\rho+O(\epsilon^3)$. The initial RKL gradient satisfies the exact identity $-\nabla L_\mu(\theta_0)=S_\mu^*f_\mu$, even without a small-teacher assumption. Subsequent quadratic dynamics require the local assumptions.

Use regularization $\frac\gamma2\|M^{-1/2}\delta\|^2$, centered at the expansion anchor. Its preconditioned gradient flow is

\[
\dot\delta=M S_\mu^*e_\mu-\gamma\delta.
\tag{4}
\]

Set $B=S_\mu M^{1/2}$, $C=S_\nu M^{1/2}$, $x=M^{-1/2}\delta$, and $G=B^*B$. For arbitrary starting displacement $x_s$,

\[
x(t)=e^{-(G+\gamma I)t}x_s+
\left[\int_0^t e^{-(G+\gamma I)u}\,du\right]B^*f_\mu.
\tag{5}
\]

The integral definition covers singular $G$ and $\gamma=0$. Therefore the exact **test-bank residual of this surrogate** is

\[
\boxed{
e_\nu(t)=f_\nu-Ce^{-(G+\gamma I)t}x_s
-\mathcal K_{\nu\mu}R_t(\mathcal K_{\mu\mu})f_\mu,
}\tag{6}
\]

where

\[
R_t(\lambda)=\frac{1-e^{-(\lambda+\gamma)t}}{\lambda+\gamma},
\quad R_t(0)=t\ \text{if }\gamma=0.
\]

Proof: solve the constant-coefficient ODE for $x$; use $e^{-G u}B^*=B^*e^{-BB^*u}$. This is the desired coupled, finite-budget transfer equation, including inherited state from a previous training phase.

For $x_s=0$, the training residual is

\[
e_\mu(t)=\left[I-\mathcal K_{\mu\mu}R_t(\mathcal K_{\mu\mu})\right]f_\mu.
\tag{7}
\]

If $\mathcal K\phi_i=\lambda_i\phi_i$, $\lambda_i>0$, and $f=f_\perp+\sum c_i\phi_i$, then

\[
e_\mu(t)=f_\perp+\sum_i c_i
\underbrace{\left[\frac\gamma{\lambda_i+\gamma}
+\frac{\lambda_i}{\lambda_i+\gamma}e^{-(\lambda_i+\gamma)t}\right]}_{a_i(t)}\phi_i,
\quad
2Q_\mu(t)=\|f_\perp\|^2+\sum_i c_i^2a_i(t)^2.
\tag{8}
\]

For infinite-dimensional spaces, use spectral integrals and the closure of the range. In finite banks these are finite-dimensional spectral identities. The relevant eigenvalues are those of (B^*B) or (BB^*), **not eigenvalues of $M$ alone**. At $\gamma=0$, the slow condition is $\lambda_i(\mathcal K)t\ll1$.

### 1.1 Trust regions, actual decay, and time-dependent optimizers

The constrained problem

\[
\min_{\|x\|\le r}\tfrac12\|Bx-f\|^2
\tag{9}
\]

has KKT equation $(G+\eta I)x=B^*f$, $\eta\ge0$, $\eta(\|x\|-r)=0$. Thus ridge and a trust-region optimum coincide for an appropriate multiplier, when the KKT conditions apply. **A finite-time trajectory is not generally equivalent to a single trust-region radius**, and a Euclidean constraint on $\delta$ uses a different metric.

Euclidean L2 regularization gives $\dot\delta=M S^*e-\gamma M\delta$. Decoupled weight decay on the actual weights gives, under the simplified fixed-$M$ flow,

\[
\dot\delta=M S^*e-\gamma(\theta_0+\delta).
\tag{10}
\]

Equation (6) applies to anchor-centered decoupled decay; (10) has the additional forcing $-\gamma\theta_0$, handled by the same convolution. AdamW also has moving moments, momentum, clipping, and parameter-group choices; no fixed symmetric $M$ exactly represents all those effects. If an affine local model has $\dot x=-A(t)x+b(t)$, the exact solution uses the state-transition matrix (U(t,s)): $x(t)=U(t,0)x_s+\int_0^tU(t,s)b(s)ds$. Matrix exponentials cannot replace this by averaging noncommuting (A(t)).

### Theorem 2. Necessary and sufficient active-seesaw conditions

**Exact nonlinear, instantaneous identity.** Let $g_\rho=\nabla L_\rho(\theta)$, and let the actual update velocity be $v=-M g_\mu+d$, with $d$ encompassing drift. Then

\[
\dot L_\nu=-g_\nu^\top M g_\mu+g_\nu^\top d,\qquad
\dot L_\mu=-g_\mu^\top M g_\mu+g_\mu^\top d.
\tag{11}
\]

Consequently an instantaneous active seesaw occurs **iff**

\[
g_\nu^\top M g_\mu<g_\nu^\top d,
\qquad g_\mu^\top M g_\mu>g_\mu^\top d.
\tag{12}
\]

Without drift and for nonzero training gradient, this is exactly $g_\nu^\top M g_\mu<0$. Existence of $\theta_T$ places no restriction on the sign of this cross-gradient inner product away from $\theta_T$.

**Exact finite increment for the quadratic surrogate.** For any displacement $\Delta\delta$,

\[
\Delta Q_\rho=-\langle e_\rho,S_\rho\Delta\delta\rangle_\rho
+\tfrac12\|S_\rho\Delta\delta\|_\rho^2.
\tag{13}
\]

Thus the exact finite-budget seesaw criterion is

\[
\langle e_\nu,S_\nu\Delta\delta\rangle_\nu
<\tfrac12\|S_\nu\Delta\delta\|_\nu^2,
\qquad
\langle e_\mu,S_\mu\Delta\delta\rangle_\mu
>\tfrac12\|S_\mu\Delta\delta\|_\mu^2.
\tag{14}
\]

For nonlinear losses, replace (13) with the exact line integral $\Delta L_\rho=\int_0^1g_\rho(\theta+s\Delta\theta)^\top\Delta\theta\,ds$. The initial angle is not sufficient for an arbitrarily long fork.

For (4), the local differential form is

\[
\dot Q_\nu=-\langle e_\nu,\mathcal K_{\nu\mu}e_\mu\rangle_\nu
+\gamma\langle e_\nu,S_\nu\delta\rangle_\nu.
\tag{15}
\]

Raw training loss need not decrease under regularization; the regularized training objective does. Criteria (12) or (14) explicitly test the raw training decrease too.

### 1.2 Mechanism $a$: restricted tangent reachability, despite global realizability

Let $V_{\rm fast}$ be a specified accessible parameter subspace over the available budget, not a claim about the full architecture. For example, choose fast eigenvectors above a declared threshold, or hold backbone coordinates fixed. Define

\[
\delta_\rho^*=\arg\min_{\delta\in V_{\rm fast},\ \|\delta\|\le r}Q_\rho(\delta).
\tag{16}
\]

If the feasible set is common and convex, $\delta_A^*$ is optimal for $A$, and $\Delta=\delta_B^*-\delta_A^*$, then the KKT variational inequality gives

\[
Q_A(\delta_B^*)-Q_A(\delta_A^*)
\ge\tfrac12\|S_A\Delta\|_A^2.
\tag{17}
\]

Hence $S_A\Delta\ne0$ implies strict harm to $A$. Strict improvement on $B$ additionally requires $\delta_A^*$ not to be a $B$-minimizer. If the two optimizers differ only in an $A$-null direction, strict harm is not implied. Different numerical minimum values on different measures are possible but are **neither necessary nor sufficient** for an active seesaw; differing optimal predictions are the relevant fact.

**Explicit globally realizable example.** Let two Bernoulli states have student logits $z_1=x$, $z_2=x-y^2$, initialized at ((0,0)), and teacher logits ((b,-b)), (b>0). The literal teacher parameters $(b,\sqrt{2b})$ exist. In the frozen-$y=0$ fast model, both states share logit $x$. Its local Fisher-normalized quadratic is proportional to

\[
Q_w(x)=\tfrac12[w(x-b)^2+(1-w)(x+b)^2].
\tag{18}
\]

With $A:w=.9$, $B:w=.2$, the unconstrained fast optima are $x_A=.8b$, $x_B=-.6b$, feasible if $r\ge b$. Their minimum values are $Q_A^*=.18b^2$, $Q_B^*=.32b^2$. Switching $A\to B$ increases $Q_A$ by (.98b^2) and decreases $Q_B$ by (.98b^2); switching back reverses the signs. The common positive Fisher scale multiplies these values in the Bernoulli KL approximation.

The same example has an **exact nonlinear** counterpart: on $y=0$, FKL has unique optimum $p_w=w\sigma(b)+(1-w)\sigma(-b)$. For $w=.9$ and $w=.2$, these differ, so strict convexity in $x$ proves active switching in both directions with no small-$b$ approximation. Global teacher realizability remains intact. Here $y=0$ is an invariant zero-gradient manifold because $\partial_y z_2=-2y$; mere existence of the teacher cannot make gradient descent leave it. With a small nonzero $y$, escape is possible but can be slow. This illustrates local feature access, not a theorem that every observed plateau is a frozen-backbone failure.

Even local misspecification is unnecessary for a finite-time seesaw. With a common realizable linear target $d$, $g_A=F_A(\delta-d)$, $g_B=F_B(\delta-d)$. Two PSD Fishers can have $g_A^\top M g_B<0$: take $M=I$, $d-\delta=(1,0)$,

\[
F_A=\begin{pmatrix}1&2\\2&5\end{pmatrix},\quad
F_B=\begin{pmatrix}1&-2\\-2&5\end{pmatrix}.
\]

Both are positive definite, but the gradient inner product is $1-4=-3$. Finite-time realizable gradient flow can therefore actively worsen the other bank while still ultimately converging to the common target.

### 1.3 Mechanism $b$: erosion invisible to the training bank

The relevant training-invisible, test-visible set is

\[
\{v:S_\mu v=0,\ S_\nu v\ne0\}.
\tag{19}
\]

Vectors in $\ker S_\mu\cap\operatorname{range}S_\nu^*\setminus\{0\}$ are a sufficient subset. This intersection need not exhaust all invisible/test-visible directions: the test-gradient projection onto the training kernel is the more general diagnostic.

For $v=P_{\ker S_\mu}\delta$, pure anchor-centered decay gives $\dot v=-\gamma v$, so its learned test contribution decays as $e^{-\gamma t}S_\nu v(0)$. From (13), if the test bank is initially exactly fitted in that component, losing contribution $c$ adds $\frac12(1-e^{-\gamma t})^2\|c\|^2$. This is true forgetting with no training-bank penalty. Gradient descent alone preserves this null component for $M=I$; general preconditioning can couple Euclidean range/kernel components. In whitened coordinates the invariant null space for pure gradient flow is $\ker B$.

For a null-coordinate SDE $dv=-\gamma v\,dt+\Sigma_N^{1/2}dW_t$,

\[
\mathbb E v(t)=e^{-\gamma t}v(0),\quad
\operatorname{Cov}v(t)=\frac{1-e^{-2\gamma t}}{2\gamma}\Sigma_N
\tag{20}
\]

$with (t\Sigma_N) at (\gamma=0), for deterministic initial (v)$. The expected test quadratic adds $\frac12\operatorname{tr}(S_\nu\operatorname{Cov}(v)S_\nu^*)$. Noise may also aid feature escape, so its total effect is not universally harmful. In the exact linear model, unbiased per-example gradients have no component in a kernel shared by **every** example; null noise then requires a population/finite-bank distinction, preconditioner mixing, external drift, or evolving features. It must not be assumed automatically.

### 1.4 Mechanism $c$: endogenous occupancy, fixed points, and exposure

Let $\mathcal T(\rho)$ denote an explicitly specified finite-budget update map or a selected regularized optimum on occupancy $\rho$. An on-policy equilibrium solves

\[
\theta^*=\mathcal T(d_{\pi_{\theta^*}}).
\tag{21}
\]

The equality by itself does not prove multiplicity. Multiplicity is possible if the response/occupancy feedback is not contractive; a differentiable selected map is locally stable only if the spectral radius of $D_\rho\mathcal T\,D_\theta d\$ is below one for the corresponding iteration. Disjoint-support absorbing policies give elementary multiple-equilibrium constructions. Strict softmax support and finite horizon remove literal zero support, but can leave exponentially weak coverage and metastable finite-budget behavior. If a common teacher is realized everywhere and globally optimized without additional penalties, all direct divergences attain zero there; occupancy endogeneity does not prove an unavoidable positive global floor.

**Exact exposure identity.** For nonnegative conditional cost $c_\theta(h)$, define horizon-summed risk

\[
J_H(\pi_\theta)=\sum_{t=1}^H\mathbb E_{d_{\theta,t}}c_\theta(h_t).
\]

Then

\[
J_H(\pi_\theta)-\sum_t\mathbb E_{d_{T,t}}c_\theta
=\sum_t\int(d_{\theta,t}-d_{T,t})(h)c_\theta(h)\,dh.
\tag{22}
\]

If $0\le c\le C$, the absolute gap is at most $C\sum_t\mathrm{TV}(d_{\theta,t},d_{T,t})$. By sequential coupling,

\[
\mathrm{TV}(d_{\theta,t},d_{T,t})
\le\min\{1,\sum_{k<t}\mathbb E_{d_{T,k}}\mathrm{TV}(\pi_\theta(\cdot|h),T(\cdot|h))\}.
\tag{23}
\]

Thus a uniform average per-step action error $\epsilon$ can yield an $O(CH^2\epsilon)$ cost bound; this is an upper bound, not a universal growth law. KL costs need bounded log-ratios or another integrability bound before using $C$.

**Performance-difference identity.** For a fixed environment cost (c(h,a)), the finite-horizon identity is $J_c(\pi)-J_c(T)=\sum_t\mathbb E_{d_{\pi,t},a\sim\pi}A^T_{c,t}(h,a)$. It compares task policies under the same cost. For policy-dependent distillation cost, first freeze $c=c_\theta$ when comparing occupancies, or explicitly include its parameter dependence. Teacher-bank KL does not bound task accuracy without margins/reward assumptions and coverage. EOS, formatting, and cap-hit changes can mediate the observed accuracy collapse, but the reported bank metrics do not uniquely identify that mediation.

## II. One equation for rollout occupancy and loss

### Theorem 3. Effective state measure and cross-state geometry [exact identities]

For a differentiable fixed-state objective

\[
\mathcal L_{\mu,\ell}(\theta)=\mathbb E_{h\sim\mu}\phi(\ell_h(z_\theta(h))),
\]

assume differentiation under the integral is valid. Write $g_{\ell,h}=\nabla_z\ell_h$, $\hat g_{\ell,h}=g_{\ell,h}/\|g_{\ell,h}\|_2$ when nonzero. Then

\[
\boxed{\nabla_\theta\mathcal L_{\mu,\ell}
=\mathbb E_\mu[w_\ell(h)J_h^\top\hat g_{\ell,h}],
\quad w_\ell(h)=\phi'(\ell_h)\|g_{\ell,h}\|_2.}
\tag{24}
\]

Proof: chain rule, followed by multiplication/division by the logit-gradient norm. Define the contribution to be zero when $g=0$. If $\phi'\ge0$, $0<Z=\mathbb E_\mu w<\infty$, then

\[
\widetilde\mu_\ell(dh)=\frac{w_\ell(h)}Z\mu(dh),\qquad
\nabla_\theta\mathcal L=Z\mathbb E_{\widetilde\mu_\ell}J_h^\top\hat g_{\ell,h}.
\tag{25}
\]

For a decreasing/nonmonotone outer function, weights can be signed and this is not a probability measure. At zero total gradient mass there is no normalized effective measure. Moreover this factorization depends on the declared output coordinates and norm; $\|J_h^\top g_h\|$, rather than $\|g_h\|$, controls parameter-gradient magnitude. State weights alone do not measure interference.

Under velocity $-M\nabla\mathcal L$, logits at any test state obey

\[
\boxed{\dot z(h')=-Z\mathbb E_{h\sim\widetilde\mu_\ell}
\underbrace{J_{h'}M J_h^\top}_{K^z_\theta(h',h)}\hat g_{\ell,h}.}
\tag{26}
\]

This is the unified occupancy/loss equation: $\mu$ changes which states enter; $\ell,\phi$ change both their effective weights and their within-state vector directions. The kernel and weights evolve in a nonlinear model. It is exact at each time for the specified continuous update, not a constant-kernel long-time solution.

For a fixed test divergence $D$,

\[
\dot L_{\nu,D}=-Z\mathbb E_{h'\sim\nu,h\sim\widetilde\mu_\ell}
 g_{D,h'}^\top K^z_\theta(h',h)\hat g_{\ell,h}.
\tag{27}
\]

This scalar can have either sign. Equations (24)–(27) apply to a teacher-plus-anchor energy too, provided $\ell_h$ includes that energy and the anchor is held fixed during differentiation.

**On-policy distinction.** If $\mu=d_{\pi_\theta}$, standard fixed-rollout OPD uses the semigradient in (24). The full derivative of the composed expectation also contains $\int\phi(\ell_h)\nabla_\theta d_{\pi_\theta}(h)dh$. Omitting that term is an algorithm definition, not an identity that the term vanishes.

## III. Three levels of loss separation

### 3.1 Level 1: Fisher agreement and exact cubic disagreement [asymptotic theorem]

Specify the convention

\[
D_\alpha(p,q)=\frac4{1-\alpha^2}\left[1-\sum_v p_v^{(1-\alpha)/2}q_v^{(1+\alpha)/2}\right].
\tag{28}
\]

Then $D_{-1}=\mathrm{KL}(p\Vert q)$, $D_{+1}=\mathrm{KL}(q\Vert p)$, and $D_0=4(1-\sum\sqrt{pq})$. Put $p_v=q_v(1+\epsilon u_v)$, $\mathbb E_q u=0$, $\|\epsilon u\|_\infty<1$. Taylor expansion gives

\[
\boxed{D_\alpha(p,q)=\tfrac{\epsilon^2}2\mathbb E_q u^2
-\tfrac{(3+\alpha)\epsilon^3}{12}\mathbb E_q u^3+O(\epsilon^4).}
\tag{29}
\]

Indeed let $a=(1-\alpha)/2$; the quadratic coefficient after expanding $(1+\epsilon u)^a$ is (1/2), and the cubic coefficient is $(a-2)/6=-(3+\alpha)/12$. Endpoint limits yield:

| Divergence, in the stated normalization | Quadratic coefficient | Cubic coefficient multiplying $\epsilon^3\mathbb E_q u^3$ | $\alpha$ |
| --- | --- | --- | --- |
| RKL | (1/2) | (-1/6) | (-1) |
| FKL | (1/2) | (-1/3) | (+1) |
| normalized squared Hellinger (4(1-C)) | (1/2) | (-1/4) | (0) |
| repo Bhattacharyya $B=-4\log C$, $C=\sum\sqrt{pq}$ | (1/2) | (-1/4) | (0) to cubic order |
| TV $\frac12\sum|p-q|$ | **no quadratic leading term** | **no smooth cubic tensor** | not applicable |

For $B$, $-4\log C=4(1-C)+O((1-C)^2)$; since $1-C=O(\epsilon^2)$, the difference starts at fourth order. It is not globally identical to $D_0$.

TV is exactly $|\epsilon|\mathbb E_q|u|/2$ on this path. It is nonsmooth at equality, has no Amari parameter in this smooth-divergence sense, and cannot be included in the claim that all these losses share a quadratic Fisher expansion. Smooth TV approximations have smoothing-dependent Hessians, generally not the Fisher metric.

For a normalized smooth f-divergence $D_f(p,q)=\sum q f(p/q)$, $f''(1)=1$ gives the common quadratic term, and (f'''(1)/6) gives the cubic term. Smoothness alone is insufficient: probability MSE, for example, is not Fisher-normalized in this way. At a base distribution $p=q=p_0$, a parameter perturbation yields the common pullback Fisher $F_{p_0}=\mathbb E_h J_h^\top A(p_{0,h})J_h$. The cubic expression (29) is in mixture coordinates around $q$; cubic coefficients in logit or exponential coordinates additionally include coordinate-curvature terms. Quoting the coefficients without a path convention is ambiguous.

### 3.2 What entropy bifurcation does and does not follow

If the true teacher is simultaneously reachable, unregularized global minimization of each direct divergence reaches $p=q$, hence the same entropy. This is an exact common-zero statement. Thus **different globally optimized predictions require** some restriction, penalty, altered target, or different optimum selection. In actual finite training, different transient predictions and entropies can occur even when the residual is ultimately removable. “Residual cannot be driven to zero” must mean under the operative local/budget/regularization constraints, not global architecture capacity.

Nonzero residual does **not** prove $H(p_{\rm RKL})<H(q)<H(p_{\rm FKL})$. A singleton feasible family $\{p_*\}$, $p_*\ne q$, makes both projections equal, with either sign of $H(p_*)-H(q)$. Nontrivial constrained families likewise have no general entropy ordering.

A local calculation makes the missing sign condition explicit. Let coordinates $u\in\mathbb R^k$ parameterize a constrained family with residual $r(u)=O(\epsilon)$, and write its aggregate objective as

\[
L_\alpha(u)=Q(u)-\frac{3+\alpha}{12}C_3(u)+O(\epsilon^4),\quad
C_3(u)=\mathbb E_{h,v\sim\mu q_h}[r_{hv}(u)^3].
\]

If $u_0$ is an isolated interior quadratic minimizer, its Hessian $H_Q$ is positive definite with controlled inverse, and the expansion is differentiable uniformly, then the implicit function expansion gives

\[
u_\alpha=u_0+\frac{3+\alpha}{12}H_Q^{-1}\nabla C_3(u_0)+\text{higher-order terms},
\]

In particular,

\[
H(p_{u_{+1}})-H(p_{u_{-1}})
=\tfrac16\nabla_u H^\top H_Q^{-1}\nabla C_3+\text{higher-order terms}.
\tag{30}
\]

The displayed contraction has no fixed sign. The reported entropy ordering is consistent with mode selection/coverage in the measured constrained dynamics, but establishing it requires measuring this directional geometry or stronger structural assumptions. The teacher entropy's position between the two projections is a second, separate condition. Cubic skewness is a local explanation; large-error mode exclusion and gradient saturation need the exact formulas below.

### 3.3 Level 2: exact effective weights and their asymptotics

For $R=\mathrm{KL}(p\Vert q)$, $F=\mathrm{KL}(q\Vert p)$, $r_v=\log(p_v/q_v)$, $C=\sum\sqrt{pq}$, $m_v=\sqrt{p_vq_v}/C$, the exact logit gradients and **linear aggregation** weights are

\[
\begin{array}{lll}
 g_R=p\odot(r-R),& w_R=\|p\odot(r-R)\|_2,\\
 g_F=p-q,& w_F=\|p-q\|_2,\\
 g_B=2(p-m),& w_B=2\|p-m\|_2.
\end{array}\tag{31}
\]

For normalized Hellinger instead, $g_{D_0}=2(Cp-\sqrt{pq})=2C(p-m)$. The extra overlap factor matters greatly far from equality; log-Bhattacharyya avoids that particular vanishing factor. Even for log-Bhattacharyya, $-m_v$ on a missing branch tends to zero like $\sqrt{p_v}$ when other shared-overlap mass stays positive. There is no universal per-token nonsaturation theorem. FKL supplies $O(q_v)$ repair on such a branch, whereas RKL supplies $O(p_v|\log p_v|)$.

In the repository, **linear Prox-Bhatt** uses energy

\[
h_h=B(p_h,q_h)+\lambda B(p_h,a_h),\quad
g_h=2[(1+\lambda)p_h-m_{q,h}-\lambda m_{a,h}].
\tag{32}
\]

The coupled RProx objective is

\[
\phi(h)=\sqrt{2h+\varepsilon^2}-\varepsilon,\quad
\phi'(h)=\frac1{\sqrt{2h+\varepsilon^2}},\quad
\boxed{w_{\rm RProx}(h)=\frac{\|g_h\|_2}{\sqrt{2h_h+\varepsilon^2}}.}
\tag{33}
\]

The bare teacher-only version sets $\lambda=0$. Comparing teacher-only linear Bhatt to anchored RProx changes both anchoring and aggregation; comparing linear **Prox**-Bhatt to coupled RProx isolates aggregation if all other settings match.

**Near alignment.** Write $p=q+\epsilon v$, $\sum v=0$, and $a=q$. To leading order all three Fisher-normalized smooth teacher losses have $g=\epsilon v+O(\epsilon^2)$. For (32),

\[
h=\tfrac{1+\lambda}2\epsilon^2\sum_v v_v^2/q_v+O(\epsilon^3),\quad
\|g_h\|=(1+\lambda)|\epsilon|\|v\|+O(\epsilon^2).
\tag{34}
\]

Thus linear weight vanishes proportionally to residual magnitude, whereas RProx weight behaves as

\[
\frac{(1+\lambda)|\epsilon|\|v\|}
{\sqrt{\varepsilon^2+(1+\lambda)\epsilon^2\sum v_v^2/q_v}}.
\tag{35}
\]

In the regime $\sqrt{2h}\gg\varepsilon$, the residual magnitude cancels, leaving a direction/metric-dependent quantity. In the smooth-origin regime $\sqrt{2h}\ll\varepsilon$, it is still proportional to residual, scaled by $1/\varepsilon$. Therefore RProx does **not** make the effective measure uniform, nor give nonzero corrective force at exact equality. It makes it closer to residual-amplitude-independent weighting over the intermediate regime, subject to direction and Jacobian variation.

A sharp relative statement is available without a local expansion. For the same inner energy and any two nonzero-gradient states $i,j$,

\[
\frac{w_i^{\rm RProx}/w_j^{\rm RProx}}
{w_i^{\rm linear}/w_j^{\rm linear}}
=\sqrt{\frac{2h_j+\varepsilon^2}{2h_i+\varepsilon^2}}.
\tag{36}
\]

Low-energy states receive relatively more influence. This is the precise effective-measure restoration statement; it is relative, not uniformity.

### 3.4 Why aligned-state harm is possible, and what RProx protects

A state with $p=q$ has zero direct teacher gradient for every smooth divergence, but it receives the shared update from other states through (26). For a finite parameter update and teacher-aligned state,

\[
D(p_{\theta+\Delta\theta,h},q_h)
=\tfrac12\Delta\theta^\top J_h^\top A(q_h)J_h\Delta\theta
+O(\|\Delta\theta\|^3).
\tag{37}
\]

Thus aligned damage is initially second order; it need not have a positive first derivative at exact equality. Once a small residual exists, the state's corrective gradient competes with other states' shared gradients. Linear aggregation supplies small restorative force there, while larger-error cohorts can dominate. This derives a mechanism for catastrophic aggregate harm, not an inevitability or its measured percentage.

At the start of an inner block $p=a$, the anchor gradient vanishes, and the anchor's contribution to the RProx Hessian is exactly

\[
\lambda\,\phi'(B(p,q))\,J_h^\top A(p_h)J_h.
\tag{38}
\]

At full alignment $p=q=a$, the complete Hessian is $(1+\lambda)J_h^\top A(q_h)J_h/\varepsilon$. This is selective local restoring curvature. Away from the anchor, the Hessian also contains $\phi''(h)\nabla h\nabla h^\top$, where $\phi''=-(2h+\varepsilon^2)^{-3/2}$; one cannot retain only the positive term globally. Coupled attenuation also weakens the anchor on highly drifted states.

Equations (36)–(38) explain why RProx can protect aligned states better, but do not guarantee any state's loss never increases. The empirical 48.4% versus 14.1%–15.6% harm rates require data and protocol; they cannot be deduced numerically from the potential. Loss scaling, optimizer moments, and effective learning rate must be controlled: multiplying the entire potential by $\varepsilon$ changes raw gradient scale while preserving normalized state-weight ratios.

### 3.5 Level 3: loss changes occupancy through the policy

For a trajectory prefix,

\[
d_{\theta,t}(h_t)=P(x)\prod_{k<t}p_\theta(y_k|h_k),\quad
D_\theta\log d_{\theta,t}=\sum_{k<t}\psi_\theta(h_k,y_k).
\tag{39}
\]

Hence for a parameter perturbation $v$, $D_\theta d_{\theta,t}[v]=d_{\theta,t}\sum_{k<t}\psi_\theta^\top v$. Loss-induced logit movements change occupancy, which changes the next effective measure in (25). Entropy is only a scalar summary: two policies with the same entropy can have very different prefixes, EOS rates, and teacher support. No monotone mapping from entropy to occupancy quality exists.

For a differentiable fixed-point semigradient field $G(\theta,\mu,\ell)$, a loss perturbation parameter $\xi$ at a nondegenerate equilibrium satisfies

\[
\frac{d\theta^*}{d\xi}
=-[D_\theta G+D_\mu G\,D_\theta d]^{-1}D_\xi G.
\tag{40}
\]

This implicit-function formula is exact where the stated derivatives and inverse exist. It displays occupancy feedback on top of within-state direction and cross-state weighting. A nearly singular bracket can amplify a modest change in loss into a large equilibrium shift. Applying that explanation to a particular run requires estimating the relevant response.

## IV. Quantitative attribution without pretending interactions disappear

### 4.1 An exact residual ledger for a nonlinear trajectory

Fix a common reference bank $\rho$, frozen score operator $S_0$, preconditioner $M_0\succ0$, target $f$, and whitened coordinate $x=M_0^{-1/2}(\theta-\theta_0)$. Let $B=S_0M_0^{1/2}$, $G=B^*B$. Define the reference field $V_0(x)=B^*f-Gx-\gamma x$. Let the realized, interpolated training trajectory have velocity $V_{\rm actual}(t)$, including all optimizer effects. Choose a declared sequence of intermediate vector fields, evaluated at the same actual state and optimizer history:

1. Reference population quadratic field on $\rho$.
2. Replace frozen quadratic response by the exact current-model field for the reference loss on $\rho$.
3. Replace $\rho$ by the declared current rollout occupancy $\mu_t$.
4. Replace reference loss/aggregation by the actual loss, target, and anchor convention.
5. Replace population gradient by the actual finite cached-batch estimator with its actual reuse semantics.
6. Replace reference optimizer/decay by the actual optimizer velocity.

Successive differences define $b_{\rm rep},b_\mu,b_\ell,b_{\rm batch},b_{\rm opt}$. Their sum **exactly** satisfies

\[
\dot x=V_0(x)+b_{\rm rep}+b_\mu+b_\ell+b_{\rm batch}+b_{\rm opt}.
\tag{41}
\]

This is a bookkeeping identity, valid without a linearization error claim, because the differences telescope. The term $b_{\rm rep}$ includes nonlinear geometry and target/log-ratio mismatch of the quadratic surrogate; it must not be interpreted wholly as useful feature learning. Changing targets inside $b_\ell$ can instead be broken out as $b_f$ when testing target bridging. Declare that choice before reporting attribution.

Variation of constants now gives the exact frozen-coordinate diagnostic residual on a test bank, with $C=S_{\nu,0}M_0^{1/2}$:

\[
\boxed{
e_\nu^{\rm lin}(t)=e_{\nu,0}^{\rm ref}(t)
-C\sum_j\int_0^t e^{-(G+\gamma I)(t-s)}b_j(s)ds.
}\tag{42}
\]

Here $e_{\nu,0}^{\rm ref}$ is (6). This identity is exact for $f_\nu-S_{\nu,0}(\theta(t)-\theta_0)$, **not** for nonlinear KL. To obtain the actual centered log-ratio residual, define

\[
u_\theta=C_{p_0}\log(p_\theta/p_0),\quad
R_{\rm feat}(\theta)=u_\theta-S_0(\theta-\theta_0),\quad
e_\nu^{\rm log}=e_\nu^{\rm lin}-R_{{\rm feat},\nu}.
\tag{43}
\]

Actual KL is computed directly from $p_\theta,q$; its difference from $\frac12\|e_\nu^{\rm log}\|^2$ is an explicit, computable metric remainder. This keeps the word “exact” from silently absorbing nonlinear approximation error.

If $e=e_0+\sum_j r_j$, the exact quadratic attribution includes

\[
\tfrac12\|e\|^2=\tfrac12\|e_0\|^2+
\sum_j\langle e_0,r_j\rangle+
\tfrac12\sum_j\|r_j\|^2+
\sum_{i<j}\langle r_i,r_j\rangle.
\tag{44}
\]

The cross terms can be negative. Five independent nonnegative “percent causes” generally do not exist.

### 4.2 The requested measurable components

| Component | Quantitative diagnostic | What it establishes, and its limit |
| --- | --- | --- |
| (1) Finite-batch reuse bounce | Exact estimator discrepancy $\widehat g_{\mathcal B}(\theta)-g_{\mu,\ell}(\theta)$, and population bank loss before/after each inner block; integrate its contribution in (42) | Reuse correlates the estimator error with the fitted parameters. It is not automatically fresh zero-mean noise. Action sampling, frozen advantages, clipping, and backend discrepancies require separate subterms. |
| (2) Slow eigenvalues / conditioning | Target-weighted spectral mass $\sum_{\lambda_i t\ll1}c_i^2$, filters $a_i(t)$ in (8), measured with Fisher-vector products and Lanczos | Predicts the fixed-feature finite-time floor. A loss-gradient Gram is not generally the Fisher/kernel spectrum. Regularization adds $\gamma/(\lambda_i+\gamma)$ shrinkage. |
| (3) Quasi-frozen representation deficit | $\|(I-P_{\overline{\mathrm{range}S}})f\|^2$, plus the separately reported slow part of a declared fast-space projection; repeat at checkpoints and measure (43) | Exact for a finite declared diagnostic operator; estimates for huge models carry solver/sampling error. A fast-space deficit includes slow directions and must not be double counted with (2). Feature rotation may change it; global realizability does not force it to vanish locally. |
| (4) Explicit occupancy mismatch / exposure | (22), density ratio $d_\nu/d_\mu$ where defined, and cross transfer $\mathcal K_{\nu\mu}$; field difference $b_\mu$ | Measures which states and transfer signs change. No IS reconstruction is possible for missing support; large ratios create estimation variance. Report fixed-bank and generated-policy risks separately. |
| (5) Implicit loss weighting / skewness | $w_h,\widetilde\mu_\ell,\hat g_h$, their Jacobian pullbacks, exact $b_\ell$, and cubic term (29) near equality | Separates state amplitude from token direction. Cubic skewness is not a complete account far from equality. Common evaluation metric required across losses. |

Decay/noise/momentum drift must additionally be reported through $b_{\rm opt}$ or held fixed by the attribution definition. It cannot be dropped to make a five-part list look exhaustive. The split between (2) and (3) is exact only after fixing the spectral threshold and assigning each mode once.

An exact reuse-bounce identity, useful even when individual gradients are inaccessible, is

\[
[L_{\rm pop}(\theta_{\rm end})-L_{\rm pop}(\theta_{\rm start})]
-[\widehat L_{\mathcal B}(\theta_{\rm end})-\widehat L_{\mathcal B}(\theta_{\rm start})]
=\operatorname{gap}(\theta_{\rm end})-\operatorname{gap}(\theta_{\rm start}),
\tag{45}
\]

where $\operatorname{gap}=L_{\rm pop}-\widehat L_{\mathcal B}$, provided both use the same loss and normalization. Decreasing cached loss with rising independent-bank loss demonstrates a bounce, but does not alone distinguish sampling error from occupancy shift if the “population” bank changes.

For a computable local geometric floor, solve least squares on a finite reference bank with JVP/VJP operations. At zero ridge, $f_\perp=(I-BB^+)f$. At finite budget, do not call every unabsorbed direction perpendicular: report $\|f_\perp\|^2$, slow spectral mass, finite-time damping, and shrinkage separately. On a different test bank there is no canonical training projection $f_{\nu,\perp}$ that makes all cross terms disappear. Test-bank-unreachable output can be defined using $\ker C^*$, but it is not sufficient to characterize what training on $B$ transfers.

### 4.3 Exact scalar attribution with interventions

A unique causal decomposition cannot be recovered from a plateau curve or a few checkpoints. If scalar shares are needed, specify five binary interventions (refresh estimator, accelerate fixed-feature solve, permit feature rotation, change occupancy, change loss), plus fixed nuisance settings. For every subset $S$, let (V(S)) be the common-bank residual after the **fully specified** counterfactual protocol. The Shapley value

\[
A_j=\sum_{S\subseteq N\setminus\{j\}}
\frac{|S|!(5-|S|-1)!}{5!}[V(S\cup\{j\})-V(S)]
\tag{46}
\]

satisfies $\sum_j A_j=V(N)-V(\varnothing)$ exactly and distributes interactions by an explicit convention. It requires up to 32 conditions, or declared sampling error; it is not identifiable without intervention outcomes or a validated simulator. Spectral acceleration and feature release must be defined distinctly. “Infinite time” versus “finite budget” is itself an intervention, not a quantity directly read off one run.

For actual seesaws, first use the exact finite identity (13) or nonlinear line integral on both banks, then attribute the realized displacement using (41)–(44). This identifies how a component contributes to the bank increase, including interactions, rather than inferring causality from two final scores.

## V. Five mathematical intervention coordinates and their ceilings

In a frozen model, (6) has inputs $(S,M,f,\mu,t,\gamma)$; with nonlinear losses it additionally has the weighted directional field $(\widetilde\mu_\ell,\hat g_\ell)$ from (26). A concise symbolic form is

\[
e_\nu(t)=f_\nu-S_\nu\delta(t),\qquad
\dot\delta=-M\,Z_{\mu,\ell}\mathbb E_{\widetilde\mu_\ell}J_h^\top\hat g_{\ell,h}+d.
\tag{47}
\]

At fixed features and quadratic loss, this reduces to (6), with an irreducible test component $P_{\ker S_\nu^*}f_\nu$ and a coupled transfer term. Writing simply “$f_{\nu,\perp}+\mathrm{transfer}$” is incomplete unless the learnable part of the initial test target and inherited parameter state are included as in (6).

The following are **five distinct intervention coordinates**, not mutually orthogonal physical mechanisms. For example, $M$ and $S$ both change the kernel, while $\ell$ changes effective occupancy. Budget, regularization, estimator quality, and drift are additional controls; the list is not an exhaustive theorem that only five conceivable interventions exist.

### Lever 1. Rotate or expand the accessible representations: change $S_\theta$

Feature learning changes $\overline{\operatorname{range}S_\theta}$, target projections, and cross-bank coupling. With $S\to S+\Delta S$, the response changes to first order by

\[
\Delta\mathcal K=(\Delta S)MS^*+SM(\Delta S)^*+O(\|\Delta S\|^2).
\tag{48}
\]

Hidden-state distillation can directly supervise directions not well exposed by output loss. Higher learning rates can leave a small tangent neighborhood. Appropriate parameterization and layerwise learning-rate choices, including a specified μP scaling regime, can permit feature motion instead of disproportionate head movement. None of “higher LR,” “μP,” or “representation distillation” by name guarantees a smaller relevant $f_\perp$; μP can also be used in regimes with little useful feature change.

**Ceiling:** zero original-teacher risk is possible only if the changed trajectory reaches a globally realizable function with the necessary coverage; teacher realizability alone supplies no convergence theorem. A true fixed-feature perpendicular component cannot be removed without changing features, target, support/metric, or feasible space.

**Tradeoffs:** stability, feature forgetting, off-bank interference, larger nonlinear approximation error, and possible mismatch of hidden-state dimensions or gauges. In the example (18), increasing the $x$ learning rate cannot create a gradient in exactly frozen $y=0$; feature escape may require symmetry breaking, extra supervision, or a different optimizer path.

### Lever 2. Spectral preconditioning: change $M$

For fixed positive definite $M$,

\[
\operatorname{range}(SM^{1/2})=\operatorname{range}(S).
\tag{49}
\]

It changes eigenvalues, not the exact representable output subspace. Ideal whitening on the nonzero eigenspace can collapse condition number, turning a slow filter $e^{-\lambda_i t}$ into approximately (e^{-ct}). Gauss–Newton/Fisher inverse, K-FAC, and Shampoo are possible approximations under their respective structural assumptions. Damping and estimation error determine whether they accelerate the target-loaded modes. Muon orthogonalization is an update transformation and may not be representable as a fixed symmetric $M$; no blanket theorem says it compresses the relevant output-kernel condition number.

**Ceiling:** for fixed features, no SPD preconditioner removes $f_\perp$. With zero regularization and a realizable linear target, conditioning can be the entire finite-time problem. With ridge, the metric and decay convention affect the selected solution and floor.

**Tradeoffs:** amplifying weak directions amplifies gradient noise; inverse estimates cost memory/communication; damping limits acceleration. Improved training conditioning can worsen cross-bank transfer signs. Singular preconditioning may even delete reachable directions. Learning-rate schedules and extra time change spectral filters without changing the exact range, and are useful controls for distinguishing this lever from representation change.

### Lever 3. Bridge or adapt the target: change $f$

For an adapted target $q^{\rm br}$, define $f^{\rm br}=C_{p_0}\log(q^{\rm br}/p_0)$. It can put more energy in reachable/fast modes and reduce extreme within-state ratios. An intermediate-teacher curriculum (TAKD-style) changes a sequence of target functions. A teacher adapted to actual student prefixes changes targets at the states where the student must act. A Delta-OPD-style residual target belongs here **only to the extent its actual update modifies the target signal**; its precise formula must be supplied before claiming a convergence guarantee.

On any common output space, the original-target residual has the exact vector identity

\[
f-S\delta=(f-f^{\rm br})+(f^{\rm br}-S\delta).
\tag{50}
\]

**Ceiling:** eliminating the bridge-fitting term does not eliminate bridge bias $f-f^{\rm br}$. In a fixed unregularized linear system trained to convergence on the final original teacher, initialization/bridging cannot remove the original $f_\perp$. Lasting benefits must come from finite-budget allocation, changed features, changed occupancy, or optimization-basin selection.

**Tradeoffs:** the adapted teacher may be easier but less correct; several teacher stages add cost; target refresh creates moving objectives. Always evaluate against the original teacher and task, separately from bridge fitting. The mirror-descent identity $L_{\rm MD}=\eta^{-1}\mathrm{KL}(p\Vert m)-\eta^{-1}\log Z$ makes this target-versus-fit distinction explicit.

### Lever 4. Shape state occupancy: change $\mu$

For a mixture $\mu_\beta=(1-\beta)\mu_A+\beta\mu_B$,

\[
F_{\mu_\beta}=(1-\beta)F_A+\beta F_B.
\tag{51}
\]

A mixed curriculum can cover previously invisible directions and avoid a teacher-only exposure collapse. CoRD-style occupancy interventions belong here when they alter the rollout/source distribution; their guarantee requires the actual sampling definition, not the name. Student, teacher, initial, and blended sources are interventions on prefix occupancy, independently of the full-vocabulary action loss.

If evaluation $\nu\ll\mu$ and $d\nu/d\mu\le C$, then for nonnegative fixed-state loss $L_\nu\le C L_\mu$. For a mixture with $\mu\ge\beta\nu$, $C\le1/\beta$. This is an exact coverage guarantee; it does not say the optimizer achieves a small training loss, nor compare absolute task accuracy.

**Ceiling:** full coverage cannot solve local shared-parameter conflicts under a fixed radius. With misspecification, mixing moves along a Pareto tradeoff rather than making both bank minima simultaneously achievable. If both bank risks share a reachable zero and exact global optimization occurs, the tradeoff is not fundamental.

**Tradeoffs:** each added state source consumes a fixed budget; rare-state importance ratios inflate variance; length and cap-hit distributions change. Token/sequence weighting can change occupancy implicitly. Source shaping must be evaluated under a fixed original bank and the student-generated occupancy, not the source's own easy metric alone.

### Lever 5. Change loss geometry and aggregation: change $\ell,\phi$

Equations (24)–(27) show the two independent effects: change within-state correction direction $\hat g$, and change cross-state weights $\widetilde\mu$. RProx adds anchor curvature and robust state weighting; it does not perform parameter-space natural gradient merely because its divergence is Fisher-normalized near equality.

- **Coupled RProx-Bhatt:** $\sqrt{2(B_q+\lambda B_a)+\varepsilon^2}-\varepsilon$. Attenuates teacher and anchor together. For independent free per-state optimization, the square root is monotone, so it has the same minimizer as linear $B_q+\lambda B_a$. With shared parameters, an expectation of the square root has a different projection and potentially different optimum. This is the precise setting where its effective-measure effect matters.
- **Decoupled/Hybrid RProx-Bhatt:** $\sqrt{2B_q+\varepsilon^2}-\varepsilon+\lambda B_a$. Keeps the anchor coefficient unattenuated, but changes the per-state target and loses the coupled aligned-selective anchor coefficient in (38). It can resist large drift more strongly; whether this helps or blocks needed movement is conditional.
- **TOP-D-style proximal target:** arithmetic $m=(1-\eta)a+\eta q$ with a declared fitting loss changes the target, hence also uses lever 3. For the instantaneous signal at $p=a$, $m/a=(1-\eta)+\eta q/a$; overestimated student branches have a bounded negative log-ratio floor $\log(1-\eta)$, while missing teacher branches can still have large positive ratios. Full-vocabulary fitting to $m$ is not identical to complete TOP-D with sampled returns, normalization, clipping, and reuse semantics.
- **EOPD-style entropy gate:** locally described full-vocabulary objective $R+c\mathbf1[H(q)>\tau]F$, optionally with $\lambda\mathrm{KL}(p\Vert a)$. This changes token direction by a teacher-entropy-dependent mixture, not simply by a scalar state reweighting. It can add mode-covering force where gated, but does not establish universal entropy or accuracy improvement.

**Ceiling:** at fixed features and fixed feasible radius, a loss cannot realize an output outside the feasible function set. With a common reachable teacher, all direct nonnegative divergences with unique zero at equality share the same zero-risk global solution. Their differences concern path, finite budget, restricted projections, regularization, and occupancy feedback. An outer scalar alone cannot reverse the within-state gradient direction at a fixed state if $\phi'>0$; changing that direction requires changing the inner loss, target, or geometry. Losses alone cannot recover missing state support or supply task correctness absent from the teacher.

**Tradeoffs:** robust downweighting can neglect genuinely important hard states; FKL's missing-mode repair can harm another metric through shared coupling; nonsmooth TV can oscillate under finite steps; stronger anchors can stabilize reuse while slowing teacher absorption. Aligned-state protection, missed-mode recovery, and task success are separate criteria and should be measured separately.

## VI. What the equations explain about the supplied observations

1. **Teacher realizability and plateau coexist without contradiction.** The global zero can be outside the accessible tangent neighborhood, weakly exposed by the training occupancy, suppressed by regularization, or simply slow. Equations (8), (17), and the exact nonlinear construction after (18) establish this logically. They do not identify which mechanism dominates each real model.
2. **Reversible bank seesaws are active transfer effects.** Equations (12)–(15) give exact criteria; changing source rotates the aggregate parameter field, which can improve its own bank and harm another. Residual-only coverage omission is insufficient to explain active harm without a coupled update, drift, finite-step curvature, or endogenous occupancy effect.
3. **JustRL versus Polaris/Qwen need not share one cause.** A common well-accessible near-zero target makes source differences small; different fast-space projections or cross-gradient signs make source sensitivity large. Pair-dependent conditioning/reachability is a consistent hypothesis, not an inference from final RKL alone.
4. **Fixed-occupancy loss separation is expected under constrained shared dynamics.** Cubic skewness, exact far-from-equality direction, and effective state measure already differ before any on-policy feedback. P3c therefore rules out occupancy feedback as a necessary explanation, while leaving it as a potential amplifier in online runs.
5. **RProx's principled contribution is conditional protection, not a universal escape proof.** Relative low-energy weighting (36), anchor stiffness (38), and the altered shared-parameter projection are derived facts. The reported aligned harm reduction supports testing those mechanisms. It does not prove all residual modes become fast or all generated reasoning becomes correct.

## VII. Minimal discriminating measurements implied by the theory

A paper-grade causal account should measure, on the same frozen checkpoints and fixed independent banks: actual optimizer update vectors; cross-bank directional derivatives and finite-step prediction error; target-weighted kernel spectra with numerical uncertainty; declared fast-space residuals; $w_h$, $\hat g_h$, Jacobian-pulled cohort gradients; cached versus refreshed estimator gaps; and student/teacher/mixed occupancy coverage plus EOS and cap-hit behavior. A/B/A switching should reset or preserve optimizer state according to an explicit design, because moment inheritance can itself create reversibility or hysteresis.

For any new run, preserve the repository's stated protocol: online SwanLab with verified uploads/link; heldout RKL and FKL initially and after each outer by default; actual unpadded rollout prompt/response token IDs, masks, available behavior log-probabilities, generation weight versions, and pre-filter responses. Do not change historical frozen runs or restart healthy training to obtain these diagnostics. The present document requests no new run.

The decisive distinction is experimentally testable: a preconditioner should accelerate residual modes while leaving the exact frozen-feature perpendicular subspace unchanged; feature learning should alter that subspace or its target alignment; occupancy shaping should alter coverage and transfer; target bridging must expose its original-teacher bias; loss changes should alter measured weights/directions before invoking endogenous occupancy. These are separate predictions of the equations, with their interactions retained in (44).
