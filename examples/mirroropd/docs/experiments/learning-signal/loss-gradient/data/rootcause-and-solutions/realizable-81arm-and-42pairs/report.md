The capacity-only explanation is falsified. The strongest supported explanation is a finite-optimization and cross-state propagation limitation: the remaining teacher requests produce less useful, less transferable updates through the student's current Jacobian and optimizer under the visited state distribution. The evidence does not establish an irreducible approximation floor, a universal SFT/RL divide, or a uniquely identified root cause.

Part 1 is computed. Part 2's script is prepared, but its attempted execution stopped at SwanLab online initialization, before any training. The sandbox denied connection to the configured proxy with `Operation not permitted`. The supplied AGENTS.md requires SwanLab online and prohibits offline/local/disabled execution or a silent fallback. Consequently there are no new neural-training results or online URL to report. `execution_status.json` and `run.log` record the failure. No repository documents were changed.

**Scope and numerical verification.** The inventory's 42 weight pairs correspond to 50 input conditions, because eight Qwen pairings have additional input modes. `points.csv` contains 47 conditions; its clean selection excludes R1-1.5B/Polaris, R1-7B/Polaris, and Qwen1.7B/Polaris4B. The supplied clean endpoint path is actually `teacher-transfer/figures/fixed-state-clean-20261107/endpoints.csv`, outside `fixed-state-results/`.

I independently recomputed all 1,000 initial/final RKL and JS cells in `risks.csv` from its original local per-question JSON sources, with maximum absolute error 6.661338147750939e-16. All 235 run×panel entries of `points.csv` match the clean endpoint CSV's fixed-H columns. Both checks are recorded in the audit CSVs. The original logs are in the sibling `wandb-logs/` directory. I also independently recomputed the four full-parameter gradient-Gram spectra from their original matrices. Supplementary document tables are retained with source paths, line numbers and hashes; these documentary values are distinguished below from newly recomputed quantities.

**Diagnostic comparison.** Absorption means initial RKL reduction; residual means final/initial RKL. Unless specified, these are historical fixed-S0, H1024 results at 320 optimizer updates, heldout weighted Math/Code/IF = 1/2,1/4,1/4. MiMo and RAW use independent protocols and banks, so this is a diagnostic inventory, not a matched causal experiment.

| Teacher relationship | Verified conditions | Absorption; residual |
| --- | --- | --- |
| Continuous/small-shift RL | R1←DeepScaleR; Qwen←GRPO-KL/e3; Llama←CoReward-I/GT | 97.83%, 94.34%/96.16%, 97.52%/97.65%; residual 2.17–5.66% |
| Continuous MiMo RL | E72 Base←RL-Zero; E93 SFT←SFT+RL | Teacher-bank absorption 95.68%/90.02% |
| Short/near SFT | Qwen RAW SFT128 teacher, OPD256; local V3 near-SFT | RAW absorbs 81.80% on Base-bank macro4 and 96.83% on teacher-bank macro4; V3 heldout 98.78% |
| Same-size deeper SFT/branched teachers | Qwen←Base; Qwen←Thinking-Space SFT, thinking/nonthinking; Llama←arithmetic SFT | Absorption 61.64%, 68.84%/26.60%, 67.45%; residual 38.36%, 31.16%/73.40%, 32.55% |
| Important SFT exception | Qwen←Samsung SFT, thinking/nonthinking | Absorption 86.10%/90.08%; residual 13.90%/9.92% |
| Same-size MiMo branch | E71 Base←SFT+RL, E73 Base←SFT, E91 SFT←RL-Zero | Teacher-bank absorption 29.04%/27.13%/31.34%; residual 70.96%/72.87%/68.66%. E71 used 800 updates, others 320. |
| Bigger student←smaller teacher | R1-7B←JustRL1.5B/R1-1.5B | Absorption 29.57%/20.16%; residual 70.43%/79.84% |
| Bigger student←smaller teacher | Qwen1.7B←Qwen0.6B, thinking/nonthinking; Llama3B←Llama1B | Absorption 38.78%/31.92%, 27.95%; residual 61.22%/68.08%, 72.05% |
| Smaller student←larger teacher | R1-1.5B←Polaris7B at 64 updates | Absorption 11.05%; residual 88.95%. Separate 640-update rollout study retains approximately 61.3–65.1% common-state risk. |
| Smaller student←larger teacher | Qwen1.7B←Qwen4B; Qwen4B SFT step80/step640 teachers | Absorption 1.47%, 25.55%/11.50%; residual 98.53%, 74.45%/88.50% |

The same-architecture examples rule out a universal representational explanation: the teacher checkpoint supplies an attainable solution. A larger parameter count by itself does not prove that two different LLM architectures define nested function classes. Those counterexamples refute a simple size ordering; the CPU script supplies an explicit nested-network witness for its smaller-teacher condition.

**What quantitatively separates the conditions?**

| Across the 47 clean conditions | Pearson r | Spearman rho |
| --- | ---: | ---: |
| Train-pool drop vs Math drop | 0.917054 | 0.971901 |
| Train-pool drop vs Code drop | 0.801077 | 0.873497 |
| Train-pool drop vs IF drop | 0.782490 | 0.880088 |
| Train-pool drop vs weighted heldout drop | 0.906670 | 0.961147 |
| Initial heldout RKL vs heldout drop | -0.345439 | -0.430389 |
| Initial heldout RKL vs final absolute RKL | 0.849732 | 0.889454 |

Restricting to 320 updates gives 41 conditions: train–heldout drop Pearson/Spearman = 0.964283/0.966725, versus initial KL–heldout drop = -0.285129/-0.385017. Thus the association is not just a 64-vs-320 budget effect. Across all 50 overview conditions, seen-training drop–heldout drop is 0.934313/0.955054. Giving each of the 42 weight pairs equal weight by first averaging its input-condition percentages gives 0.931598/0.956568; initial KL–heldout drop is -0.511643/-0.537801. This last averaging is only a descriptive sensitivity analysis, not a risk measured on one shared bank.

The six clean conditions absorbing at least 90% have median training reduction 95.52%, heldout reduction 96.84%, and train-minus-heldout gap -2.06 percentage points. The 19 absorbing at most 40% have corresponding medians 59.00%, 17.09%, and 41.24 points. The remaining 22 have medians 85.83%, 65.16%, and 20.42 points. These are descriptive thresholds chosen for this audit, not validated classifiers or independent-seed estimates. The median of the gaps need not equal the difference of the two medians.

Specific train/Math/Code/IF reductions make the failure concrete:

| Pair/input | Train | Math | Code | IF |
| --- | ---: | ---: | ---: | ---: |
| R1←JustRL | 94.25% | 93.69% | 90.35% | 52.79% |
| R1←MiniMath | 89.24% | 81.52% | 74.88% | 49.16% |
| Qwen←Thinking-Space SFT, nonthinking | 68.18% | 38.53% | 16.10% | 17.26% |
| Qwen←4B | 54.14% | -1.56% | 2.90% | 3.39% |
| R1-7B←JustRL1.5B | 71.76% | 44.73% | 40.02% | 14.24% |

Training-pool improvement does track heldout improvement, but it is systematically insufficient for difficult pairs and particularly for non-training domains. It is not equivalent to fitting the current mini-batch. At 64 updates the clean scoring pool can include training questions not yet visited; `risks.csv`'s `train_seen` uses only visited groups. The audit preserves these definitions.

**Initial KL is a useful baseline, not a sufficient mechanism.** R1←JustRL starts at 0.117835 and absorbs 84.92%; MiniMath starts closer at 0.093081 but absorbs only 69.18%. Qwen←Base starts at 0.599753 and absorbs 61.64%, whereas Qwen←0.6B starts at 0.300502 and absorbs 38.78%. Qwen4B SFT step80/step640 differ only from 0.386144 to 0.419072 initial KL, while absorption falls from 25.55% to 11.50%. RAW teacher-bank macro4 starts at 0.245784 and absorbs 96.83%; its Base-bank starts at 0.135517 and absorbs 81.80%. These cross-protocol comparisons invalidate a universal scalar rule but are not KL-matched interventions.

MiMo E72 versus E73/E91 does not isolate distance: teacher-bank initial risks are 0.064745, 0.463225, and 0.381016, respectively. E93 starts at 0.042049. These support proximity as a correlate, while same-size realizability prevents interpreting their residuals as a capacity floor. In particular E73's Base-bank macro4 reduction is 79.22%, whereas its teacher-bank reduction is only 27.13%; the state distribution is essential to the claim.

**Mechanistic evidence.**

* PAC: the archived factor CSV at update240 gives JustRL/Polaris request energy per loss 0.399166/0.452871, Jacobian-response A = 499.014552/84.318664, and aggregation C = 0.012797/0.014318. The instantaneous Euclidean gradient-flow rate proxy `(P/L) A C` is 2.549025/0.546742, a 4.66-fold difference. The documentary table gives slightly different JustRL A (498.35); this report uses the exact archived CSV. The A difference dominates here; stronger cancellation alone does not explain the late-stage gap. This identity does not directly predict Adam dynamics.
* Independently recomputed full-parameter batch-gradient Gram: at warm128, JustRL/Polaris participation ranks are 4.651373/25.245398, top-mode trace fractions 45.18%/11.10%, and all-32-direction Held64 captures 77.6954%/26.1774%. Their pool-mean–heldout cosines are 0.879305/0.503276. Initially capture is high for both: 97.2315%/91.7703%. This is a teacher-conditioned loss-gradient Gram, not a full output NTK or parameter capacity estimate.
* Cross-batch intervention: on the same Polaris128 parameters and states, replacing the target with JustRL changes train–heldout cosine from 0.048 to 0.951. Keeping the Polaris target but replacing Seen64 with independent New64/New448 gives 0.048/0.274/0.503. This is strong evidence for target-dependent transferable directions and coverage, with finite-panel limitations.
* Missing-off functional intervention: documentary 16-condition results improve initial-bank risk in 15/16 and teacher-bank risk in 16/16 conditions at beta=1. On the separate H1024 panel, calibrated missing-off eliminates 37.94%/57.34%/10.08% of GRPO/SFT/JustRL endpoint residual KL. Some residual errors are therefore editable in the current student. This privileged teacher-parameter intervention is not an implementable generic training fix or proof that all residuals can be removed.
* Parameter residual is not output residual. The archived 16-condition geometry data give Qwen GRPO/e3 parameter squared residual ratios 2.244338/2.583567 despite H128 functional residuals 8.17%/8.82%. Llama arithmetic has parameter ratio 0.997275 and functional residual 46.53%. Its student/teacher update-norm ratio is only 0.057575. Parameters can remain far from the teacher while behavior converges, or barely move while substantial functional error remains. The parameter panel covers seven projections in all layers, not embeddings/norm/head.

These measurements support slower useful response and weaker cross-state accumulation. They do not show that all residual requests rotate into a fixed null space, that raw gradient sign conflict universally explains the plateau, or that a particular effective rank measures missing skills. JustRL and Polaris are themselves a cross-size comparison, so their mechanistic result cannot automatically be assigned to every same-size pair.

**Rollout-policy audit: all 18 conditions.** The 12 R1 runs plus six Qwen runs use six rollout sources at 640 updates. The original Qwen final summary confirms all six completed, superseding the stale parent README's pending-TM wording. Macro5 avg@4 accuracy, recomputed from Qwen per-prompt rows and taken from the archived R1 result CSV:

| Source | R1←JustRL | R1←Polaris | Qwen1.7B←4B |
| --- | ---: | ---: | ---: |
| Initial S0 | 59.64% | 53.28% | 49.83% |
| Current S | 60.16% | 52.02% | 47.74% |
| Probability fusion PM | 59.11% | 46.75% | 42.47% |
| Logit fusion LM | 59.86% | 44.09% | 44.50% |
| Trajectory mixture TM | 60.63% | 45.96% | 45.54% |
| Teacher T | 59.32% | 37.45% | 38.91% |

All 240/240 Qwen outer batches reduce recorded loss between the first and sixteenth pre-update forwards (15 intervening updates), independently recomputed in `repo_qwen_240_batch_fits.csv`. This is batch fitting, not proof of heldout absorption.

Qwen source tradeoff: S0 training gives initial-Math/teacher-Math/teacher-Code RKL 0.2372/0.3069/1.1660; teacher-source training gives 0.2607/0.2570/0.9944. Better teacher-bank fit accompanies worse initial-bank Math fit and lower task accuracy. JustRL's source accuracies cluster, while Polaris's vary substantially. These are parallel independently trained branches. They do not demonstrate reversible A→B→A behavior.

Additional historical controls constrain proposed fixes. On a blocked Polaris point, 32 RKL steps reduce Math RKL 0.34% while FKL rises 2.20%; FKL training reduces FKL 14.41% while RKL rises 12.30%. Expanding a fixed pool 64→512 at LR1e-6 improves heldout RKL only 0.18551→0.18191. Large batch helps per update but can lose under equal processed-sample budget. Thus neither objective replacement nor coverage is established as a sufficient universal repair. The newer long-bank E95 still improves total risk 13.6%/13.0% over outer20→40, so substantial residual does not always mean training has stopped. Its teacher-bank IF contributes 97.4% of final macro residual. E101 Samsung SFT reaches 92.69% teacher-bank absorption; E102 Qwen4B-Instruct's teacher-bank risk instead reaches 104.56% of initial. These newer protocols cannot be pooled into the old H1024 correlation sample.

**Existing CPU evidence, not a new execution.** The repo's archived five-seed, same-linear-softmax-parameterization experiment reports raw-expert-SFT teacher residual fraction 45.89%, versus 3.657% for Base-correct SFT, 0.202% for CCS, and 0.183% for reward-KL. In its separate single-state control with exactly matched teacher success probability 80%, preserving Base preferences leaves 0.0344% KL residual after 64 steps, whereas shifting mass to a rare correct action leaves 32.60%. Both targets are exactly realizable, but their initial KL differs (0.560586 vs 1.415642). These are finite-budget optimization counterexamples to a capacity-only story, not evidence for the requested neural-network seesaw or universal basin explanation.

**Prepared new CPU experiment.** `run_realizable_plateau_exp.py` defines D=32, width128, vocabulary64 tanh MLP students; teachers are a rank4 head edit with unchanged hidden features, an independently initialized width128 network, and an independently initialized width48 network. The latter has 4,720 parameters versus the student's 12,480 (2.6441×). All teachers are calibrated to initial KL 0.15 on an independent common calibration sample. Each seed uses the exact same student initialization across conditions. Zero-padded hidden units and head columns explicitly embed every teacher into the student architecture; the script asserts the resulting logit equality, rather than inferring realizability from size alone.

Three seeds (11/22/33), nine conditions per teacher, 81 training branches: baseline Adam LR1e-4, 640 updates; 4× duration; LR3e-3; FKL; anchored robust Renyi/Bhattacharyya objective; balanced context coverage; 8× larger batch with update matching; larger batch with presentation matching; and a 95% A→95% B→95% A source schedule, 640 updates per phase. Fresh batches are reused eight times per outer. RProx uses alpha=.5, power1, lambda=.1 and epsilon=.01, with a detached current-model anchor refreshed each outer.

The script records both heldout banks' RKL/FKL/entropy at initialization and every outer, before/after batch fits, relative hidden-parameter movement, and full-parameter batch-gradient cosine, negative-dot rate, coordinate sign disagreement and participation rank at baseline start/end. Initially aligned states are defined as the lower half of initial KL; their harm rate means increased KL, not reduced task accuracy. Larger-batch arms explicitly separate update and presentation budgets. Calibration and evaluation banks are separate, and heldout gradients are never used to optimize or select a condition.

This is exact conditional distillation on structured continuous multi-context states; it is not a multi-token autoregressive rollout simulator. Independent initialization changes feature representations but does not prove a distinct loss basin. A reversible seesaw, entropy bifurcation, or zero near-teacher residual is a hypothesis to test, not an assumption. All objectives have accessible agreement solutions in the unanchored setting, so none of those finite-time phenomena follows from realizability alone. Even successful reproduction would demonstrate a possible mechanism, not identify the unique cause of the LLM results.

Both Python files pass the required Ruff and Ruff-format hooks. Online initialization is the only attempted experiment execution; the training loop has not been runtime-validated. To execute with online access, from the repository root:

```bash
PYTHONUNBUFFERED=1 .venv-tim/bin/python /tmp/plateau-rootcause-exp/run_realizable_plateau_exp.py
```

The independent empirical audit can be repeated without network or GPU:

```bash
python /tmp/plateau-rootcause-exp/audit_repo.py
```

Outputs already saved: `repo_42_weight_pairs.csv`, `repo_50_conditions.csv`, `repo_clean_47_conditions.csv`, `repo_correlations.csv`, `repo_absorption_groups.csv`, `repo_raw_source_checks.csv`, `repo_audit_manifest.json`, `repo_pac_factors.csv`, `repo_parameter_residuals.csv`, `repo_rollout_12_r1.csv`, `repo_rollout_qwen_accuracy.csv`, `repo_supplementary_tables.csv`, `repo_supplementary_sources.json`, and `spectral-recomputed/spectral-summary.csv`. All paths are under `/tmp/plateau-rootcause-exp/`. The proposed new experiment's `endpoints.csv`, `curves.csv`, `batch_fit.csv`, `gradient_geometry.csv`, and `realizability_witness.csv` do not exist because training did not start.
