# Base offline Full-FKL → online Full-RKL reversal at u160

Run from this directory. The first command checks all three plans locally. The second submits them to HQ.

```bash
bash submit_bistability_threshold.sh --dry-run
bash submit_bistability_threshold.sh
```

## Protocol

We vary only the starting weights for Qwen3-1.7B-Base learning from Qwen3-4B-Instruct-2507. Offline update counts in the arm names precede a fresh online optimizer. The [endpoint study](../README.md) supplies matched cold and warm controls.

| Arm                          | Offline LR | Offline updates | Train FKL / diagnostic RKL | Online u0 Math5                   |
| ---------------------------- | ---------- | --------------: | -------------------------- | --------------------------------- |
| `base-lr1e6-u160-to-opd-rkl` | 1e-6       |             160 | 0.286 / 0.665              | Evaluate independently if missing |
| `base-lr1e6-u480-to-opd-rkl` | 1e-6       |             480 | 0.236 / 0.553              | Reuse offline u480                |
| `base-lr1e5-u160-to-opd-rkl` | 1e-5       |             160 | 0.236 / 0.527              | Reuse offline u160                |

Each `ckpts/uN/hf` contains one BF16 safetensors file, tokenizer and chat template. The warm u960 configuration matches all three, including nested `rope_parameters.rope_theta = 1000000`. Load directly. Both rollout and evaluation stop on 151643 or 151645.

The script derives each YAML and job graph from `base-warmup-u960-to-opd-rkl-r16-u640` under `mirroropd_store/models`, using its `config.yaml` and `logs/hq/workflow_u320.toml`. It shortens the budget to 10 outer iterations × 16 updates, isolates tracking paths, and adds taskset pinning. Full-vocabulary RKL uses B=256, constant AdamW LR 1e-6 and a 16,384-token response cap. Training and Math5 each request eight GPUs and 64 CPUs under `gpu_guard run`. The historical 16-CPU export requires a worker with at least 16 cores.

The [HQ launcher](../../../../launchers/hq.py) uses `hq job submit-file` for dependencies and `pin = "taskset"` for CPU affinity. Each graph runs training → HF export of `ckpts/global_step_10` → Math5 evaluation via [eval.py](../../../../launchers/eval.py) (historical `ff7b2ecd0` runs invoked `ff7b2ecd0:examples/mirroropd/tools/run_math5_n32_eval.py`). Slot sharding uses 0.92 GPU memory utilization, 512 sequences and 32 grading workers. Temperature 1, top-p 0.95, seed 42 and a 24,576-token cap apply to 32 samples per AMC23/AIME24–26 question and four per MATH-500 question.

Check each arm's `TRAIN_COMPLETE` for update 160 and a live SwanLab URL. Require 6,160 responses and scores in `evals/u160/math5_n32/results/complete.json`. Arm 1's new baseline goes under `evals/u0`. If submission stops partway, inspect existing HQ jobs and arm directories before retrying. Preflight refuses to overwrite them.

## Preregistered test

At online u160, average within each dataset, then weight the five datasets equally. Strict accuracy (s24K) credits correct responses ending in `stop`. Stop and Rep are fractions ending in `stop` and `repetition`. Report Raw and length-cap rates alongside them. Compare with the same-horizon controls, in percent.

| Control              |  s24K |  Stop |   Rep |
| -------------------- | ----: | ----: | ----: |
| Base u0 → RKL        |  5.20 |  5.36 | 50.20 |
| Base 1e-5 u960 → RKL | 32.52 | 66.76 | 18.70 |

For each metric use $z=(x-C)/(W-C)$ with the cold and warm values above. This also orients lower repetition toward warm. Call an arm cold if all three values are at most 0.25, warm if all are at least 0.75, and otherwise unresolved. These quartile cutoffs are operational choices for this screen.

- **Switch prediction.** Arm 1 is cold and arm 3 warm. With a cold arm 1, a warm arm 2 brackets $u^\star$ in $(160,480]$ at 1e-6. A cold arm 2 leaves the crossing above 480 if it exists, despite arms 2 and 3 matching on train FKL. At 1e-5 a warm arm 3 gives $(0,160]$. These bounds assume monotone switching within each LR.
- **Smooth alternative.** If arms 1 and 2 both lie strictly between 0.25 and 0.75 on all metrics and improve in order, favor a graded response over the predicted sharp split. A warm arm 1 or cold arm 3 falsifies the predicted placement. Discordant metrics or reversed ordering leave a single threshold unresolved.

Report changes from each offline baseline to distinguish recovery from preservation. A single seed at one online horizon can support a switching pattern. Establishing stable attractors or hysteresis requires additional trajectories.
