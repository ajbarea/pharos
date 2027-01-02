---
description: When Pharos needs a Slurm cluster, the jobs to submit, and the two mistakes that cost the most time.
---

# Running on a cluster

Most of Pharos runs on a laptop. Two jobs need more graphics memory than a laptop has:
models above about 8B, and training an adapter.

| Work | Where | Why |
| :--- | :--- | :--- |
| The corpus, the gate, tests, docs | Your machine | No model is called |
| Models up to about 8B | Your machine | They fit on an 8 GB card at 4 bits |
| Models above 8B, such as Qwen 14B | Cluster | About 9 GB at 4 bits |
| Training an adapter | Cluster | 16 to 24 GB |

Do not mix machines inside one comparison. A model's answers can change a little from one
platform to another, even at temperature 0, so every file in `results/` records where it ran.

## The jobs

```bash
# 1. Set up the environment, once
bash cluster/setup-env.sh

# 2. Check everything that needs no GPU
sbatch cluster/verify.sbatch

# 3. Check PyTorch and PEFT on a GPU
sbatch cluster/gpu-probe.sbatch

# 4. Download the models on a CPU node, then run the sweep when that is done
PRE=$(sbatch --parsable cluster/prefetch-models.sbatch)
sbatch --dependency=afterok:$PRE cluster/sweep.sbatch
```

Every job but `gate-determinism.sbatch`, which uses no model, keeps its downloads under your
home folder (`HF_HOME`), so the next node does not fetch them again. The models and data are
public, so no Hugging Face token is needed. Without one you may see rate-limit warnings.

## Two mistakes that cost the most time

**Too many threads.** Slurm may give a job 8 of a node's 96 cores. `numpy` and
`scikit-learn` see all 96 and start that many threads, twelve for each core the job has, and
the job crawls. Every Pharos job that computes sets `OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`.
The gate and the adapter runs also log a mismatch when they start:

```json
{"event": "run.context", "machine_cpus": 96, "usable_cpus": 8, "thread_limits": {"OMP_NUM_THREADS": null}, "oversubscription_risk": true}
```

**Work tied to your login.** An `srun` session or a download in the background stops when
your connection drops. Use `sbatch`, and chain the steps with `--dependency=afterok:<job_id>`
as above, so no GPU waits for a download.

## What has run on one

* **The gate, on a second machine.** The corpus was the same, bit for bit. Two of seven
  surface baselines differed by about 0.00001, because the math library uses different code
  on each processor. No verdict changed. `sbatch cluster/gate-determinism.sbatch` runs it
  again, and `scripts/measure_gate_determinism.py --compare` shows the difference.
* **The adapters** of [finding 6](findings/06-fine-tuning.md) and [finding
  10](findings/10-inherited-standards.md), on an A100 with 40 GB.
* **The 14B model** of [finding 3b](findings/03b-over-escalation.md).
