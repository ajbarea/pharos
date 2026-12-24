#!/usr/bin/env bash
#SBATCH --job-name=pharos-gate-determinism
#SBATCH --partition=tier3
#SBATCH --account=fl-mlm
#SBATCH --qos=qos_tier3
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=cluster/logs/%x-%j.out
#SBATCH --error=cluster/logs/%x-%j.err
#
# The cluster half of the cross-machine check.
#
# The corpus is bit-identical on a WSL laptop and an RHEL 9 cluster node; the surface
# baselines are not quite, on 2 of 7 seeds. Both facts depend on the generator, so the
# check has to be redone after every generator change.
#
# This exists so the repeat is one command rather than an improvisation. Run the same
# script on the laptop, sync this artifact back, and diff them:
#
#   sbatch cluster/gate-determinism.sbatch
#   uv run python scripts/measure_gate_determinism.py --out results/gate_determinism.json
#   uv run python scripts/measure_gate_determinism.py --compare \
#       results/gate_determinism.json results/gate_determinism-cluster.json
#
# `--compare` refuses when the two artifacts carry different corpus digests: a difference
# would then say nothing about the machines, which is the only thing being asked.
#
# No GPU, deliberately. The gate is deterministic and model-free -- generation, the
# label lattice, the surface probes and the permutation null are all CPU. Holding an
# A100 to run it would idle a scarce resource, which RC cancels jobs for.
#
# Sized from the laptop run: seven seeds at 400 events take about two minutes there.
# Thirty minutes is generous for a slower node and still small enough to backfill.
set -euo pipefail

export PATH="$HOME/bin:$HOME/.local/bin:$PATH"

# Pin numerical thread pools to the allocation. numpy and scikit-learn size their pools
# from the machine's CPU count while the Slurm cgroup schedules only --cpus-per-task of
# them, which does not error and simply crawls. It matters more here than elsewhere:
# thread count changes reduction order in a parallel BLAS, and a different reduction
# order is exactly the way a floating-point result stops being bit-identical. Pinning it
# means a mismatch is a real finding rather than an artifact of how busy the node was.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

cd "$SLURM_SUBMIT_DIR"
mkdir -p cluster/logs results
export PHAROS_LOG_FILE="cluster/logs/$SLURM_JOB_NAME-$SLURM_JOB_ID.jsonl"

echo ">>> node $(hostname)  |  $(nproc) cpus  |  $(uname -m)  |  $(uname -r)"
echo ">>> commit $(git rev-parse --short=12 HEAD)  dirty=$(git status --porcelain --untracked-files=no | wc -l)"

uv run python scripts/measure_gate_determinism.py \
    --out results/gate_determinism-cluster.json

echo
echo ">>> done. Sync it back and compare:"
echo "    rsync -az sporc:~/ajsoftworks/pharos/results/gate_determinism-cluster.json results/"
echo "    uv run python scripts/measure_gate_determinism.py --compare \\"
echo "        results/gate_determinism.json results/gate_determinism-cluster.json"
