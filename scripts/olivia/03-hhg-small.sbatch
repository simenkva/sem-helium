#!/bin/bash
# Phase 1, step 3: a real HHG run with the `small` configuration (strong-field mesh to
# 48 bohr, J_max = 8, 4 cycles, 800 nm, 1e14 W/cm^2, velocity gauge) on a full node.
# Measures the step time and the memory beyond the patch factors (memory log next to
# the output). Estimated 1-3 h; the time limit leaves room. Checkpoints hourly; on the
# time limit it saves, requeues itself and continues from the checkpoint.
# Afterwards: sbatch --dependency=afterok:JOBID scripts/olivia/04-post.sbatch
#SBATCH --job-name=helium-hhg-small
#SBATCH --partition=small
#SBATCH --time=12:00:00
#SBATCH --ntasks=1 --cpus-per-task=256
#SBATCH --mem-per-cpu=2900M
#SBATCH --signal=B:USR1@600
#SBATCH --requeue --open-mode=append
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/olivia/env.sh
source "$HELIUM_VENV/bin/activate"
OUT=${OUT:-$HELIUM_WORK/hhg-small}
mkdir -p "$OUT"
memlog "$OUT/memory.log" &
echo "start $(date -Is) on $(hostname -s), restart count ${SLURM_RESTART_COUNT:-0}"
# exec: Python receives USR1 itself, saves the checkpoint and requeues.
exec python scripts/hhg.py run --config small --gauge velocity --out "$OUT" --requeue
