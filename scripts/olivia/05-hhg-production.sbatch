#!/bin/bash
# Phase 2: the production run (about 1e7 unknowns, J_max = 40, 10 cycles). Submit only
# after 02 and 03 have shown the step time and that the memory fits. Up to 7 days =
# about 43 000 billing units; checkpoints hourly, requeues itself on the time limit.
#SBATCH --job-name=helium-hhg-production
#SBATCH --partition=small
#SBATCH --time=7-00:00:00
#SBATCH --ntasks=1 --cpus-per-task=256
#SBATCH --mem-per-cpu=2900M
#SBATCH --signal=B:USR1@600
#SBATCH --requeue --open-mode=append
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/olivia/env.sh
source "$HELIUM_VENV/bin/activate"
OUT=${OUT:-$HELIUM_WORK/hhg-production}
mkdir -p "$OUT"
memlog "$OUT/memory.log" &
echo "start $(date -Is) on $(hostname -s), restart count ${SLURM_RESTART_COUNT:-0}"
exec python scripts/hhg.py run --config production --gauge velocity --out "$OUT" --requeue
