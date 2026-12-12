#!/bin/bash
# Phase 1, step 4: the harmonic spectrum and the densities of the snapshots of a run,
# with a figure per snapshot. The log gives the time per snapshot, needed to plan the
# post-processing at production size. Run after 03 (or 05) with
#     sbatch --dependency=afterok:JOBID scripts/olivia/04-post.sbatch
# and OUT=... in the environment for another run than hhg-small.
#SBATCH --job-name=helium-post
#SBATCH --partition=small
#SBATCH --time=04:00:00
#SBATCH --ntasks=1 --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/olivia/env.sh
source "$HELIUM_VENV/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
OUT=${OUT:-$HELIUM_WORK/hhg-small}
memlog "$OUT/memory-post.log" &
python scripts/hhg.py spectrum "$OUT"
python scripts/hhg.py density "$OUT" --plot
