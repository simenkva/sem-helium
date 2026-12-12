#!/bin/bash
# Phase 1, step 2: the step on 1 to 255 worker processes (stage `workers` of propagate.py):
# strong-field mesh, J_max = 8, one-cell patches in single precision.
# Writes $HELIUM_WORK/workers-JOBID.json and a memory log. A full node in the devel QoS,
# at most 2 h = 512 billing units.
#SBATCH --job-name=helium-workers
#SBATCH --partition=small
#SBATCH --qos=devel
#SBATCH --time=02:00:00
#SBATCH --ntasks=1 --cpus-per-task=256
#SBATCH --mem-per-cpu=2900M
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/olivia/env.sh
source "$HELIUM_VENV/bin/activate"
mkdir -p "$HELIUM_WORK"
memlog "$HELIUM_WORK/workers-$SLURM_JOB_ID.mem" &
export HELIUM_JMAX=${HELIUM_JMAX:-8}
export HELIUM_WORKERS=${HELIUM_WORKERS:-1,16,32,64,128,255}
python scripts/propagate.py workers
cp figures/data/workers.json "$HELIUM_WORK/workers-$SLURM_JOB_ID.json"
git checkout -- figures/data/workers.json 2>/dev/null || true   # keep the laptop's numbers in the repo
