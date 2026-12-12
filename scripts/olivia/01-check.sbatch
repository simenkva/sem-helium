#!/bin/bash
# Phase 1, step 1: the environment, the BLAS in use, its thread safety, and the tests.
# About 15 minutes; costs at most 64 billing units.
#SBATCH --job-name=helium-check
#SBATCH --partition=small
#SBATCH --qos=devel
#SBATCH --time=01:00:00
#SBATCH --ntasks=1 --cpus-per-task=32
#SBATCH --mem-per-cpu=2G
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/olivia/env.sh
source "$HELIUM_VENV/bin/activate"
echo "node $(hostname -s), $(nproc) cores in the job, $(lscpu | awk -F: '/Model name/ {print $2}' | xargs)"
python --version
python -c "import numpy; numpy.show_config()"
python scripts/olivia/blas_threads.py 16
python scripts/olivia/blas_threads.py 32
python -m pytest code/tests -q
