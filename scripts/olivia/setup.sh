#!/bin/bash
# Run once on an Olivia login node, from the repository root:
#     bash scripts/olivia/setup.sh
# Creates the Python environment with cvenv and the logs/ folder for the jobs.
set -eo pipefail
cd "$(dirname "$0")/../.."
source scripts/olivia/env.sh
if [[ ! -d $HELIUM_VENV ]]; then
    python -m venv "$HELIUM_VENV"
fi
source "$HELIUM_VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r scripts/olivia/requirements.txt
python -c "import numpy, scipy, matplotlib, sympy, threadpoolctl, yaml, pytest; \
print('numpy', numpy.__version__, 'scipy', scipy.__version__)"
deactivate   # cvenv saves the environment's archive here
mkdir -p logs
echo "Environment $HELIUM_VENV ready. Now: export SBATCH_ACCOUNT=nnXXXXk; sbatch scripts/olivia/01-check.sbatch"
