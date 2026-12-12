# Jobs for Olivia (Sigma2), CPU nodes

Phase 1 of the plan in `_notes/sigma2.md`. Everything runs from the repository root.

```bash
git clone https://github.com/simenkva/sem-helium.git && cd sem-helium
bash scripts/olivia/setup.sh                 # once, on the login node: cvenv + pip packages
export SBATCH_ACCOUNT=nnXXXXk                # the project; or sbatch --account=...
sbatch scripts/olivia/01-check.sbatch        # BLAS, thread safety, pytest   (devel, ~15 min)
sbatch scripts/olivia/02-workers.sbatch      # step on 1..255 workers, J_max 8 (devel, full node, < 2 h)
sbatch scripts/olivia/03-hhg-small.sbatch    # HHG, config small (full node, est. 1-3 h)
sbatch --dependency=afterok:JOBID scripts/olivia/04-post.sbatch   # spectrum + densities of 03
```

- Logs go to `logs/`; results to `/cluster/work/projects/$SBATCH_ACCOUNT/$USER/helium/`
  (override with `HELIUM_WORK`, and the run folder with `OUT`).
- Each job logs memory every 30 s: the job's cgroup (current and peak) and the PSS of
  the processes. The jobs request the whole node's memory, which costs nothing extra:
  billing is max(cores, 0.34 × GiB), and 256 cores dominate.
- `05-hhg-production.sbatch` is the production run, for after 02 and 03.

Not yet tried on Olivia; check on the first login:
- `module spider Python` and `module spider cvenv`: if `Python/3.13.5-GCCcore-14.3.0` is
  missing, set `HELIUM_PYTHON_MODULE`. `module help cvenv/0.1.0` says how cvenv expects
  the environment's path; `HELIUM_VENV` (default `~/helium-venv`) sets it.
- Whether pip on the login node needs the proxy of the NRIS docs
  (`export https_proxy=http://10.63.2.48:3128/`).
