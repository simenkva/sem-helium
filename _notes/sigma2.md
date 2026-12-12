# Plan: running on Sigma2 (Olivia CPU first)

Written 2026-12-12. Machine facts from the NRIS documentation on that date (sources at the end).
Nothing here has been run on the clusters yet. The folder starts with `_` so Quarto does not render it into the book.

## The machines

| | Nodes | Per node | Max walltime | Billing |
|:--|:--|:--|:--|:--|
| Olivia `small` (default) | 88, max 1 per job | 256 cores (2 × AMD EPYC Turin, Zen5c), 741 GiB | 7 days | max(cores, 0.34 × GiB) per hour, so a full node is 256 units/h; not whole-node |
| Olivia `large` | 172, whole nodes, max 9 per job | same | 7 days | 256 units per node per hour |
| Olivia `accel` | 112 (max 80 per project) | 4 GH200 (96 GB HBM each), 288 ARM cores, 808 GiB | 7 days | separate GPU-hour quota |
| Olivia `--qos=devel` | | | 2 h | max 1152 units, 2 running jobs |
| Saga `bigmem` | 28 + 8 | 40 cores / 362 GiB; 64 cores / 3021 GiB | 14 days | memory 0.11 units per GiB |
| Saga `hugemem` | 2 | 64 cores, 6040 GiB | 14 days | memory 0.011 units per GiB |
| Betzy `normal` | 1340, whole nodes, 4 to 512 per job | 128 cores, 244 GiB | 4 days | 128 units per node per hour; below 8 nodes "discouraged" |
| Betzy `preproc` | 6, 1 per job | 128 cores, 1 TiB | 1 day | memory 0.52 units per GiB |

- Allocation periods: 1 April – 30 September and 1 October – 31 March. Unused quota is not carried over.
  - The current period ends 31 March 2027.
  - The October 2026 call had its deadline on 26 August 2026; check the call for the April 2027 period.
- Python on Olivia: no native pip/conda installs on the shared file system. `cvenv` (on a Python module of the NRIS/CPU stack) is required for pip packages; alternatives are `hpc-container-wrapper` or an Apptainer container. Launch MPI programs with `srun`.
- Directories: `$HOME` (20 GiB), `/cluster/work/projects/nnXXXXk` (job data, not backed up), `/cluster/projects/nnXXXXk` (software), `/localscratch/$SLURM_JOB_ID` per job.
- The documentation disagrees with itself in places:
  - CPU nodes: 252 on the overview page, but 88 + 172 = 260 in the partition table.
  - GPU nodes: 76 on the overview page, 112 elsewhere since the February 2026 expansion.

## What each target needs

| Target | Solver | Memory | Where |
|:--|:--|:--|:--|
| 2s2p ¹P resonance (J = 1, K = 0, 1) | exact `BlockLU`, complex shift | > 16 GB on the CAP mesh, tens to hundreds of GB converged | Olivia `small`, no code changes |
| HHG, 800 nm, 10¹⁴ W/cm², ~10⁷ unknowns, 40 J | Crank–Nicolson + `AdditiveSchwarz(single=True)` | about 300 GB of patch factors | one Olivia `small` node |
| Larger extent (higher intensity, longer wavelength: extent grows as λ²) | same | > 741 GiB | Olivia `large`, 2–9 nodes, needs MPI |
| Driven equations / 2PDI at a real energy, exact | `BlockLU` | up to several TB | Saga `hugemem` (cheap memory, 64 cores) |
| Double-electron recombination, 5×10⁸–10⁹ unknowns | cheaper patch solves, GPU Kronecker products | 30–60 TB with today's patches | Olivia `accel`, later |

### HHG on one node: estimate (updated after Phase 0, items 2 and 4)

- Patch factors in single precision (the book's section on patches):
  - one-cell patches: 7.5 GB per J, about 300 GB for 40 J;
  - two-cell patches: about 600 GB.
- Iterations at the peak of the field, 10¹⁴ W/cm², flat in J_max (the book's strong-field table):
  - one-cell: 17 in the length gauge, 20 in the velocity gauge;
  - two-cell: 13 and 15.
- Every GMRES iteration reads all factors once.
  - Peak memory bandwidth of a node: 24 channels × DDR5-6000, about 1.1 TB/s.
  - One-cell patches, 300 GB × 17–20: at least about 6 s per step.
  - Two-cell patches, 600 GB × 13–15: at least about 8 s per step.
  - So use one-cell patches, which also leave 440 GiB free on the node.
- Steps: 1100 a.u. (ten cycles) at Δt = 0.05 is 22 000 steps.
  - That gives about 35 h at the bandwidth limit, perhaps 70 h in practice.
  - So one 7-day job: about 10 000–20 000 billing units per run.

## Phases

### Phase 0: on the laptop, before the cluster

1. **Parallel step on one node.** **Done**, with worker processes instead of threads.
   - **Threads are unsafe.** With SciPy 1.17's OpenBLAS, `getrf` and `getrs` called from several threads at once return wrong numbers (relative errors up to 1e135), even with BLAS held to one thread. SciPy's sparse products are safe, but on threads they gain nothing: the GIL is held between the small operations.
   - **Design:** `solver.Patches(cells, single, workers)` given to `CrankNicolson` as `factor` starts `PatchWorkers`.
     - The patches of all J are spread over the workers, largest first to the least loaded. Each worker factors and keeps its own patches.
     - The products with the step matrix run on the same workers: about 4 row chunks per worker. M + i dt/2 H0 is combined into one Kronecker sum, with the terms of equal U merged.
     - Vectors pass through shared memory. Workers are started by spawn, with BLAS held to one thread.
   - **Found on the way: dense operator factors.** The Kronecker (v, w) factors were stored dense, 17 GB per J on the strong-field mesh, though only 0.1–0.9 % nonzero. At HHG size that would have been about 2 TB. They are now CSR, 107 MB per J there. Assembly and factorization also got faster.
   - **Laptop benchmark** (stage `workers`; strong-field mesh, J_max = 4, 354 000 unknowns, 8 workers):

     | Part | 1 worker | 8 workers | Speed-up |
     |:--|--:|--:|--:|
     | Solve of one peak-field step, 17 iterations | 21.7 s | 4.4 s | 5.0× |
     | Products | 0.62 s | 0.076 s | 8.2× |
     | Preconditioner | 0.61 s | 0.16 s | 3.9× |
     | Factorization and setup | 103 s | 26 s | 4.0× |

   - Setup is partly serial in the parent: building the product rows and restricting the patches. Improve this if it matters at 256 workers.
2. **Single-precision patch factors** (complex64), with GMRES and the products in double precision. **Done.**
   - `single=True` on `BlockLU` and `AdditiveSchwarz`; the outer solver is the new `solver.fgmres`.
   - Same iterations and true residual as in double precision; half the memory; solves 7–44 % faster.
   - The absorber run agrees with `BlockLU` to 3.9e-13.
   - Stage `single`.
3. **Checkpoint/restart** in `CrankNicolson.run`. **Done.**
   - `run(..., checkpoint=path, interval=3600)` saves the state, the step, the records (JSON) and the iteration counts. The file is written to a temporary name and then renamed, so it is never half-written.
   - The same call with an existing checkpoint continues from it. A run that is interrupted, resumed or extended gives exactly the state and records of an uninterrupted run (tested).
   - SIGTERM and SIGUSR1 save a checkpoint and stop with SystemExit. Use `#SBATCH --signal=B:USR1@600` and requeue.
   - The factors are rebuilt on restart, which takes minutes. The observables are the records in the checkpoint; a separate stream to disk was not needed.
4. **Strong-field iteration counts.** **Done** (stage `strongfield`).
   - Setup: 800 nm, peak field, 48 bohr, K_max = 2, J_max = 2, 4, 8.
   - One-cell patches: 17 without field. At 10¹⁴: 17 (length), 20 (velocity). At 4×10¹⁴: 19 and 26.
   - No growth from J_max = 4 to 8.

Result: one node is enough for HHG at 10¹⁴ W/cm². Phase 0 is done (2026-12-12).

**HHG driver: `scripts/hhg.py`** (written 2026-12-12).
- Configurations:
  - `test`: minutes on a laptop.
  - `small`: the strong-field mesh, J_max = 8, 4 cycles.
  - `production`: the book's estimate. u to 10 bohr with p = 5; v, w to 70 bohr with p = 7; absorber on the last two cells; J_max = 40, |K| ≤ 2; 10 cycles; Δt = 0.05.
- Options: gauge, intensity, wavelength, cycles, Δt, J_max, K_max, η, patch cells, single/double precision, workers.
- **Records** every 0.5 a.u.: E, A, the norm, the population per J, <z_r>, the dipole velocity (with the κA/μ term in the velocity gauge), iterations, and s/step.
- **Snapshots**, 4 per cycle plus the start and the end:
  - the probability map over the (v, w) node pairs per J;
  - the populations;
  - the full state, unless `--no-states` (160 MB each at production size; about 6.5 GB for 10 cycles).
- `spectrum OUTDIR`: the harmonic spectrum from <z> (ω⁴|d|²) and from the velocity (ω²|v|²), with a Hann window, up to the cutoff estimate.
- `density OUTDIR [--spacing 0.1] [--radius 10] [--plot]` (`helium_sem/density.py`): for each snapshot with a state, per J,
  - ρ_J(r1, r2) on a lattice (trapezoid in u along each line u + w = r1, u + v = r2), the radial density, the intracule, the (v, w) map, the norm;
  - the probability with both electrons within the radius, one beyond, both beyond (ionization and double ionization);
  - stored as stepNNNNNNN.density.npz; with `--plot`, a PNG with log ρ(r1, r2), D(r) and the populations.
  - Second order in the spacing: norm error about 5e-4 at 0.1, 1e-4 at 0.05.
  - Run it in a separate `small` job after the propagation (not on the login node); it reads one state at a time. Time per snapshot at production size not yet measured (lattice about 100 × 700 × 700 points per J and K at spacing 0.1).
- Tested on a laptop (test mesh, J_max = 2, 1 cycle, Δt = 0.2, 4 workers):
  - stopped with SIGUSR1 at t = 20, then resumed with the same command, to the end;
  - 17–19 iterations per step, as for the random right-hand sides;
  - the maps sum to the norm.
- **To measure in Phase 1:** memory beyond the patch factors. The parent keeps the operators, and the workers hold their rows of P, M and both dipole couplings. Estimated 50–100 GB each at production size; measure it with `small` before trusting the 741 GiB margin.

### Phase 1: port and benchmark (Olivia `small`, `devel` QoS)

Job scripts in `scripts/olivia/` (written 2026-12-12, not yet run there; usage in its README):

| Script | What | Resources | Billing units |
|:--|:--|:--|--:|
| `setup.sh` | Python module + cvenv environment, pip packages from `requirements.txt` | login node | 0 |
| `01-check.sbatch` | the BLAS NumPy/SciPy use, `blas_threads.py` (LU on 16 and 32 threads against serial), `pytest` | devel, 32 cores, 1 h limit | ≤ 64 |
| `02-workers.sbatch` | stage `workers`: J_max = 8, workers 1, 16, 32, 64, 128, 255 | devel, full node, 2 h limit | ≤ 512 |
| `03-hhg-small.sbatch` | `hhg.py run --config small` (706 440 unknowns, 4 cycles, about 8 800 steps) | full node, 12 h limit, requeues itself | est. 250–750 |
| `04-post.sbatch` | `spectrum` and `density --plot` of the run; times one snapshot | 16 cores, 64 GB, 4 h limit | ≤ 90 |
| `05-hhg-production.sbatch` | the production run, Phase 2 | full node, 7 days | ≤ 43 000 |

- `blas_threads.py` reports UNSAFE on the laptop (Anaconda OpenBLAS 0.3.33: relative error 4e77). If it reports SAFE on Olivia, threads are an option again, but processes work either way.
- From 02: where the preconditioner and the products stop scaling, and the setup time against the step time. Compare the time per GMRES iteration with the bandwidth bound (factor bytes / 1.1 TB/s).
- From 03: the memory log (cgroup peak and PSS every 30 s) gives the memory beyond the patch factors; scale it to production before trusting the 741 GiB margin.
- From 04: the time per density snapshot.
- First science run afterwards: the 2s2p ¹P position and width with exact `BlockLU`.

Facts the scripts rely on (NRIS docs, 2026-12-12):
- Olivia has no `/cluster/work/users`; output goes to `/cluster/work/projects/nnXXXXk/$USER/helium`.
- Small jobs give memory as `--mem-per-cpu`: 2900M × 256 = 725 GiB. Billing max(256, 0.34 × 725) = 256 units per hour, so the whole node's memory costs nothing extra.
- cvenv is "currently required on Olivia" for pip packages. It keeps the environment as an archive and unpacks it to node-local scratch in a job, so 255 spawned workers do not load Python from Lustre.
- The project goes in `SBATCH_ACCOUNT` (or `--account`), so the scripts carry no project number.

Restarts: `--signal=B:USR1@600` and `exec python`, so Python receives the signal, saves the checkpoint and runs `scontrol requeue`. The new start runs the same command, which continues from `OUT/checkpoint.npz`.

### Phase 2: production (Olivia `small`)

- HHG at 800 nm, 10¹⁴ W/cm².
- Convergence in J_max, K_max, mesh, absorber and Δt: about 10 runs.

### Phase 3: when needed

- MPI for Olivia `large`, following the same pattern as `PatchWorkers`.
  - The ranks own patches and product rows. Rank 0 runs GMRES.
  - Each request broadcasts one vector and gathers one: 160 MB at 10⁷ unknowns.
- Saga `hugemem` for exact solves at a real energy beyond 741 GiB.
- Olivia `accel` only if the budget allows; CPU nodes are preferred for cost. A GPU port (batched patch solves) would be needed first.
- Betzy only once the MPI version exists and Olivia quota is short.

## Quota

| Item | Billing units |
|:--|--:|
| Development and benchmarks | about 50 000 |
| 2s2p ¹P | under 10 000 |
| HHG campaign (about 10 runs) | 100 000 – 200 000 |
| **Request on Olivia CPU** | **0.3 – 0.5 million per period** |

If the group already has an NRIS project, an extra allocation in the current period may cover Phases 0–1.

## Sources

- https://documentation.sigma2.no/hpc_machines/olivia/overview.html
- https://documentation.sigma2.no/hpc_machines/olivia.html
- https://documentation.sigma2.no/jobs/job_types/olivia_job_types.html
- https://documentation.sigma2.no/hpc_machines/olivia/software_stack.html
- https://documentation.sigma2.no/jobs/projects_accounting.html
- https://documentation.sigma2.no/jobs/job_types/saga_job_types.html
- https://documentation.sigma2.no/jobs/job_types/betzy_job_types.html
- https://documentation.sigma2.no/hpc_machines/hardware_overview.html
- https://documentation.sigma2.no/software/userinstallsw/cvenv.html
- https://documentation.sigma2.no/jobs/job_scripts/olivia_job_scripts.html
- https://documentation.sigma2.no/files_storage/clusters.html
- https://www.sigma2.no/node/435 (call for resources)
- https://www.sigma2.no/sites/default/files/2026-01/Guidelines-RFK-2026.1-Final_0.pdf
