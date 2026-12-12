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
- Python on Olivia: no native pip/conda installs on the shared file system. Use the NRIS/CPU module stack (SciPy-bundle) plus `cvenv` or `hpc-container-wrapper`, or an Apptainer container. Launch MPI programs with `srun`.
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

1. **Threaded preconditioner.**
   - SciPy's LU solves release the GIL: on 8 threads, independent `lu_solve` calls ran 4.3× faster.
   - So one node can work through all (J, patch) solves from shared memory with a thread pool, BLAS single-threaded, no MPI.
   - Parallelize the factorization the same way.
2. **Single-precision patch factors** (complex64), with GMRES and the products in double precision. **Done.**
   - `single=True` on `BlockLU` and `AdditiveSchwarz`; the outer solver is the new `solver.fgmres`.
   - Same iterations and true residual as in double precision; half the memory; solves 7–44 % faster.
   - The absorber run agrees with `BlockLU` to 3.9e-13.
   - Stage `single`.
3. **Checkpoint/restart** in `CrankNicolson.run`.
   - Save the state, t, the step count and observables to `/cluster/work` every hour or so, using `storage.py`.
   - Rebuild the factors on restart.
   - Stream the dipole and acceleration to disk.
4. **Strong-field iteration counts.** **Done** (stage `strongfield`).
   - Setup: 800 nm, peak field, 48 bohr, K_max = 2, J_max = 2, 4, 8.
   - One-cell patches: 17 without field. At 10¹⁴: 17 (length), 20 (velocity). At 4×10¹⁴: 19 and 26.
   - No growth from J_max = 4 to 8.

Result: one node is enough for HHG at 10¹⁴ W/cm². Remaining Phase 0 work: items 1 (threads) and 3 (checkpointing).

### Phase 1: port and benchmark (Olivia `small`, `devel` QoS)

- Clone the public repository and build the environment the NRIS way; check which BLAS NumPy/SciPy use on Zen5.
- Run `pytest`, then `scripts/propagate.py schwarz`, and compare timings with the laptop.
- Measure time per step against thread count, and the memory bandwidth actually reached.
- First science run: the 2s2p ¹P position and width with exact `BlockLU`.

### Phase 2: production (Olivia `small`)

- HHG at 800 nm, 10¹⁴ W/cm².
- Convergence in J_max, K_max, mesh, absorber and Δt: about 10 runs.

### Phase 3: when needed

- MPI over J (mpi4py) for Olivia `large`.
  - Rank 0 runs GMRES; the ranks own the (J, patch) factors.
  - Each preconditioner apply broadcasts and reduces one vector: 160 MB at 10⁷ unknowns.
- Saga `hugemem` for exact solves at a real energy beyond 741 GiB.
- Olivia `accel` (GPU-hour quota) for double-electron recombination, after cheaper patch solves.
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
- https://www.sigma2.no/node/435 (call for resources)
- https://www.sigma2.no/sites/default/files/2026-01/Guidelines-RFK-2026.1-Final_0.pdf
