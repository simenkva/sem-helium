# Sourced by setup.sh and by every job script, from the repository root.
# The NRIS CPU stack, Python and the cvenv environment that Olivia requires for pip packages.
# Override with HELIUM_PYTHON_MODULE and HELIUM_VENV if the defaults do not exist
# (`module spider Python` lists the versions).

module load NRIS/CPU
module load "${HELIUM_PYTHON_MODULE:-Python/3.13.5-GCCcore-14.3.0}"
module load cvenv/0.1.0
HELIUM_VENV=${HELIUM_VENV:-$HOME/helium-venv}

# Output under the project's work area (Olivia has no /cluster/work/users).
if [[ -n ${SLURM_JOB_ACCOUNT:-} ]]; then
    HELIUM_WORK=${HELIUM_WORK:-/cluster/work/projects/$SLURM_JOB_ACCOUNT/$USER/helium}
fi

# One BLAS thread per process: the parallelism is in the worker processes.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Every 30 s: the job's cgroup memory (current and peak) and the summed PSS of this
# user's processes on the node (shared memory counted once). Usage: memlog FILE &
memlog() {
    local cg peak current pss
    set +e +o pipefail   # runs in its own subshell (memlog FILE &); unreadable processes must not stop it
    cg=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
    cg=/sys/fs/cgroup${cg%%/job_${SLURM_JOB_ID}*}/job_${SLURM_JOB_ID}
    echo "# unix_time cgroup_current_bytes cgroup_peak_bytes pss_bytes  ($cg)" >> "$1"
    while true; do
        current=$(cat "$cg/memory.current" 2>/dev/null || echo -)
        peak=$(cat "$cg/memory.peak" 2>/dev/null || echo -)
        pss=$(cat /proc/[0-9]*/smaps_rollup 2>/dev/null | awk '/^Pss:/ {s += $2} END {print s * 1024}')
        echo "$(date +%s) $current $peak $pss" >> "$1"
        sleep 30
    done
}
