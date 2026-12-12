"""Is LAPACK's LU safe to call from several threads at once?

With SciPy's bundled OpenBLAS on the laptop, getrf and getrs called from several
threads return wrong numbers, which is why the patches run on worker processes.
This factors and solves the same complex matrices serially and on threads, with
BLAS held to one thread, and prints the largest relative difference: zero (or
round-off) means safe. Usage: python scripts/olivia/blas_threads.py [threads]
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy
from scipy.linalg import lu_factor, lu_solve
from threadpoolctl import threadpool_info, threadpool_limits


def work(a, b):
    return lu_solve(lu_factor(a, check_finite=False), b, check_finite=False)


def main(threads):
    rng = np.random.default_rng(1)
    n, count = 300, 8 * threads
    mats = [rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)) + 30 * np.eye(n)
            for _ in range(count)]
    rhs = [rng.standard_normal((n, 4)) + 0j for _ in range(count)]
    print(f"numpy {np.__version__}, scipy {scipy.__version__}")
    for lib in threadpool_info():
        print(f"  {lib.get('internal_api')} {lib.get('version')} ({lib.get('threading_layer')}): "
              f"{lib.get('filepath')}")
    with threadpool_limits(1):
        serial = [work(a, b) for a, b in zip(mats, rhs)]
        worst = 0.0
        for _ in range(5):
            with ThreadPoolExecutor(threads) as pool:
                par = list(pool.map(work, mats, rhs))
            worst = max(worst, max(np.linalg.norm(x - y) / np.linalg.norm(y)
                                   for x, y in zip(par, serial)))
    verdict = "SAFE" if worst < 1e-12 else "UNSAFE"
    print(f"{threads} threads, {count} LU factor+solve of size {n}, 5 rounds: "
          f"largest relative difference {worst:.2e}  -> {verdict}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
