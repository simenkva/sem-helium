"""Shift-invert Lanczos with a block Cholesky factorization along u.

Carried over from the H2+ package ``hylleraas_sem``; only the default shift differs.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy.linalg import LinAlgError, cholesky, solve_triangular
from scipy.sparse.linalg import LinearOperator, eigsh

from .operators import KroneckerSum, Problem

_pools, _local, _blas = {}, threading.local(), []


def _mark_worker():
    _local.worker = True


def parallel(jobs, threads=1):
    """Run the callables ``jobs`` and return their results in order.

    With threads > 1 they run on a shared pool of that many threads, with BLAS held
    to one thread meanwhile. A job that calls ``parallel`` itself runs its own jobs
    serially. Only for jobs that are safe on threads: SciPy's sparse products are
    (they release the GIL), but LAPACK factorizations and triangular solves are not
    with every BLAS. With the OpenBLAS of SciPy 1.17 concurrent getrf and getrs
    calls return wrong numbers, so the factorizations and patch solves run in
    worker processes instead.
    """
    jobs = list(jobs)
    if threads <= 1 or len(jobs) <= 1 or getattr(_local, "worker", False):
        return [job() for job in jobs]
    if threads not in _pools:
        _pools[threads] = ThreadPoolExecutor(threads, initializer=_mark_worker)
    if not _blas:
        from threadpoolctl import ThreadpoolController

        _blas.append(ThreadpoolController())
    with _blas[0].limit(limits=1):
        return list(_pools[threads].map(lambda job: job(), jobs))


class ShiftedCholesky:
    """Cholesky factorization of A - shift M, block tridiagonal in the u cells.

    Block e holds the u nodes of cell e to the right of its left interface.
    Only the last node of a block, the interface, couples to the next block.
    The factorization succeeds exactly when shift lies below the discrete
    spectrum, so success also certifies a lower bound for that spectrum.
    """

    def __init__(self, problem, shift):
        A, M = problem.A, problem.M
        self.n = n = A.block_shape[1]
        line = problem.line_u
        # The last cell loses its right end node, which is the Dirichlet node.
        self.blocks = [
            nodes[nodes < line.size]
            for nodes in (line.dofs(e)[(e > 0) :] for e in range(line.n_cells))
        ]
        # Degree one in the last cell leaves no node of its own there.
        self.blocks = [nodes for nodes in self.blocks if nodes.size]
        self.L, self.E = [], []
        for e, nodes in enumerate(self.blocks):
            D = np.zeros((nodes.size * n,) * 2, order="F")
            A.add_dense_block(D, nodes, nodes)
            M.add_dense_block(D, nodes, nodes, -shift)
            if e:
                # E = L_last^{-1} (interface row of the coupling block).
                interface = self.blocks[e - 1][-1:]
                E = np.zeros((n, nodes.size * n), order="F")
                A.add_dense_block(E, interface, nodes)
                M.add_dense_block(E, interface, nodes, -shift)
                E = solve_triangular(
                    self.L[-1][-n:, -n:], E, lower=True, check_finite=False
                )
                D -= E.T @ E
                self.E.append(E)
            try:
                L = cholesky(D, lower=True, overwrite_a=True, check_finite=False)
            except LinAlgError as err:
                raise ValueError(
                    f"A - ({shift}) M is not positive definite: the shift must lie "
                    "below the lowest eigenvalue"
                ) from err
            self.L.append(L)

    def solve(self, b):
        n, y = self.n, []
        b = np.asarray(b).reshape(-1)
        for e, nodes in enumerate(self.blocks):
            rhs = b[nodes[0] * n : (nodes[-1] + 1) * n].copy()
            if e:
                rhs -= self.E[e - 1].T @ y[-1][-n:]
            y.append(solve_triangular(self.L[e], rhs, lower=True, check_finite=False))
        for e in reversed(range(len(y))):
            if e + 1 < len(y):
                y[e][-n:] -= self.E[e] @ y[e + 1]
            y[e] = solve_triangular(
                self.L[e], y[e], lower=True, trans="T", check_finite=False
            )
        return np.concatenate(y)


class BlockLU:
    """LU factorization of a A + b M + sum c_i K_i for complex a, b, c_i.

    ``extra`` lists (c_i, K_i), K_i a ``KroneckerSum`` local in the u cells like A
    and M (an absorber, for instance). The matrix is block tridiagonal in the u cells.

    The blocks are those of ``ShiftedCholesky``. The matrix is complex symmetric
    but not Hermitian, so the diagonal blocks use pivoted LU. Only the interface
    node of block e-1 couples to block e, through C (n rows), and the Schur
    complement is S_e = D_e - C^T (S_(e-1)^-1)[last, last] C. With
    X_e = S_e^-1[:, last] stored, a solve costs one LU solve per block.

    With ``single=True`` the factorization is computed in double precision and
    stored in single: half the memory, and a solve accurate to about 1e-7, enough
    for a preconditioner inside ``fgmres``.
    """

    def __init__(self, problem, a=1.0, b=0.0, extra=(), single=False):
        terms = [(problem.A, a), (problem.M, b)] + [(K, c) for c, K in extra]
        self._factor(problem.line_u, terms, single)

    @classmethod
    def of_terms(cls, line_u, terms, single=False):
        """The factorization of sum_i c_i K_i, terms = [(K_i, c_i), ...]."""
        out = cls.__new__(cls)
        out._factor(line_u, terms, single)
        return out

    def _factor(self, line, terms, single=False):
        from scipy.linalg import lu_factor, lu_solve

        self._lu_solve = lu_solve
        self.dtype = dtype = np.complex64 if single else np.complex128
        self.n = n = terms[0][0].block_shape[1]
        self.blocks = [
            nodes[nodes < line.size]
            for nodes in (line.dofs(e)[(e > 0) :] for e in range(line.n_cells))
        ]
        self.blocks = [nodes for nodes in self.blocks if nodes.size]
        self.lu, self.C, self.X = [], [], []
        X = None  # the last X_e in double precision, for the next Schur complement
        for e, nodes in enumerate(self.blocks):
            m = nodes.size * n
            D = np.zeros((m, m), complex, order="F")
            for K, c in terms:
                K.add_dense_block(D, nodes, nodes, c)
            if e:
                interface = self.blocks[e - 1][-1:]
                C = np.zeros((n, m), complex, order="F")
                for K, c in terms:
                    K.add_dense_block(C, interface, nodes, c)
                D -= C.T @ (X[-n:] @ C)
                self.C.append(C.astype(dtype))
            lu = lu_factor(D, overwrite_a=True, check_finite=False)
            last = np.zeros((m, n), complex)
            last[-n:] = np.eye(n)
            X = lu_solve(lu, last, check_finite=False)
            self.X.append(X.astype(dtype, copy=False))
            self.lu.append((lu[0].astype(dtype, copy=False), lu[1]))

    @property
    def memory(self):
        """Bytes held by the dense factors."""
        return sum(a.nbytes for pair in self.lu for a in pair) + \
            sum(a.nbytes for a in self.C + self.X)

    def solve(self, rhs):
        """x with (a A + b M) x = rhs; rhs may have several columns."""
        n = self.n
        rhs = np.asarray(rhs)
        shape = rhs.shape
        rhs = rhs.reshape(rhs.shape[0], -1)
        w = []
        for e, nodes in enumerate(self.blocks):
            z = rhs[nodes[0] * n : (nodes[-1] + 1) * n].astype(self.dtype)
            if e:
                z -= self.C[e - 1].T @ w[-1][-n:]
            w.append(self._lu_solve(self.lu[e], z, check_finite=False))
        x = [None] * len(w)
        for e in reversed(range(len(w))):
            x[e] = w[e] if e + 1 == len(w) else w[e] - self.X[e] @ (self.C[e] @ x[e + 1])
        return np.concatenate(x).reshape(shape)


def vw_patches(problem, cells=2, overlap=1):
    """Overlapping patches of the (v, w) functions, as [(core, extended), ...].

    The cells of the v line are grouped by ``cells``; a patch is a pair of groups
    (a, b), a <= b, and holds the symmetrized functions (i, j) of every channel with
    i in group a and j in group b or the reverse. Nodes on the boundary between two
    groups belong to the core of the lower one. The extended patch adds ``overlap``
    nodes on each side of each group. The cores partition the (v, w) functions.
    """
    line = problem.line_v
    n = line.size
    groups = []
    for g in range(0, line.n_cells, cells):
        last = min(g + cells, line.n_cells) - 1
        lo, hi = line.dofs(g)[0], line.dofs(last)[-1]
        core = np.zeros(n, bool)
        core[lo : hi if last < line.n_cells - 1 else n] = True
        ext = np.zeros(n, bool)
        ext[max(lo - overlap, 0) : min(hi + 1 + overlap, n)] = True
        groups.append((core, ext))
    pairs = []
    for S, off in zip(problem.symmetrizers, problem.channel_offsets):
        # Column (i, j), i <= j, of exchange_basis; triplet-like signs drop i = j.
        diagonal = S.shape[1] == n * (n + 1) // 2
        pairs.append((np.triu_indices(n, k=0 if diagonal else 1), off))
    out = []
    for a in range(len(groups)):
        for b in range(a, len(groups)):
            idx = []
            for which in (0, 1):
                A, B = groups[a][which], groups[b][which]
                idx.append(np.concatenate([
                    off + np.flatnonzero((A[i] & B[j]) | (B[i] & A[j]))
                    for (i, j), off in pairs]))
            out.append(tuple(idx))
    return out


class AdditiveSchwarz:
    """Restricted additive Schwarz in (v, w) for a A + b M + sum c_i K_i.

    The (v, w) functions are split into the overlapping patches of ``vw_patches``.
    On each patch the matrix keeps its Kronecker form, sum_t U_t x X_t[patch, patch],
    and is factored exactly along u by ``BlockLU``. The preconditioner solves on every
    patch and keeps each solution on the core of its patch only.

    No coarse space is needed for the time step: the inverse of M + i (dt/2) H
    decays over a length of order sqrt(dt), shorter than a patch. The dense blocks
    hold (p_u + 1) m rows, m the number of functions of a patch, so the memory per
    unknown is proportional to (p_u + 1) m: linear in the number of unknowns.
    ``single=True`` stores them in single precision (``BlockLU``); the outer
    iteration must then be ``fgmres``.
    """

    def __init__(self, problem, a=1.0, b=0.0, extra=(), cells=2, overlap=1, single=False):
        terms = [(problem.A, a), (problem.M, b)] + [(K, c) for c, K in extra]
        self._build(problem, terms, cells, overlap, single)

    @classmethod
    def of_terms(cls, problem, terms, cells=2, overlap=1, single=False):
        """The preconditioner of sum_i c_i K_i, terms = [(K_i, c_i), ...]."""
        out = cls.__new__(cls)
        out._build(problem, terms, cells, overlap, single)
        return out

    def _build(self, problem, terms, cells, overlap, single):
        self.shape = problem.A.block_shape
        self.parts = []
        for core, ext in sorted(vw_patches(problem, cells, overlap), key=lambda p: -p[1].size):
            local = [(K.restrict(ext), c) for K, c in terms]
            self.parts.append((ext, np.isin(ext, core),
                               BlockLU.of_terms(problem.line_u, local, single)))

    @property
    def memory(self):
        """Bytes held by the dense factors."""
        return sum(F.memory for *_, F in self.parts)

    def jobs(self, R, out):
        """One job per patch, largest first: solve with R, write the core into out.

        R and out have the shape (n_u, n_vw, columns); the cores are disjoint, so the
        jobs may run in any order and at the same time.
        """
        nu = self.shape[0]

        def job(ext, keep, F):
            y = F.solve(R[:, ext].reshape(nu * ext.size, -1)).reshape(nu, ext.size, -1)
            out[:, ext[keep]] = y[:, keep]

        return [partial(job, *part) for part in self.parts]

    def solve(self, rhs):
        """The preconditioned residual; rhs may have several columns."""
        rhs = np.asarray(rhs)
        shape = rhs.shape
        nu, n = self.shape
        R = rhs.reshape(nu, n, -1)
        out = np.zeros(R.shape, complex)
        for job in self.jobs(R, out):
            job()
        return out.reshape(shape)


def fgmres(matvec, precondition, b, x0=None, tol=1e-12, restart=100, maxiter=50):
    """Flexible GMRES, preconditioned from the right [saad1993]: x with S x = b.

    Keeps z_k = P^-1 v_k and builds x from them, so x is accurate to ``tol`` even if
    the preconditioner is inexact or changes (single precision, for instance); plain
    right-preconditioned GMRES would end with one more application of P^-1 and keep
    its rounding error. Every restart recomputes the true residual, and the iteration
    stops when |b - S x| <= tol |b|. Returns (x, Arnoldi steps); raises if it fails.
    """
    b = np.asarray(b, complex)
    nb = np.linalg.norm(b)
    x = np.zeros_like(b) if x0 is None else np.array(x0, complex)
    steps = 0
    for _ in range(maxiter):
        r = b - matvec(x)
        beta = np.linalg.norm(r)
        if beta <= tol * nb:
            return x, steps
        V = np.empty((restart + 1, b.size), complex)
        Z = np.empty((restart, b.size), complex)
        H = np.zeros((restart + 1, restart), complex)
        g = np.zeros(restart + 1, complex)
        g[0] = beta
        V[0] = r / beta
        for k in range(restart):
            Z[k] = precondition(V[k])
            w = matvec(Z[k])
            for _ in range(2):  # classical Gram-Schmidt, repeated once for stability
                h = V[: k + 1].conj() @ w
                w -= h @ V[: k + 1]
                H[: k + 1, k] += h
            H[k + 1, k] = np.linalg.norm(w)
            steps += 1
            y = np.linalg.lstsq(H[: k + 2, : k + 1], g[: k + 2], rcond=None)[0]
            residual = np.linalg.norm(H[: k + 2, : k + 1] @ y - g[: k + 2])
            if residual <= 0.5 * tol * nb or H[k + 1, k] <= 1e-14 * beta:
                break
            V[k + 1] = w / H[k + 1, k]
        x = x + y @ Z[: k + 1]
    r = b - matvec(x)
    if np.linalg.norm(r) <= tol * nb:
        return x, steps
    raise RuntimeError(f"fgmres: relative residual {np.linalg.norm(r) / nb:.1e} "
                       f"after {steps} steps")


@dataclass(frozen=True)
class Patches:
    """The patch preconditioner for all J of a ``LaserProblem``, as given to ``CrankNicolson``.

    With ``workers`` <= 1 it is ``AdditiveSchwarz`` per J in this process. With more,
    the patches of all J are spread over that many worker processes (``PatchWorkers``):
    each factors and keeps its own patches, so no factor is copied, and each has its
    own BLAS, held to one thread.
    """

    cells: int = 2
    overlap: int = 1
    single: bool = False
    workers: int = 1

    def build(self, blocks, terms):
        """terms[J] = [(K, c), ...]: the step matrix of block J is sum c K."""
        if self.workers > 1:
            return PatchWorkers(blocks, terms, self.cells, self.overlap, self.single, self.workers)
        return _PerJ(blocks, [AdditiveSchwarz.of_terms(p, t, self.cells, self.overlap, self.single)
                              for p, t in zip(blocks, terms)])


class _PerJ:
    """One factor per J, applied in turn."""

    def __init__(self, blocks, factors):
        self.factors = factors
        self.offsets = np.cumsum([0] + [p.size for p in blocks])

    @property
    def memory(self):
        return sum(F.memory for F in self.factors)

    def solve(self, r):
        out = np.empty(r.shape, complex)
        for J, F in enumerate(self.factors):
            lo, hi = self.offsets[J], self.offsets[J + 1]
            out[lo:hi] = F.solve(r[lo:hi])
        return out

    def close(self):
        pass


def _patch_worker(conn, line_u, single, names, size):
    """Factor the patches sent once, then solve them on every request."""
    import traceback
    from multiprocessing import resource_tracker
    from multiprocessing.shared_memory import SharedMemory

    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    register = resource_tracker.register  # the parent owns the memory (track=False, 3.13)
    resource_tracker.register = lambda *args, **kwargs: None
    try:
        shms = [SharedMemory(name=n) for n in names]
    finally:
        resource_tracker.register = register
    x_in, x_out = (np.ndarray(size, complex, buffer=shm.buf) for shm in shms)
    parts, products = [], []

    def rows(terms, c):
        return sum(U @ (X @ c.T).T for U, X in terms)
    try:
        while True:
            msg = conn.recv()
            if msg[0] == "factor":
                for off, nu, nvw, ext, keep, local in msg[1]:
                    parts.append((off, nu, nvw, ext, keep, BlockLU.of_terms(line_u, local, single)))
                conn.send(("ok", sum(part[-1].memory for part in parts)))
            elif msg[0] == "solve":
                for off, nu, nvw, ext, keep, F in parts:
                    R = x_in[off : off + nu * nvw].reshape(nu, nvw)
                    y = F.solve(R[:, ext].reshape(-1)).reshape(nu, ext.size)
                    x_out[off : off + nu * nvw].reshape(nu, nvw)[:, ext[keep]] = y[:, keep]
                conn.send(("ok", None))
            elif msg[0] == "products":
                products.extend(msg[1])
                conn.send(("ok", None))
            elif msg[0] == "apply":
                _, p_coef, m_coef, name, d_coef = msg
                for off, nu, nvw, lo, hi, P, M, couplings in products:
                    c = x_in[off : off + nu * nvw].reshape(nu, nvw)
                    y = np.zeros((nu, hi - lo), complex)
                    if p_coef:
                        y += p_coef * rows(P, c)
                    if m_coef:
                        y += m_coef * rows(M, c)
                    if d_coef and couplings[name]:
                        y += d_coef * sum(rows(D, x_in[o : o + nu * n].reshape(nu, n))
                                          for o, n, D in couplings[name])
                    x_out[off : off + nu * nvw].reshape(nu, nvw)[:, lo:hi] = y
                conn.send(("ok", None))
            else:
                break
    except Exception:
        conn.send(("error", traceback.format_exc()))
    finally:
        del x_in, x_out
        for shm in shms:
            shm.close()


class PatchWorkers:
    """Restricted additive Schwarz for all J, the patches spread over worker processes.

    The patches of every J are assigned to ``workers`` processes, largest first to the
    least loaded (by (p_u + 1) m^2, the size of their factors). A solve writes the
    residual into shared memory, lets every worker solve its patches and write their
    cores, and reads the result: the cores partition the unknowns, so the workers
    never write to the same place. Call ``close`` (or let the object be collected)
    to stop the workers.
    """

    def __init__(self, blocks, terms, cells=2, overlap=1, single=False, workers=2):
        import multiprocessing as mp
        import weakref
        from multiprocessing.shared_memory import SharedMemory

        offsets = np.cumsum([0] + [p.size for p in blocks])
        self.size = size = int(offsets[-1])
        self._shm = [SharedMemory(create=True, size=max(16 * size, 16)) for _ in range(2)]
        self.x_in, self.x_out = (np.ndarray(size, complex, buffer=s.buf) for s in self._shm)
        tasks = []
        for J, (p, t) in enumerate(zip(blocks, terms)):
            nu, nvw = p.A.block_shape
            for core, ext in vw_patches(p, cells, overlap):
                tasks.append((nu * ext.size**2, J, nu, nvw, core, ext))
        tasks.sort(key=lambda task: -task[0])
        load, share = np.zeros(workers), [[] for _ in range(workers)]
        for cost, J, nu, nvw, core, ext in tasks:
            w = int(np.argmin(load))
            load[w] += cost
            local = [(K.restrict(ext), c) for K, c in terms[J]]
            share[w].append((int(offsets[J]), nu, nvw, ext, np.isin(ext, core), local))
        ctx = mp.get_context("spawn")
        self._conns, self._procs = [], []
        line_u = blocks[0].line_u
        names = [s.name for s in self._shm]
        for w in range(workers):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_patch_worker, args=(child, line_u, single, names, size),
                               daemon=True)
            proc.start()
            child.close()
            self._conns.append(parent)
            self._procs.append(proc)
        for conn, part in zip(self._conns, share):
            conn.send(("factor", part))
        self.memory = sum(self._receive(conn) for conn in self._conns)
        self.patches = len(tasks)
        self.workers = workers
        self._finalizer = weakref.finalize(self, PatchWorkers._stop, self._conns, self._procs,
                                           self._shm)

    @staticmethod
    def _receive(conn):
        status, value = conn.recv()
        if status != "ok":
            raise RuntimeError(f"patch worker failed:\n{value}")
        return value

    def solve(self, r):
        return self._request(r, ("solve",))

    def load_products(self, tasks):
        """Products row by row: tasks [(cost, task)], spread like the patches.

        A task (offset, n_u, n_vw, lo, hi, P, M, couplings) holds the (v, w) rows
        lo:hi of its J block of P and M, and couplings {name: [(offset, n_vw, D rows)]}
        from J - 1 and J + 1. The rows of the tasks partition the unknowns.
        """
        load, share = np.zeros(self.workers), [[] for _ in range(self.workers)]
        for cost, task in sorted(tasks, key=lambda t: -t[0]):
            w = int(np.argmin(load))
            load[w] += cost
            share[w].append(task)
        for conn, part in zip(self._conns, share):
            conn.send(("products", part))
        for conn in self._conns:
            self._receive(conn)

    def apply(self, x, p=0.0, m=0.0, name=None, d=0.0):
        """p P x + m M x + d D_name x (see ``load_products``)."""
        return self._request(x, ("apply", p, m, name, d))

    def _request(self, x, msg):
        self.x_in[:] = x
        for conn in self._conns:
            conn.send(msg)
        for conn in self._conns:
            self._receive(conn)
        return self.x_out.copy()

    @staticmethod
    def _stop(conns, procs, shms):
        for conn in conns:
            try:
                conn.send(("stop",))
            except (BrokenPipeError, OSError):
                pass
        for proc in procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
        for shm in shms:
            shm.close()
            shm.unlink()

    def close(self):
        del self.x_in, self.x_out
        self._finalizer()


@dataclass(frozen=True)
class Solution:
    """Eigenpairs; ``vectors[:, i]`` is normalized as c^T M c = 1."""

    problem: Problem
    energies: np.ndarray
    vectors: np.ndarray
    residuals: np.ndarray

    def state(self, i=0):
        from .state import State

        return State(self.problem, self.vectors[:, i], self.energies[i])


def solve(problem, k=1, shift=None, tol=0.0):
    """Lowest ``k`` eigenpairs of A c = E M c.

    ``shift`` must lie below the lowest eigenvalue of the symmetry sector and is
    best placed close to it. By default it is taken from ``problem.default_shift``,
    for helium -2.95 hartree in the singlet S sector, just below -2.90372.
    """
    if shift is None:
        shift = problem.default_shift
    factor = ShiftedCholesky(problem, shift)
    n = problem.size
    op = lambda f: LinearOperator((n, n), matvec=f, dtype=float)  # noqa: E731
    start = np.random.default_rng(0).standard_normal(n)
    _, vectors = eigsh(
        op(lambda x: problem.A @ x),
        k=k,
        M=op(lambda x: problem.M @ x),
        sigma=shift,
        OPinv=op(factor.solve),
        v0=factor.solve(problem.M @ start),
        tol=tol,
    )
    energies, residuals = np.empty(k), np.empty(k)
    for i in range(k):
        c = factor.solve(problem.M @ vectors[:, i])  # one inverse-iteration step
        c /= np.sqrt(c @ (problem.M @ c))
        Ac, Mc = problem.A @ c, problem.M @ c
        energies[i] = c @ Ac
        # Norm of the residual dual to the energy norm of A - shift M.
        r = Ac - energies[i] * Mc
        residuals[i] = np.sqrt(abs(r @ factor.solve(r)))
        vectors[:, i] = c
    order = np.argsort(energies)
    return Solution(problem, energies[order], vectors[:, order], residuals[order])
