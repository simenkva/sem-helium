"""Shift-invert Lanczos with a block Cholesky factorization along u.

Carried over from the H2+ package ``hylleraas_sem``; only the default shift differs.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgError, cholesky, solve_triangular
from scipy.sparse.linalg import LinearOperator, eigsh

from .operators import KroneckerSum, Problem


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
        self.shape = problem.A.block_shape
        self.parts = []
        for core, ext in vw_patches(problem, cells, overlap):
            local = [(KroneckerSum([(U, X[np.ix_(ext, ext)]) for U, X in K.terms]), c)
                     for K, c in terms]
            keep = np.isin(ext, core)
            self.parts.append((ext, keep, BlockLU.of_terms(problem.line_u, local, single)))

    @property
    def memory(self):
        """Bytes held by the dense factors."""
        return sum(F.memory for *_, F in self.parts)

    def solve(self, rhs):
        """The preconditioned residual; rhs may have several columns."""
        rhs = np.asarray(rhs)
        shape = rhs.shape
        nu, n = self.shape
        R = rhs.reshape(nu, n, -1)
        out = np.zeros(R.shape, complex)
        for ext, keep, F in self.parts:
            y = F.solve(R[:, ext].reshape(nu * ext.size, -1)).reshape(nu, ext.size, -1)
            out[:, ext[keep]] = y[:, keep]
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
