"""Shift-invert Lanczos with a block Cholesky factorization along u.

Carried over from the H2+ package ``hylleraas_sem``; only the default shift differs.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgError, cholesky, solve_triangular
from scipy.sparse.linalg import LinearOperator, eigsh

from .operators import Problem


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
    """

    def __init__(self, problem, a=1.0, b=0.0, extra=()):
        from scipy.linalg import lu_factor, lu_solve

        self._lu_solve = lu_solve
        terms = [(problem.A, a), (problem.M, b)] + [(K, c) for c, K in extra]
        A = problem.A
        self.n = n = A.block_shape[1]
        line = problem.line_u
        self.blocks = [
            nodes[nodes < line.size]
            for nodes in (line.dofs(e)[(e > 0) :] for e in range(line.n_cells))
        ]
        self.blocks = [nodes for nodes in self.blocks if nodes.size]
        self.lu, self.C, self.X = [], [], []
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
                D -= C.T @ (self.X[-1][-n:] @ C)
                self.C.append(C)
            lu = lu_factor(D, overwrite_a=True, check_finite=False)
            last = np.zeros((m, n), complex)
            last[-n:] = np.eye(n)
            self.X.append(lu_solve(lu, last, check_finite=False))
            self.lu.append(lu)

    def solve(self, rhs):
        """x with (a A + b M) x = rhs; rhs may have several columns."""
        n = self.n
        rhs = np.asarray(rhs)
        shape = rhs.shape
        rhs = rhs.reshape(rhs.shape[0], -1)
        w = []
        for e, nodes in enumerate(self.blocks):
            z = rhs[nodes[0] * n : (nodes[-1] + 1) * n].astype(complex)
            if e:
                z -= self.C[e - 1].T @ w[-1][-n:]
            w.append(self._lu_solve(self.lu[e], z, check_finite=False))
        x = [None] * len(w)
        for e in reversed(range(len(w))):
            x[e] = w[e] if e + 1 == len(w) else w[e] - self.X[e] @ (self.C[e] @ x[e + 1])
        return np.concatenate(x).reshape(shape)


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
