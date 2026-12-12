"""One-dimensional ingredients: Radau/Lobatto rules, meshes and matrices.

Carried over unchanged from the H2+ package ``hylleraas_sem`` of the companion book.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import roots_jacobi


def radau_right(n):
    """n-point Gauss-Legendre-Radau rule on [-1, 1] including +1.

    Exact through degree 2n-2. The interior nodes are zeros of the Jacobi
    polynomial P_{n-1}^{(1,0)}, i.e. the roots of P_n - P_{n-1} other than +1.
    """
    if n < 2:
        raise ValueError("the Radau rule is used here with n >= 2")
    x, w = roots_jacobi(n - 1, 1, 0)
    return np.append(x, 1.0), np.append(w / (1 - x), 2 / n**2)


def lobatto(n):
    """n-point Gauss-Legendre-Lobatto rule on [-1, 1], exact to degree 2n-3."""
    if n < 2:
        raise ValueError("the Lobatto rule needs n >= 2")
    end = 2 / (n * (n - 1))
    if n == 2:
        return np.array([-1.0, 1.0]), np.array([end, end])
    x, w = roots_jacobi(n - 2, 1, 1)
    return np.r_[-1.0, x, 1.0], np.r_[end, w / (1 - x**2), end]


def lagrange(nodes, x):
    """Lagrange basis on ``nodes`` at points ``x``: (values, derivatives).

    Both arrays have shape (len(x), len(nodes)).
    """
    nodes, x = np.asarray(nodes), np.atleast_1d(x)
    diff = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(diff, 1.0)
    bary = 1 / diff.prod(axis=1)

    dx = x[:, None] - nodes[None, :]
    hit = dx == 0
    ratio = bary / np.where(hit, 1.0, dx)
    values = ratio / ratio.sum(axis=1, keepdims=True)
    on_node = hit.any(axis=1)
    values[on_node] = hit[on_node]

    # Nodal differentiation matrix. Interpolating it is exact for polynomials.
    D = (bary[None, :] / bary[:, None]) / diff
    np.fill_diagonal(D, 0.0)
    np.fill_diagonal(D, -D.sum(axis=1))
    return values, values @ D


@dataclass(frozen=True)
class Line:
    """Partition of [0, cutoff] with one polynomial degree per cell.

    The first cell carries right Radau nodes (no node at zero), later cells
    carry Lobatto nodes. Neighbours share their interface node. The node at the
    cutoff is dropped, which imposes the outer Dirichlet condition.
    """

    edges: tuple
    degrees: tuple

    def __post_init__(self):
        edges = tuple(float(e) for e in self.edges)
        degrees = tuple(int(p) for p in self.degrees)
        if edges[0] != 0 or any(b <= a for a, b in zip(edges, edges[1:])):
            raise ValueError("edges must start at 0 and increase strictly")
        if len(degrees) != len(edges) - 1 or min(degrees) < 1:
            raise ValueError("need one degree >= 1 per cell")
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "degrees", degrees)

    @property
    def cutoff(self):
        return self.edges[-1]

    @property
    def n_cells(self):
        return len(self.degrees)

    @property
    def size(self):
        """Number of retained nodes."""
        return sum(self.degrees)

    def dofs(self, cell):
        """Global node numbers of a cell; ``size`` marks the dropped node."""
        first = sum(self.degrees[:cell])
        return np.arange(first, first + self.degrees[cell] + 1)

    def reference_nodes(self, cell):
        rule = radau_right if cell == 0 else lobatto
        return rule(self.degrees[cell] + 1)[0]

    def to_physical(self, cell, xi):
        a, b = self.edges[cell : cell + 2]
        return a + (b - a) * (np.asarray(xi) + 1) / 2

    def nodes(self):
        x = np.empty(self.size + 1)
        for c in range(self.n_cells):
            x[self.dofs(c)] = self.to_physical(c, self.reference_nodes(c))
        return x[:-1]

    def nodal_weights(self):
        """Quadrature weights at the interpolation nodes, summed at interfaces.

        The p+1 points are exact to degree 2p (Radau) or 2p-1 (Lobatto) in a cell.
        """
        w = np.zeros(self.size + 1)
        for c, p in enumerate(self.degrees):
            rule = radau_right if c == 0 else lobatto
            w[self.dofs(c)] += rule(p + 1)[1] * (self.edges[c + 1] - self.edges[c]) / 2
        return w[:-1]

    def moments(self, kmax=2, extra=0, weight=None):
        """T[k, a, b]_ij = int x^k g(x) (d^a phi_i) (d^b phi_j) dx, a, b in {0, 1}.

        The point counts p+2 (Radau) and p+3 (Lobatto) of eq-sem-quadrature-order
        are exact for k <= 2 and g = 1. ``extra`` adds points, as an assembly check,
        or to integrate a weight g that is a polynomial on every cell.
        """
        n = self.size + 1
        T = np.zeros((kmax + 1, 2, 2, n, n))
        for c, p in enumerate(self.degrees):
            xi, w = radau_right(p + 2 + extra) if c == 0 else lobatto(p + 3 + extra)
            half = (self.edges[c + 1] - self.edges[c]) / 2
            x = self.to_physical(c, xi)
            val, der = lagrange(self.reference_nodes(c), xi)
            basis = (val, der / half)
            idx = np.ix_(self.dofs(c), self.dofs(c))
            for k in range(kmax + 1):
                wk = (w * half * x**k * (1 if weight is None else weight(x)))[:, None]
                for a in range(2):
                    for b in range(2):
                        T[k, a, b][idx] += basis[a].T @ (wk * basis[b])
        return T[..., :-1, :-1]

    def evaluate(self, x):
        """Basis values and derivatives at x >= 0, zero beyond the cutoff."""
        x = np.atleast_1d(np.asarray(x, float))
        if x.min(initial=0.0) < -1e-12:
            raise ValueError("perimetric coordinates are nonnegative")
        val = np.zeros((x.size, self.size + 1))
        der = np.zeros_like(val)
        cell = np.searchsorted(self.edges, x, side="right") - 1
        cell = np.where(x == self.cutoff, self.n_cells - 1, np.maximum(cell, 0))
        for c in range(self.n_cells):
            at = np.flatnonzero(cell == c)
            if at.size:
                a, b = self.edges[c : c + 2]
                v, d = lagrange(self.reference_nodes(c), 2 * (x[at] - a) / (b - a) - 1)
                idx = np.ix_(at, self.dofs(c))
                val[idx], der[idx] = v, d * 2 / (b - a)
        return val[:, :-1], der[:, :-1]


def graded_line(cutoff, p, cells, h=None, sigma=0.15, levels=1, p_min=None):
    """Geometric mesh 0, h sigma^(L-1), ..., h followed by uniform cells.

    ``cells`` uniform cells cover [h, cutoff]; with ``h=None`` the near-zero
    cell has the same length as those. The degree is ``p`` except that, if
    ``p_min`` is given, it grows by one per cell from ``p_min`` up to ``p``.
    """
    if h is None:
        h = cutoff / (cells + 1)
    if not (0 < sigma < 1 and 0 < h < cutoff and levels >= 1 and cells >= 1):
        raise ValueError("need 0 < sigma < 1, 0 < h < cutoff, levels, cells >= 1")
    inner = h * sigma ** np.arange(levels - 1, -1, -1.0)
    edges = np.r_[0.0, inner, np.linspace(h, cutoff, cells + 1)[1:]]
    n = len(edges) - 1
    start = p if p_min is None else p_min
    return Line(tuple(edges), tuple(min(p, start + i) for i in range(n)))
