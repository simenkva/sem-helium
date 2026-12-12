"""Weak form for two electrons and a nucleus, as a sum of Kronecker products.

Perimetric coordinates (chapter ``perimetric.qmd``)

    u = (r1 + r2 - r12) / 2,   v = (r12 + r2 - r1) / 2,   w = (r12 + r1 - r2) / 2,
    r12 = v + w,   r1 = u + w,   r2 = u + v.

Electron exchange swaps v and w. The two electron-nucleus coalescences r1 = 0 and
r2 = 0 are the v and w axes, the electron-electron coalescence r12 = 0 is the u
axis, and the triple coalescence is the origin.

The kinetic energy is written in Jacobi vectors, R = x1 - x2 between the electrons
and r from their midpoint to the nucleus, with inverse reduced masses

    1/mu_R = 2/m,   1/mu_r = 1/(2m) + 1/M,

so that M = inf (clamped nucleus) is an ordinary special case. Every coefficient of
the weak form (@eq-weak-form) is a polynomial of degree at most two in each of u, v,
w, and on a tensor mesh each monomial contributes (1D matrix in u) x (1D matrix in
v) x (1D matrix in w).

For J > 0 and natural parity (-1)^J the component M = J is expanded in solid
harmonics (@eq-natural-parity),

    Psi = sum_l R_+^(J-l) r_+^l F_l(u, v, w),   y_+ = y_x + i y_y,   l = 0..J.

The orientation averages of products of these harmonics are polynomials in the
squared distances, so the weak form stays polynomial, of degree 2J + 2 in each
variable. Polynomials in (u, v, w) are coefficient arrays c[k, l, m].

The assembly and the harmonic algebra follow the H2+ package ``hylleraas_sem``;
here the charges and the masses are those of a helium-like system.
"""

from dataclasses import dataclass, field
from functools import cached_property
from math import comb, factorial, inf

import numpy as np
import scipy.sparse as sp
from scipy.signal import convolve

from .lines import Line

# Rows: r12, r1, r2 in terms of (u, v, w).
DISTANCES = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
# dq/dd, the inverse of the matrix above.
B = 0.5 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])

ALPHA_MASS_KY2001 = 7294.299508  # m_alpha/m_e used by Korobov and Yelkhovsky (2001)
ALPHA_MASS_CODATA2018 = 7294.29954142
PROTON_MASS = 1836.15267343


@dataclass(frozen=True)
class System:
    """Nuclear charge Z, nuclear mass M and electron mass m (atomic units).

    M = inf is the clamped-nucleus (infinite nuclear mass) problem. The two
    identical particles need not be electrons: Ps- is System(Z=1, M=1).
    """

    Z: float = 2.0
    M: float = inf
    m: float = 1.0
    name: str = field(default="", compare=False)

    @property
    def inv_mu_R(self):
        """Inverse reduced mass of the electron pair, 2/m."""
        return 2.0 / self.m

    @property
    def inv_mu_r(self):
        """Inverse reduced mass of the nucleus against the pair, 1/(2m) + 1/M."""
        return 0.5 / self.m + 1.0 / self.M

    @property
    def mu_eN(self):
        """Reduced mass of one electron and the nucleus (the e-N cusp mass)."""
        return self.m if self.M == inf else self.m * self.M / (self.m + self.M)

    @property
    def mu_ee(self):
        return self.m / 2

    @property
    def threshold(self):
        """Lowest single-ionization threshold, -Z^2 mu_eN / 2."""
        return -0.5 * self.Z**2 * self.mu_eN


HELIUM = System(2.0, inf, name="He (M = inf)")
HELIUM4 = System(2.0, ALPHA_MASS_KY2001, name="4He")
HYDRIDE = System(1.0, inf, name="H- (M = inf)")
LITHIUM_ION = System(3.0, inf, name="Li+ (M = inf)")
POSITRONIUM_ION = System(1.0, 1.0, name="Ps-")


def _mul(*factors):
    out = factors[0]
    for f in factors[1:]:
        out = convolve(out, f, method="direct")
    return out


def distance_polynomials():
    """r12, r1, r2 as linear polynomials in (u, v, w)."""
    polys = []
    for row in DISTANCES:
        c = np.zeros((2, 2, 2))
        c[1, 0, 0], c[0, 1, 0], c[0, 0, 1] = row
        polys.append(c)
    return polys


def _truncate(c):
    """Cubic powers cancel identically (in exact dyadic arithmetic)."""
    assert not (c[3:].any() or c[:, 3:].any() or c[:, :, 3:].any())
    return c[:3, :3, :3]


def weight_and_potential(Z):
    """W = r12 r1 r2 and P = W V with V = 1/r12 - Z/r1 - Z/r2."""
    r12, r1, r2 = distance_polynomials()
    W = _mul(r12, r1, r2)
    P = _mul(r1, r2) - Z * (_mul(r12, r2) + _mul(r12, r1))
    return _truncate(W), _truncate(P)


def weighted_metric(system):
    """C_q = B C_d B^T, shape (3, 3) + polynomial coefficients (@eq-metric)."""
    r12, r1, r2 = distance_polynomials()
    W, aa, bb, cc = _mul(r12, r1, r2), _mul(r12, r12), _mul(r1, r1), _mul(r2, r2)
    # Products of the law of cosines with the third distance.
    a1 = _mul(r2, aa + bb - cc)
    a2 = _mul(r1, aa + cc - bb)
    b12 = _mul(r12, bb + cc - aa)
    zero = np.zeros_like(W)
    # W * (grad d_i . grad d_j) for the pair vector R and for r, split by inverse
    # mass so that the cancellation of cubic powers is exact.
    pair = np.array(
        [[W, a1 / 4, a2 / 4], [a1 / 4, W / 4, -b12 / 8], [a2 / 4, -b12 / 8, W / 4]]
    )
    third = np.array([[zero, zero, zero], [zero, W, b12 / 2], [zero, b12 / 2, W]])
    out = np.zeros((3, 3, 3, 3, 3))
    for C_d, inv_mu in ((pair, system.inv_mu_R), (third, system.inv_mu_r)):
        if inv_mu == 0:
            continue
        C_q = np.einsum("ia,abklm,jb->ijklm", B, C_d, B)
        for i in range(3):
            for j in range(3):
                out[i, j] += _truncate(C_q[i, j]) * inv_mu
    return out


def _add(*polys):
    """Sum of polynomials with coefficient arrays of different shapes."""
    shape = np.max([p.shape for p in polys], axis=0)
    out = np.zeros(shape)
    for p in polys:
        out[tuple(slice(n) for n in p.shape)] += p
    return out


def trim(poly):
    """Drop trailing zero coefficients along each axis."""
    used = np.argwhere(poly)
    top = used.max(axis=0) + 1 if used.size else (1, 1, 1)
    return poly[tuple(slice(n) for n in top)]


def scalar_products():
    """R.R, R.r and r.r as polynomials, R = x1 - x2, r = X_N - (x1 + x2)/2."""
    r12, r1, r2 = distance_polynomials()
    RR, pp, mm = _mul(r12, r12), _mul(r1, r1), _mul(r2, r2)
    return RR, (mm - pp) / 2, (pp + mm) / 2 - RR / 4


def harmonic_overlaps(J):
    """Polynomials A[a][b] = <conj(Phi_a) Phi_b> / c_J, Phi_l = R_+^(J-l) r_+^l.

    The brackets average over orientations and c_J is the average of
    sin(theta)^(2J). For p = x0 R + x1 r and q = y0 R + y1 r, the addition
    theorem gives <(p_-)^J (q_+)^J> = c_J (|p||q|)^J P_J(cos(p, q)). Expanding
    both sides in x and y yields the individual averages.
    """
    RR, Rr, rr = scalar_products()
    # Polynomials in (x1, y1) with x0 = y0 = 1: {(power of x1, of y1): poly}.
    p2 = {(0, 0): RR, (1, 0): 2 * Rr, (2, 0): rr}
    q2 = {(0, 0): RR, (0, 1): 2 * Rr, (0, 2): rr}
    pq = {(0, 0): RR, (1, 0): Rr, (0, 1): Rr, (1, 1): rr}

    def times(f, g):
        out = {}
        for (a, b), x in f.items():
            for (c, d), y in g.items():
                key, z = (a + c, b + d), _mul(x, y)
                out[key] = _add(out[key], z) if key in out else z
        return out

    A = [[np.zeros((1, 1, 1))] * (J + 1) for _ in range(J + 1)]
    for k in range(J // 2 + 1):
        legendre = (-1) ** k * comb(J, k) * comb(2 * J - 2 * k, J) / 2**J
        term = {(0, 0): np.full((1, 1, 1), legendre)}
        for factor in [pq] * (J - 2 * k) + [p2, q2] * k:
            term = times(term, factor)
        for (a, b), poly in term.items():
            A[a][b] = _add(A[a][b], poly / (comb(J, a) * comb(J, b)))
    return A


def harmonic_norm(J):
    """c_J, the orientation average of sin(theta)^(2J)."""
    return (2**J * factorial(J)) ** 2 / factorial(2 * J + 1)


def kinetic_forms(system, J):
    """Kinetic weak form as {(a, b): [(poly, test dir, trial dir), ...]}.

    a, b label the test and trial harmonics; directions are 0, 1, 2 for
    derivatives along u, v, w and None for no derivative.
    """
    A = harmonic_overlaps(J)
    C = weighted_metric(system)
    r12, r1, r2 = distance_polynomials()
    W = _mul(r12, r1, r2)
    W_over_d = (_mul(r1, r2), _mul(r12, r2), _mul(r12, r1))
    # d_c * grad_y d_c = g[c][0] R + g[c][1] r for y = R and y = r.
    gradients = (
        (system.inv_mu_R, ((1, 0), (0.25, -0.5), (0.25, 0.5))),
        (system.inv_mu_r, ((0, 0), (-0.5, 1), (0.5, 1))),
    )
    forms = {(a, b): [] for a in range(J + 1) for b in range(J + 1)}
    for (a, b), out in forms.items():
        for i in range(3):
            for j in range(3):
                out.append((_mul(C[i, j], A[a][b]) / 2, i, j))
    if J == 0:
        return forms

    lower = harmonic_overlaps(J - 1)
    ratio = 2 * harmonic_norm(J - 1) / harmonic_norm(J)  # |grad y_+|^2 = 2
    for (a, b), out in forms.items():
        for y, (inv_mu, g) in enumerate(gradients):
            # Phi_a = R_+^(J-a) r_+^a; differentiate with respect to y_+.
            power = (J - a, a)[y]
            if power == 0 or inv_mu == 0:
                continue
            other = (J - b, b)[y]
            if other:
                poly = _mul(W, lower[a - y][b - y])
                out.append((ratio * power * other * inv_mu / 2 * poly, None, None))
            for c in range(3):
                # Replace one factor y_- of conj(Phi_a) by (grad_y d_c)_-.
                terms = [coef * A[a - y + x][b] for x, coef in enumerate(g[c]) if coef]
                if not terms:
                    continue
                poly = power * inv_mu / 2 * _mul(W_over_d[c], _add(*terms))
                for j in range(3):
                    out.append((B[j, c] * poly, None, j))
                    forms[b, a].append((B[j, c] * poly, j, None))
    return forms


def _compact(X):
    """X in CSR form if at most a quarter of it is nonzero, else as a dense array."""
    if sp.issparse(X):
        X = X.tocsr()
        X.sum_duplicates()
        return X
    X = np.asarray(X)
    if X.ndim == 2 and np.count_nonzero(X) < 0.25 * X.size:
        return sp.csr_matrix(X)
    return X


def place(pieces, shape):
    """CSR matrix of shape ``shape`` from blocks [(row offset, column offset, B)], summed."""
    rows, cols, data = [], [], []
    for i0, j0, B in pieces:
        B = sp.coo_matrix(B)
        rows.append(B.row + i0)
        cols.append(B.col + j0)
        data.append(B.data)
    if not rows:
        return sp.csr_matrix(shape)
    return sp.coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                         shape=shape).tocsr()


class KroneckerSum:
    """sum_t U_t x X_t acting on arrays (n_u, n_vw).

    The u factors U_t are small and dense. The (v, w) factors X_t are kept in CSR
    form when mostly zero, which they are on every mesh beyond the smallest: basis
    functions of different elements do not overlap, and a few per cent or less of
    X_t is nonzero. Dense, they would hold n_vw^2 numbers per term and outgrow the
    factorizations themselves.
    """

    def __init__(self, terms):
        self.terms = [(U, _compact(X)) for U, X in terms]
        terms = self.terms
        self.block_shape = (terms[0][0].shape[0], terms[0][1].shape[0])
        self.shape = (
            terms[0][0].shape[0] * terms[0][1].shape[0],
            terms[0][0].shape[1] * terms[0][1].shape[1],
        )

    def __matmul__(self, c):
        c = np.asarray(c).reshape(self.terms[0][0].shape[1], self.terms[0][1].shape[1])
        return sum(U @ (X @ c.T).T for U, X in self.terms).ravel()

    @cached_property
    def _coo(self):
        return [X.tocoo() if sp.issparse(X) else None for _, X in self.terms]

    def add_dense_block(self, out, rows, cols, scale=1.0):
        """Add the block of u nodes (rows, cols) to the dense array ``out``."""
        n = self.block_shape[1]
        for (U, X), coo in zip(self.terms, self._coo):
            for i, r in enumerate(rows):
                for j, c in enumerate(cols):
                    if U[r, c] != 0:
                        block = out[i * n : (i + 1) * n, j * n : (j + 1) * n]
                        if coo is None:
                            block += (scale * U[r, c]) * X
                        else:  # canonical CSR: no repeated (row, col)
                            block[coo.row, coo.col] += (scale * U[r, c]) * coo.data

    def rows(self, lo, hi):
        """[(U_t, X_t[lo:hi])]: the terms for the (v, w) rows lo:hi of a product."""
        return [(U, X[lo:hi]) for U, X in self.terms]

    @staticmethod
    def combine(pairs):
        """sum_i c_i K_i for [(K_i, c_i)], with the terms of equal U_t merged."""
        groups = {}
        for K, c in pairs:
            for U, X in K.terms:
                key = (U.shape, np.ascontiguousarray(U).tobytes())
                if key in groups:
                    groups[key][1] = groups[key][1] + c * X
                else:
                    groups[key] = [U, c * X]
        return KroneckerSum([tuple(g) for g in groups.values()])

    def restrict(self, idx):
        """The same sum with every X_t restricted to the (v, w) functions idx."""
        return KroneckerSum([(U, X[idx][:, idx]) for U, X in self.terms])

    @property
    def T(self):
        """The transpose, sum_t U_t^T x X_t^T."""
        return KroneckerSum([(U.T, X.T) for U, X in self.terms])

    def toarray(self):
        return sum(np.kron(U, X.toarray() if sp.issparse(X) else X) for U, X in self.terms)


def exchange_basis(n, sign):
    """Orthonormal combinations of (v_i, w_j) with f(u,v,w) = sign f(u,w,v)."""
    i, j = np.triu_indices(n, k=0 if sign > 0 else 1)
    col = np.arange(i.size)
    amp = np.where(i == j, 0.5, np.sqrt(0.5))
    rows = np.r_[i * n + j, j * n + i]
    data = np.r_[amp, sign * amp]
    return sp.csr_matrix((data, (rows, np.r_[col, col])), shape=(n * n, i.size))


def assemble(forms, moments, test, trial):
    """Matrix of the forms {(a, b): [(poly, test dir, trial dir), ...]}.

    ``moments`` are the 1D integrals (Tu, Tv) of ``Line.moments``. ``test`` and
    ``trial`` are lists of exchange bases, one per harmonic channel. Terms with
    the same u factor are collected, so at most 4 (2J + 3) Kronecker products
    remain.
    """
    Tu, Tv = moments
    n = Tv.shape[-1]
    off_a = np.cumsum([0] + [S.shape[1] for S in test])
    off_b = np.cumsum([0] + [S.shape[1] for S in trial])
    pieces = {}
    for (a, b), terms in forms.items():
        collected = {}
        for poly, i, j in terms:
            poly = trim(poly)
            left = Tv[:, int(i == 1), int(j == 1)]
            right = Tv[:, int(i == 2), int(j == 2)]
            for k in np.flatnonzero(poly.any(axis=(1, 2))):
                nl, nm = poly.shape[1:]
                inner = np.tensordot(poly[k], right[:nm], axes=1)
                # sum_l left[l] x inner[l], stored with axes (i, i', j, j').
                X = left[:nl].reshape(nl, -1).T @ inner.reshape(nl, -1)
                key = (k, int(i == 0), int(j == 0))
                if key in collected:
                    collected[key] += X
                else:
                    collected[key] = X
        Sa, Sb = test[a], trial[b]
        for key, X in collected.items():
            X = X.reshape(n, n, n, n).transpose(0, 2, 1, 3).reshape(n * n, n * n)
            pieces.setdefault(key, []).append((off_a[a], off_b[b], Sa.T @ (Sb.T @ X.T).T))
    shape = (off_a[-1], off_b[-1])
    return KroneckerSum([(Tu[key], place(p, shape)) for key, p in pieces.items()])


@dataclass(frozen=True)
class Problem:
    """Discretized problem at fixed J, natural parity (-1)^J and exchange sign.

    ``exchange`` is the sign of the spatial wavefunction under exchange of the
    electrons: +1 for spin singlets, -1 for triplets. The same line serves v and
    w, which preserves the exchange symmetry of the mesh.

    ``nodal_mass`` integrates M, and only M, with the interpolation nodes as
    quadrature points. M is then diagonal in the nodes. Energies are no longer
    upper bounds.
    """

    line_u: Line
    line_v: Line
    system: System = HELIUM
    exchange: int = 1
    J: int = 0
    extra_quadrature: int = 0
    nodal_mass: bool = False

    def __post_init__(self):
        if self.J < 0:
            raise ValueError("J must be nonnegative")
        if self.exchange not in (1, -1):
            raise ValueError("exchange must be +1 (singlet) or -1 (triplet)")

    @property
    def size(self):
        return self.line_u.size * self.channel_offsets[-1]

    @property
    def default_shift(self):
        """-Z^2 m: a strict lower bound when the electron repulsion is dropped."""
        return -1.0001 * self.system.Z**2 * self.system.m

    @cached_property
    def symmetrizers(self):
        """One (v, w) basis per harmonic. R_+^(J-l) is odd under exchange if J-l is."""
        signs = [self.exchange * (-1) ** (self.J - l) for l in range(self.J + 1)]
        return [exchange_basis(self.line_v.size, s) for s in signs]

    @cached_property
    def channel_offsets(self):
        return np.cumsum([0] + [S.shape[1] for S in self.symmetrizers])

    @cached_property
    def overlaps(self):
        return harmonic_overlaps(self.J)

    def moments(self, kmax=None, extra=0):
        """1D integrals in u and v, exact for the polynomial degree of the forms."""
        kmax = 2 * self.J + 2 if kmax is None else kmax
        # Radau p+2+e points are exact to 2p+2+2e, Lobatto p+3+e to 2p+3+2e.
        extra = extra + (kmax + 1) // 2 - 1 + self.extra_quadrature
        return (
            self.line_u.moments(kmax=kmax, extra=extra),
            self.line_v.moments(kmax=kmax, extra=extra),
        )

    @cached_property
    def _moments(self):
        return self.moments()

    def _nodal_moments(self, line):
        x, w = line.nodes(), line.nodal_weights()
        T = np.zeros((2 * self.J + 3, 2, 2, line.size, line.size))
        for k in range(len(T)):
            np.fill_diagonal(T[k, 0, 0], w * x**k)
        return T

    def _assemble(self, forms, moments=None):
        moments = self._moments if moments is None else moments
        return assemble(forms, moments, self.symmetrizers, self.symmetrizers)

    def scalar_form(self, poly, moments=None):
        """Matrix of a function of the distances, given as poly = W * function."""
        n = range(self.J + 1)
        return self._assemble(
            {(a, b): [(_mul(poly, self.overlaps[a][b]), None, None)] for a in n for b in n},
            moments,
        )

    def expectation_form(self, poly):
        """``scalar_form`` with u and v moments exact for the degree of poly."""
        degree = max(poly.shape) - 1 + 2 * self.J
        return self.scalar_form(poly, self.moments(kmax=max(degree, 2)))

    @cached_property
    def M(self):
        nodal = None
        if self.nodal_mass:
            nodal = self._nodal_moments(self.line_u), self._nodal_moments(self.line_v)
        return self.scalar_form(weight_and_potential(self.system.Z)[0], nodal)

    @cached_property
    def V(self):
        return self.scalar_form(weight_and_potential(self.system.Z)[1])

    @cached_property
    def T(self):
        return self._assemble(kinetic_forms(self.system, self.J))

    @cached_property
    def A(self):
        # T and V share their u factors, so the sum needs no extra products.
        forms = kinetic_forms(self.system, self.J)
        P = weight_and_potential(self.system.Z)[1]
        for (a, b), terms in forms.items():
            terms.append((_mul(P, self.overlaps[a][b]), None, None))
        return self._assemble(forms)
