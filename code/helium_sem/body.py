"""Body frame along R = x1 - x2: the weak form of @sec-rotations.

A state with angular momentum J is expanded in Wigner functions of the Euler
angles of the frame z' || R, y' || R x r (@eq-rot-expansion),

    Psi_JM = sum_K conj(D^J_MK(Omega)) Phi_K,    Phi_K = h^|K| chi_K(u, v, w),

with h = 2A/R the distance of the nucleus from the line through the electrons
(@eq-rot-height, @eq-rot-strip). Parity relates Phi_-K to Phi_K, so only K >= 0
(natural parity) or K >= 1 (unnatural parity) are unknowns. Exchange acts on each
chi_K separately as the mirror v <-> w (@tbl-rot-symmetry).

Every coefficient of the weak form is a polynomial in (u, v, w) divided by a power
of R = v + w. The u dependence is polynomial, so the Kronecker structure of
``operators.py`` is kept: the u factors are the exact 1D moments of ``Line``, and the
(v, w) factors are integrated in two dimensions. The only element pair that touches
R = 0 is the corner pair, where collapsed coordinates v = s, w = s t (and the
mirror image) make the integrand polynomial in s.

Terms of the weak form, per pair of signed components (K, K'), before the factor
1/2 of T and with the common measure W du dv dw (see the module docstring of
``operators.py`` for the S-state parts):

    mass             W h^2k chi chi'
    potential        W V h^2k chi chi'
    kinetic, S part  h^2k grad chi . C grad chi'            (C of @eq-metric)
    rotation         W h^2k (J(J+1) - k(k-1)) / (mu_R R^2) chi chi'
    Coriolis K'=K+-1 coef/(mu_R R^2) W h^(n-1) [(m+c) z chi chi' + (2A^2/R) chi D chi']

with k = |K|, m = |K'|, n = k + m, z = (r2^2 - r1^2)/(2R), D = d_r1/r1 - d_r2/r2,
coef = +lambda^+_JK, c = K+1 for K' = K+1 and coef = -lambda^-_JK, c = -(K-1)
for K' = K-1 (@eq-rot-body-kinetic).
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.polynomial.polynomial import polyval2d

from .lines import Line, lagrange
from .operators import (
    HELIUM,
    B,
    KroneckerSum,
    System,
    _mul,
    distance_polynomials,
    exchange_basis,
    trim,
    weight_and_potential,
    weighted_metric,
)
from .rotations import clebsch_gordan


def _linear(cu, cv, cw):
    c = np.zeros((2, 2, 2))
    c[1, 0, 0], c[0, 1, 0], c[0, 0, 1] = cu, cv, cw
    return c


def area_squared():
    """A^2 = u v w (u + v + w), the squared area of the particle triangle (@eq-rot-area)."""
    return _mul(_linear(1, 0, 0), _linear(0, 1, 0), _linear(0, 0, 1), _linear(1, 1, 1))


def _power(poly, n):
    out = np.ones((1, 1, 1))
    for _ in range(n):
        out = _mul(out, poly)
    return out


def scalar_forms(channels, poly):
    """Forms of a function f(r12, r1, r2) of the distances, given as poly = W f.

    f commutes with rotations, so it is diagonal in K. The pairs +-K contribute
    equally, and (@eq-rot-norm) the term of channel K is m_K W f h^2k chi chi'
    with m_0 = 1 and m_K = 2 for K > 0. f = 1 gives the mass form.
    """
    four_A2 = 4 * area_squared()
    return {(a, a): [((1 if K == 0 else 2) * _mul(poly, _power(four_A2, K)), 2 * K, None, None)]
            for a, K in enumerate(channels)}


def body_forms(system, J, channels, parity=1):
    """Weak forms {(a, b): [(numerator, p, test dir, trial dir), ...]}.

    Each term is numerator(u, v, w) / (v + w)^p, with directions 0, 1, 2 for
    derivatives along u, v, w and None for none, as in ``operators.kinetic_forms``.
    ``channels`` are the independent |K|; ``parity`` is +1 for natural parity
    (Phi_-K = (-1)^K Phi_K) and -1 for unnatural parity (Phi_-K = -(-1)^K Phi_K).
    The returned forms are those of 2T + 2V and of the mass, as two dicts, and
    include the factor 2 of the pairs +-K. The mass equals ``scalar_forms(channels, W)``.
    """
    r12, r1, r2 = distance_polynomials()
    W, P = weight_and_potential(system.Z)
    C = weighted_metric(system)
    A2 = area_squared()
    four_A2 = 4 * A2
    z_num = (_mul(r2, r2) - _mul(r1, r1)) / 2  # z R
    inv_mu = system.inv_mu_R

    def signed(K, Kp):
        """Terms of the pair of signed components (K, K') of (2H, M)."""
        k, m = abs(K), abs(Kp)
        H, M = [], []
        if K == Kp:
            hk = _power(four_A2, k)  # (h R)^2k
            M.append((_mul(W, hk), 2 * k, None, None))
            H.append((_mul(2 * P, hk), 2 * k, None, None))
            for i in range(3):
                for j in range(3):
                    H.append((_mul(C[i, j], hk), 2 * k, i, j))
            rot = J * (J + 1) - k * (k - 1)
            if rot and inv_mu:
                H.append((rot * inv_mu * _mul(W, hk), 2 * k + 2, None, None))
        elif abs(K - Kp) == 1 and inv_mu:
            if Kp == K + 1:
                coef, c = np.sqrt(J * (J + 1) - K * (K + 1)), K + 1
            else:
                coef, c = -np.sqrt(J * (J + 1) - K * (K - 1)), -(K - 1)
            n = k + m
            hn = _power(four_A2, (n - 1) // 2)  # (h R)^(n-1)
            if m + c:
                H.append(((m + c) * coef * inv_mu * _mul(W, hn, z_num), n + 2, None, None))
            # W D / R = r2 d_r1 - r1 d_r2, and d_r = sum_j B[j, r] d_q_j.
            base = coef * inv_mu * 2 * _mul(hn, A2)
            for d, factor in ((1, r2), (2, -r1)):
                poly = _mul(base, factor)
                for j in range(3):
                    if B[j, d]:
                        H.append((B[j, d] * poly, n + 1, None, j))
        return H, M

    def sign(K):
        """Phi_K in terms of the independent chi_|K|."""
        return 1.0 if K >= 0 else parity * (-1.0) ** K

    H, M = {}, {}
    for a, ka in enumerate(channels):
        for b, kb in enumerate(channels):
            Ha, Ma = [], []
            for K in {ka, -ka}:
                for Kp in {kb, -kb}:
                    s = sign(K) * sign(Kp)
                    h_terms, m_terms = signed(K, Kp)
                    Ha += [(s * poly, p, i, j) for poly, p, i, j in h_terms]
                    Ma += [(s * poly, p, i, j) for poly, p, i, j in m_terms]
            H[a, b], M[a, b] = Ha, Ma
    return H, M


class _PairQuadrature:
    """Quadrature on the (v, w) element pairs, and the local basis at its points."""

    def __init__(self, line, points):
        self.line = line
        self.pairs = []
        x, w = leggauss(points)
        for cv in range(line.n_cells):
            for cw in range(line.n_cells):
                if cv == cw == 0:
                    self.pairs.append(self._corner(points))
                else:
                    self.pairs.append(self._tensor(cv, cw, x, w))

    def _basis(self, cell, x):
        a, b = self.line.edges[cell : cell + 2]
        val, der = lagrange(self.line.reference_nodes(cell), 2 * (x - a) / (b - a) - 1)
        return val, der * 2 / (b - a)

    def _tensor(self, cv, cw, x, w):
        def rule(cell):
            a, b = self.line.edges[cell : cell + 2]
            return a + (b - a) * (x + 1) / 2, w * (b - a) / 2

        (xv, wv), (xw, ww) = rule(cv), rule(cw)
        return dict(
            kind="tensor", v=xv, w=xw, weight=np.outer(wv, ww),
            bv=self._basis(cv, xv), bw=self._basis(cw, xw),
            dofs=(self.line.dofs(cv), self.line.dofs(cw)),
        )

    def _corner(self, points):
        """Collapsed coordinates on the two triangles of the corner square."""
        e = self.line.edges[1]
        x, w = leggauss(points)
        s, ws = e * (x + 1) / 2, w * e / 2
        t, wt = (x + 1) / 2, w / 2
        S, T = np.meshgrid(s, t, indexing="ij")
        weight = (np.outer(ws, wt) * S).ravel()
        lo, hi = S.ravel(), (S * T).ravel()
        v, w_ = np.r_[lo, hi], np.r_[hi, lo]
        weight = np.r_[weight, weight]
        return dict(
            kind="points", v=v, w=w_, weight=weight,
            bv=self._basis(0, v), bw=self._basis(0, w_),
            dofs=(self.line.dofs(0), self.line.dofs(0)),
        )


def _assemble_vw(terms, quad, n, factor=None):
    """(v, w) factors {(u power, u test der, u trial der): X} with X[(i, j), (i', j')].

    ``factor(v, w)``, if given, multiplies every coefficient function.
    """
    groups = {}
    for poly, p, i, j in terms:
        poly = trim(poly)
        for k in np.flatnonzero(poly.any(axis=(1, 2))):
            key = (k, int(i == 0), int(j == 0))
            groups.setdefault(key, []).append((poly[k], p, i, j))
    out = {}
    for key, items in groups.items():
        X = np.zeros((n + 1,) * 4)  # (test v, test w, trial v, trial w)
        for pair in quad.pairs:
            dv, dw = pair["dofs"]
            if pair["kind"] == "tensor":
                V, Wg = np.meshgrid(pair["v"], pair["w"], indexing="ij")
            else:
                V, Wg = pair["v"], pair["w"]
            R = V + Wg
            extra = 1 if factor is None else factor(V, Wg)
            # Sum the coefficient functions per derivative pattern.
            patterns = {}
            for c2, p, i, j in items:
                g = polyval2d(V, Wg, c2) / R**p * extra
                pat = (int(i == 1), int(i == 2), int(j == 1), int(j == 2))
                patterns[pat] = patterns.get(pat, 0) + g
            for (tv, tw, sv, sw), g in patterns.items():
                G = g * pair["weight"]
                av, aw = pair["bv"][tv], pair["bw"][tw]
                cv, cw = pair["bv"][sv], pair["bw"][sw]
                if pair["kind"] == "tensor":
                    AC = np.einsum("qa,qc->qac", av, cv).reshape(len(pair["v"]), -1)
                    BD = np.einsum("qb,qd->qbd", aw, cw).reshape(len(pair["w"]), -1)
                    loc = AC.T @ G @ BD
                else:
                    AC = np.einsum("qa,qc->qac", av, cv).reshape(len(G), -1)
                    BD = np.einsum("qb,qd->qbd", aw, cw).reshape(len(G), -1)
                    loc = AC.T @ (G[:, None] * BD)
                Pv, Pw = len(dv), len(dw)
                loc = loc.reshape(Pv, Pv, Pw, Pw).transpose(0, 2, 1, 3)
                X[np.ix_(dv, dw, dv, dw)] += loc
        out[key] = X[:n, :n, :n, :n].reshape(n * n, n * n)
    return out


def _assemble(forms, test, trial, factor=None, quad=None, u_weight=None, u_extra=0):
    """KroneckerSum of forms {(a, b): terms}, channel a of ``test``, b of ``trial``.

    ``factor(v, w)`` multiplies the (v, w) integrands, evaluated with ``quad``
    (default: that of ``test``); ``u_weight(u)`` multiplies the u integrands, with
    ``u_extra`` more points per cell.
    """
    n = test.line_v.size
    St, Ss = test.symmetrizers, trial.symmetrizers
    ot, os_ = test.channel_offsets, trial.channel_offsets
    kmax = max(trim(poly).shape[0] - 1 for terms in forms.values() for poly, *_ in terms)
    Tu = test.line_u.moments(kmax=max(kmax, 2), extra=(kmax + 1) // 2 + u_extra,
                             weight=u_weight)
    quad = quad or test._quadrature
    blocks = {}
    for (a, b), terms in forms.items():
        for key, X in _assemble_vw(terms, quad, n, factor).items():
            full = blocks.setdefault(key, np.zeros((ot[-1], os_[-1])))
            full[ot[a] : ot[a + 1], os_[b] : os_[b + 1]] += St[a].T @ (Ss[b].T @ X.T).T
    return KroneckerSum([(Tu[key], X) for key, X in blocks.items()])


def _profile(start, length, power):
    """((x - start)/length)^power beyond ``start``, zero before it, for points of one cell.

    ``start`` is an element boundary, so a cell lies wholly on one side, and the
    side is read from the mean of its points; that also settles a point at ``start``.
    """
    def g(x):
        x = np.asarray(x, float)
        if x.mean() <= start:
            return np.zeros_like(x)
        return ((x - start) / length) ** power
    return g


@dataclass(frozen=True)
class BodyProblem:
    """Discretized problem at fixed J in the body frame along R (@sec-rotations).

    ``parity`` is +1 for natural parity, pi = (-1)^J, and -1 for unnatural parity,
    pi = -(-1)^J. ``exchange`` is +1 for singlets and -1 for triplets. ``K_max``
    truncates the components to |K| <= K_max (default: no truncation). Channel a of
    a state holds chi_K with K = ``channels[a]``; Phi_K = h^K chi_K.

    The (v, w) integrals use ``points`` Gauss points per direction and element;
    the default is twice the largest degree plus 8.

    ``nodal_mass`` integrates M, and only M, with the interpolation nodes as
    quadrature points, as in ``Problem`` (@eq-nodal-mass). M is then diagonal, with
    the entries m_K w_i w_j w_l W h^2K at the nodes; no node lies on an axis, so
    they are positive and R = v + w > 0. Energies are no longer upper bounds.
    """

    line_u: Line
    line_v: Line
    system: System = HELIUM
    exchange: int = 1
    J: int = 1
    parity: int = 1
    K_max: int | None = None
    points: int | None = None
    nodal_mass: bool = False

    def __post_init__(self):
        if self.exchange not in (1, -1) or self.parity not in (1, -1):
            raise ValueError("exchange and parity must be +1 or -1")
        if self.J < 0 or (self.J == 0 and self.parity < 0):
            raise ValueError("J = 0 has natural parity only")
        if not self.channels:
            raise ValueError("K_max leaves no component")

    @property
    def channels(self):
        top = self.J if self.K_max is None else min(self.J, self.K_max)
        return tuple(range(0 if self.parity > 0 else 1, top + 1))

    @property
    def size(self):
        return self.line_u.size * self.channel_offsets[-1]

    @property
    def default_shift(self):
        return -1.0001 * self.system.Z**2 * self.system.m

    @cached_property
    def symmetrizers(self):
        """chi_K(u, w, v) = sigma pi (-1)^K chi_K(u, v, w) (@tbl-rot-symmetry)."""
        pi = self.parity * (-1) ** self.J
        return [exchange_basis(self.line_v.size, self.exchange * pi * (-1) ** K)
                for K in self.channels]

    @cached_property
    def channel_offsets(self):
        return np.cumsum([0] + [S.shape[1] for S in self.symmetrizers])

    @cached_property
    def _quadrature(self):
        points = self.points or 2 * max(self.line_v.degrees) + 8
        return _PairQuadrature(self.line_v, points)

    @cached_property
    def _forms(self):
        return body_forms(self.system, self.J, self.channels, self.parity)

    def _assemble(self, forms):
        return _assemble(forms, self, self)

    def scalar_form(self, poly):
        """Matrix of a function of the distances, given as poly = W * function.

        The u moments are chosen exact for the degree of poly, so this also serves
        as ``expectation_form`` for ``State.expect``.
        """
        return self._assemble(scalar_forms(self.channels, poly))

    expectation_form = scalar_form

    @cached_property
    def M(self):
        if self.nodal_mass:
            return self._nodal_M()
        return self._assemble(self._forms[1])

    def _nodal_M(self):
        """Diagonal M: the mass forms evaluated at the interpolation nodes."""
        xu, wu = self.line_u.nodes(), self.line_u.nodal_weights()
        xv, wv = self.line_v.nodes(), self.line_v.nodal_weights()
        V, Wn = np.meshgrid(xv, xv, indexing="ij")
        weight = np.outer(wv, wv).ravel()
        R = (V + Wn).ravel()
        off = self.channel_offsets
        blocks = {}
        for (a, b), terms in scalar_forms(self.channels, weight_and_potential(self.system.Z)[0]).items():
            S = self.symmetrizers[a]
            for poly, p, _, _ in terms:
                poly = trim(poly)
                for k in np.flatnonzero(poly.any(axis=(1, 2))):
                    g = polyval2d(V.ravel(), Wn.ravel(), poly[k]) / R**p * weight
                    X = blocks.setdefault(k, np.zeros((off[-1], off[-1])))
                    # The exchange basis has disjoint columns, so this stays diagonal.
                    X[off[a] : off[a + 1], off[a] : off[a + 1]] += (S.T @ S.multiply(g[:, None])).toarray()
        return KroneckerSum([(np.diag(wu * xu**k), X) for k, X in blocks.items()])

    def mass_diagonal(self):
        """The diagonal of M, as a vector (for ``nodal_mass``)."""
        if not self.nodal_mass:
            raise ValueError("M is diagonal only with nodal_mass")
        return sum(np.kron(np.diag(U), np.diag(X)) for U, X in self.M.terms)

    @cached_property
    def V(self):
        return self.scalar_form(weight_and_potential(self.system.Z)[1])

    def absorber(self, start, power=2, start_u=None):
        """Matrix of the absorbing profile Gamma (@eq-cap), times W like a potential.

        Gamma = g(v) + g(w) [+ g(u)], g(q) = ((q - q0)/L)^n beyond q0 and zero before,
        with L the distance from q0 to the cutoff, so g = 1 at the end of the line.
        ``start`` (q0 for v and w) and ``start_u`` (for u; None: no u term) must be
        element boundaries; g is then a polynomial on every element, and the u
        integrals are exact. The (v, w) integrals get ``power`` more points.
        """
        def check(line, q0):
            if not any(np.isclose(q0, e) for e in line.edges[:-1]):
                raise ValueError(f"the absorber must start on an element boundary {line.edges[:-1]}")
            return _profile(q0, line.cutoff - q0, power)

        forms = scalar_forms(self.channels, weight_and_potential(self.system.Z)[0])
        g = check(self.line_v, start)
        points = (self.points or 2 * max(self.line_v.degrees) + 8) + power
        terms = _assemble(forms, self, self, factor=lambda v, w: g(v) + g(w),
                          quad=_PairQuadrature(self.line_v, points)).terms
        if start_u is not None:
            terms = terms + _assemble(forms, self, self, u_weight=check(self.line_u, start_u),
                                      u_extra=(power + 1) // 2).terms
        return KroneckerSum(terms)

    @cached_property
    def A(self):
        """T + V; the forms are those of 2H, hence the factor 1/2."""
        H = {key: [(poly / 2, p, i, j) for poly, p, i, j in terms]
             for key, terms in self._forms[0].items()}
        return self._assemble(H)


def body_components(state, u, v, w):
    """{K: Phi_K} at perimetric points for a solved ``BodyProblem`` state, K >= 0."""
    u, v, w = np.broadcast_arrays(*(np.asarray(x, float) for x in (u, v, w)))
    A2 = u * v * w * (u + v + w)
    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.where(v + w > 0, 2 * np.sqrt(A2) / (v + w), 0.0)
    return {K: h**K * state.perimetric(u, v, w, channel=a)
            for a, K in enumerate(state.problem.channels)}


# -- dipole coupling ---------------------------------------------------------


def _sign(K, parity):
    """Phi_K = sign * Phi_|K|: 1 for K >= 0, parity (-1)^K for K < 0."""
    return 1.0 if K >= 0 else parity * (-1.0) ** K


def dipole_forms(final, initial, gauge="length"):
    """Forms of X = sum_K,mu <J K 1 mu | J' K+mu> int Phi'_(K+mu) g^mu_K W.

    ``final`` (J') and ``initial`` (J) are ``BodyProblem``s; the trial functions are
    those of ``initial``. In the length gauge g^mu_K = r'_mu Phi_K: in the frame along
    R the vector r lies in the x'z' half-plane at the distance h from the z' axis
    (@eq-rot-height), so r'_0 = z and r'_(+-1) = -+h/sqrt(2).

    In the velocity gauge g^mu_K is the body component mu of grad_r applied to
    conj(D^J_MK) Phi_K. Moving r in the x'z' plane at fixed R leaves the frame
    unchanged; moving it along y' by dy rotates the frame about z' by dy/h, under
    which conj(D^J_MK) gains the factor exp(i K phi). Hence

        g^0_K = d_z Phi_K,    g^(+-1)_K = -+(d_h -+ K/h) Phi_K / sqrt(2),

    with d_h and d_z at fixed R and the other in-plane coordinate. From
    r1^2 = R^2/4 - R z + h^2 + z^2 and r2^2 = R^2/4 + R z + h^2 + z^2,
    d_h = h (d_r1/r1 + d_r2/r2) and d_z = ((z - R/2)/r1) d_r1 + ((z + R/2)/r2) d_r2.
    On Phi_K = h^k chi_K this gives

        g^mu_K = -mu/sqrt(2) [(k - mu K) h^(k-1) chi + h^(k+1) (d_r1/r1 + d_r2/r2) chi],

    and every power of h in the forms is again even.
    """
    if gauge not in ("length", "velocity"):
        raise ValueError("gauge must be 'length' or 'velocity'")
    r12, r1, r2 = distance_polynomials()
    W, _ = weight_and_potential(initial.system.Z)
    four_A2 = 4 * area_squared()
    z_num = (_mul(r2, r2) - _mul(r1, r1)) / 2  # z R
    half_R2 = _mul(r12, r12) / 2
    # W times the radial operators, with derivatives d_r1 (index 1) and d_r2 (index 2).
    W_E = ((1, _mul(r12, r2)), (2, _mul(r12, r1)))  # W (d_r1/r1 + d_r2/r2)
    W_F = ((1, _mul(r2, z_num - half_R2)), (2, _mul(r1, z_num + half_R2)))  # W d_z

    def derivative_terms(coef, poly, p, radial):
        """coef * poly / R^p times W (radial operator) chi, as forms on d_q_j chi."""
        out = []
        for d, factor in radial:
            base = coef * _mul(poly, factor)
            for j in range(3):
                if B[j, d]:
                    out.append((B[j, d] * base, p, None, j))
        return out

    J, Jp = initial.J, final.J
    forms = {}
    for a, kp in enumerate(final.channels):
        for b, k in enumerate(initial.channels):
            terms = []
            for Kp in {kp, -kp}:
                for K in {k, -k}:
                    mu = Kp - K
                    if abs(mu) > 1:
                        continue
                    c = clebsch_gordan(J, K, 1, mu, Jp, Kp)
                    c *= _sign(Kp, final.parity) * _sign(K, initial.parity)
                    if not c:
                        continue
                    n = k + kp
                    if gauge == "length" and mu == 0:
                        terms.append((c * _mul(W, _power(four_A2, k), z_num), 2 * k + 1,
                                      None, None))
                    elif gauge == "length":
                        terms.append((-mu * c / np.sqrt(2) * _mul(W, _power(four_A2, (n + 1) // 2)),
                                      n + 1, None, None))
                    elif mu == 0:
                        terms += derivative_terms(c, _power(four_A2, k), 2 * k, W_F)
                    else:
                        coef = -mu * c / np.sqrt(2)
                        if k - mu * K:
                            terms.append(((k - mu * K) * coef * _mul(W, _power(four_A2, (n - 1) // 2)),
                                          n - 1, None, None))
                        terms += derivative_terms(coef, _power(four_A2, (n + 1) // 2), n + 1, W_E)
            if terms:
                forms[a, b] = terms
    return forms


def dipole_form(final, initial, gauge="length"):
    """Matrix K with X = c_final^T K c_initial, or None if the dipole cannot couple them.

    In the length gauge X is the integral of @eq-rot-dipole for r; in the velocity
    gauge the same integral for grad_r. The dipole conserves the exchange symmetry,
    changes the parity and changes J by at most one, with J = 0 -> 0 forbidden. Both
    problems must use the same lines.
    """
    if (final.line_u, final.line_v, final.points) != (initial.line_u, initial.line_v,
                                                      initial.points):
        raise ValueError("both problems must use the same lines and quadrature")
    pi = initial.parity * (-1) ** initial.J
    pi_final = final.parity * (-1) ** final.J
    if (final.exchange != initial.exchange or pi_final != -pi
            or abs(final.J - initial.J) > 1 or final.J == initial.J == 0):
        return None
    forms = dipole_forms(final, initial, gauge)
    return _assemble(forms, final, initial) if forms else None


def reduced_r(state_final, state_initial, form=None, gauge="length"):
    """X of @eq-rot-dipole, <J'||r||J> / sqrt(2J+1), for vectors with c^T M c = 1.

    The velocity gauge uses [H, r] = -grad_r / mu_r, so that
    <f| r |i> = -<f| grad_r |i> / (mu_r (E_f - E_i)) for eigenstates.
    """
    if form is None:
        form = dipole_form(state_final.problem, state_initial.problem, gauge)
    if form is None:
        return 0.0
    X = state_final.vector @ (form @ state_initial.vector)
    if gauge == "velocity":
        dE = state_final.energy - state_initial.energy
        X = -state_initial.problem.system.inv_mu_r * X / dE
    return X


def line_strength(state_final, state_initial, form=None, gauge="length"):
    """S = |<J'||D||J>|^2 with D = x1 + x2 = -2 r, for vectors with c^T M c = 1.

    The angular integral of the three Wigner functions gives
    <J'M'| r_q |JM> = sqrt((2J+1)/(2J'+1)) <J M 1 q | J' M'> X, so
    <J'||r||J> = sqrt(2J+1) X in the convention of Edmonds; S is symmetric in the
    two states. ``form`` must be ``dipole_form(final, initial, gauge)``.
    """
    X = reduced_r(state_final, state_initial, form, gauge)
    return 4 * (2 * state_initial.problem.J + 1) * X**2


def oscillator_strength(state_a, state_b, form=None, gauge="length"):
    """Absorption oscillator strength from the lower to the upper state.

    f = 2 dE S / (3 (2 J_lower + 1)). ``form`` must be ``dipole_form(a, b, gauge)``.
    """
    S = line_strength(state_a, state_b, form, gauge)
    lower = state_a if state_a.energy < state_b.energy else state_b
    dE = abs(state_a.energy - state_b.energy)
    return 2 * dE * S / (3 * (2 * lower.problem.J + 1))
