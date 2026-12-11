"""Evaluation, expectation values and coalescence diagnostics of eigenstates."""

import numpy as np
from numpy.polynomial.legendre import leggauss

from .operators import B, _mul, distance_polynomials, weight_and_potential


def _union_breaks(points, lo, hi):
    pts = np.unique(np.clip(np.r_[lo, np.asarray(points, float), hi], lo, hi))
    return pts[np.diff(np.r_[pts, np.inf]) > 1e-14] if pts.size > 1 else np.array([lo, hi])


def piecewise_gauss(breaks, n):
    """Gauss-Legendre points and weights on consecutive intervals of ``breaks``."""
    x, w = leggauss(n)
    a, b = np.asarray(breaks[:-1]), np.asarray(breaks[1:])
    keep = b > a
    a, b = a[keep], b[keep]
    half = (b - a)[:, None] / 2
    return ((a[:, None] + b[:, None]) / 2 + half * x).ravel(), (half * w).ravel()


def intracule_density(F, line_u, line_v, s, n=None):
    """I(s) = int W F^2 delta(v + w - s) d^3q for a J = 0 amplitude F(u, v, w).

    With F normalized as int W F^2 d^3q = 1 this is the probability density of
    the electron-electron distance.
    """
    n = n or max(max(line_u.degrees), max(line_v.degrees)) + 4
    uq, uw = piecewise_gauss(np.asarray(line_u.edges), n)
    edges = np.asarray(line_v.edges)
    out = np.zeros(np.size(s))
    for i, si in enumerate(np.atleast_1d(s)):
        if si <= 0:
            continue
        br = _union_breaks(np.r_[edges, si - edges], 0.0, min(si, edges[-1]))
        vq, vw = piecewise_gauss(br, n)
        wq = si - vq
        ok = wq <= edges[-1]
        vq, vw, wq = vq[ok], vw[ok], wq[ok]
        U, V = np.meshgrid(uq, vq, indexing="ij")
        Wq = np.broadcast_to(wq, U.shape)
        weight = (V + Wq) * (U + Wq) * (U + V)
        out[i] = np.einsum("i,j,ij->", uw, vw, weight * F(U, V, Wq) ** 2)
    return out


class State:
    """An eigenstate with shape functions F_l(u, v, w), l = 0..J.

    The vector is normalized as c^T M c = 1. At J = 0 the wavefunction is then
    Psi(x1, x2) = F(u, v, w) / (4 pi), normalized to one in d^3x1 d^3x2.
    """

    def __init__(self, problem, vector, energy):
        self.problem, self.vector, self.energy = problem, vector, energy
        nv, offsets = problem.line_v.size, problem.channel_offsets
        c = vector.reshape(problem.line_u.size, -1)
        self.coefficients = [
            (S @ c[:, offsets[l] : offsets[l + 1]].T).T.reshape(-1, nv, nv)
            for l, S in enumerate(problem.symmetrizers)
        ]

    # -- pointwise values --------------------------------------------------

    def perimetric(self, u, v, w, channel=0, derivatives=False):
        """F_l at perimetric points (broadcast); with derivatives, also dF/du, dv, dw."""
        u, v, w = np.broadcast_arrays(*(np.asarray(x, float) for x in (u, v, w)))
        shape = u.shape
        bu, du = self.problem.line_u.evaluate(u.ravel())
        bv, dv = self.problem.line_v.evaluate(v.ravel())
        bw, dw = self.problem.line_v.evaluate(w.ravel())
        c = self.coefficients[channel]

        ni, nj, nk = c.shape

        def contract(a, b_, c_):
            # (i j, k) @ (k, p) with BLAS, then the two cheap contractions.
            t = (c.reshape(ni * nj, nk) @ c_.T).reshape(ni, nj, -1)
            inner = np.einsum("pj,ijp->pi", b_, t, optimize=True)
            return np.einsum("pi,pi->p", a, inner).reshape(shape)

        value = contract(bu, bv, bw)
        if not derivatives:
            return value
        return value, contract(du, bv, bw), contract(bu, dv, bw), contract(bu, bv, dw)

    def __call__(self, r12, r1, r2):
        """F at distances (r12, r1, r2), broadcast together (J = 0 only)."""
        if self.problem.J:
            raise ValueError("pointwise values are implemented for J = 0")
        d = np.stack(np.broadcast_arrays(r12, r1, r2), axis=-1).astype(float)
        q = d @ B.T
        # Remove the roundoff of collinear configurations only.
        tiny = 1e-12 * (1 + d.sum(axis=-1, keepdims=True))
        q = np.where((q < 0) & (q > -tiny), 0.0, q)
        if (q < 0).any():
            raise ValueError("distances violate the triangle inequality")
        return self.perimetric(q[..., 0], q[..., 1], q[..., 2])

    def wavefunction(self, x1, x2):
        """Psi(x1, x2) for J = 0, electron positions relative to the nucleus."""
        x1, x2 = np.broadcast_arrays(np.asarray(x1, float), np.asarray(x2, float))
        n = lambda x: np.linalg.norm(x, axis=-1)  # noqa: E731
        return self(n(x1 - x2), n(x1), n(x2)) / (4 * np.pi)

    # -- expectation values ------------------------------------------------

    def expect(self, poly):
        """<f> for a function f of the distances, given as poly = W f (a polynomial)."""
        degree = max(poly.shape) - 1 + 2 * self.problem.J
        form = self.problem.scalar_form(poly, self.problem.moments(kmax=max(degree, 2)))
        return self.vector @ (form @ self.vector)

    def mean_values(self):
        """Distances, inverse distances and squared distances (per electron)."""
        r12, r1, r2 = distance_polynomials()
        W = _mul(r12, r1, r2)
        return {
            "r1": self.expect(_mul(W, r1)),
            "r12": self.expect(_mul(W, r12)),
            "r1^2": self.expect(_mul(W, r1, r1)),
            "r12^2": self.expect(_mul(W, r12, r12)),
            "1/r1": self.expect(_mul(r12, r2)),
            "1/r12": self.expect(_mul(r1, r2)),
        }

    def virial_ratio(self):
        """-<V>/<T>, equal to 2 for an exact Coulomb eigenstate."""
        V = self.vector @ (self.problem.V @ self.vector)
        return V / (V - self.energy)

    # -- coalescences (J = 0) -----------------------------------------------

    def _axis_integral(self, values_on_axis, line):
        x, w = piecewise_gauss(np.asarray(line.edges), max(line.degrees) + 4)
        return np.sum(w * x**2 * values_on_axis(x) ** 2) / (4 * np.pi)

    def delta_eN(self):
        """<delta^3(r1)>: on the v axis u = w = 0, r2 = r12 = v."""
        line = self.problem.line_v
        return self._axis_integral(lambda x: self.perimetric(0 * x, x, 0 * x), line)

    def delta_ee(self):
        """<delta^3(r12)>: on the u axis v = w = 0, r1 = r2 = u."""
        line = self.problem.line_u
        return self._axis_integral(lambda x: self.perimetric(x, 0 * x, 0 * x), line)

    def cusp_eN(self, v):
        """(dF/dr1)/F on the axis r1 = 0 at r2 = v, holding r2 and r12 fixed.

        By @eq-kato this is -Z mu_eN for every v.
        """
        v = np.asarray(v, float)
        F, Fu, Fv, Fw = self.perimetric(0 * v, v, 0 * v, derivatives=True)
        return 0.5 * (Fu - Fv + Fw) / F

    def cusp_ee(self, u):
        """(dF/dr12)/F on the axis r12 = 0 at r1 = r2 = u; exactly mu_ee = 1/2."""
        u = np.asarray(u, float)
        F, Fu, Fv, Fw = self.perimetric(u, 0 * u, 0 * u, derivatives=True)
        return 0.5 * (-Fu + Fv + Fw) / F

    def fock_residual(self, t, ray=(1.0, 1.0, 1.0)):
        """Residual of the first-order Fock expansion along q = t * ray.

        Returns (rho, residual / (F(0) rho^2), h). By @eq-fock-expansion the
        second array tends to F20/F(0) + c_log h log(rho) as rho -> 0.
        """
        system = self.problem.system
        t = np.asarray(t, float)
        u, v, w = (np.asarray(ray, float)[:, None] * t).reshape(3, -1)
        r12, r1, r2 = (v + w), (u + w), (u + v)
        rho, h = hyperradius(system, r12, r1, r2)
        F0 = self.perimetric(0.0, 0.0, 0.0)
        first = system.mu_ee * r12 - system.Z * system.mu_eN * (r1 + r2)
        res = self.perimetric(u, v, w) / F0 - 1 - first
        return rho, res / rho**2, h

    # -- reduced densities (J = 0) -------------------------------------------

    def intracule(self, s, n=None):
        """Density of r12: I(s) = <delta(r12 - s)>, normalized to one over s."""
        return intracule_density(self.perimetric, self.problem.line_u, self.problem.line_v, s, n)

    def radial_density(self, r, n=None):
        """Density of r1: D(r) = <delta(r1 - r)>, normalized to one over r."""
        lu, lv = self.problem.line_u, self.problem.line_v
        n = n or max(max(lu.degrees), max(lv.degrees)) + 4
        edges_u, edges_v = np.asarray(lu.edges), np.asarray(lv.edges)
        vq, vw = piecewise_gauss(edges_v, n)
        W, _ = weight_and_potential(self.problem.system.Z)
        out = np.zeros(np.size(r))
        for i, ri in enumerate(np.atleast_1d(r)):
            # r1 = u + w = ri: u in [0, ri], w = ri - u.
            br = _union_breaks(np.r_[edges_u, ri - edges_v], 0.0, min(ri, edges_u[-1]))
            uq, uw = piecewise_gauss(br, n)
            wq = ri - uq
            ok = wq <= edges_v[-1]
            uq, uw, wq = uq[ok], uw[ok], wq[ok]
            U, V = np.meshgrid(uq, vq, indexing="ij")
            Wq = np.broadcast_to(wq[:, None], U.shape)
            F = self.perimetric(U, V, Wq)
            weight = np.polynomial.polynomial.polyval3d(U, V, Wq, W)
            out[i] = np.einsum("i,j,ij->", uw, vw, weight * F**2)
        return out


def hyperradius(system, r12, r1, r2, m0=1.0):
    """Mass-scaled hyperradius and h = (X^2 - Y^2) / rho^2 (@eq-hyperradius)."""
    X2 = r12**2 / (system.inv_mu_R * m0)
    Y2 = ((r1**2 + r2**2) / 2 - r12**2 / 4) / (system.inv_mu_r * m0)
    return np.sqrt(X2 + Y2), (X2 - Y2) / (X2 + Y2)


def fock_log_coefficient(system, n=24, m0=1.0):
    """c_log with Psi = Psi(0) [1 + first + ... + c_log h rho^2 log rho + ...].

    Projection of the second-order Fock equation on the hyperspherical harmonic h
    (@eq-fock-log). A degree-zero function g on rays has a sphere integral
    proportional to the integral of g W / rho^6 over the simplex u + v + w = 1,
    which absorbs the Coulomb singularities of the potential in P = W V.
    Ported from the H2+ package with general Z.
    """
    from numpy.polynomial.legendre import leggauss as lg

    x, w = lg(n)
    x, w = (x + 1) / 2, w / 2
    edges = np.r_[0.0, 2.0 ** np.arange(-12, 1)]
    a = (edges[:-1, None] + np.diff(edges)[:, None] * x).ravel()
    wa = (np.diff(edges)[:, None] * w).ravel()
    a, s = np.meshgrid(a, x, indexing="ij")
    weight = np.outer(wa, w) * a
    # simplex point (u, v, w) = (1 - a, a s, a (1 - s)); distances follow.
    u_, v_, w_ = 1 - a, a * s, a * (1 - s)
    r12, r1, r2 = v_ + w_, u_ + w_, u_ + v_
    rho, h = hyperradius(system, r12, r1, r2, m0)
    Z = system.Z
    P = r1 * r2 - Z * r12 * (r1 + r2)
    first = system.mu_ee * r12 - Z * system.mu_eN * (r1 + r2)
    source = np.sum(weight * h * P * first / rho**6)
    return m0 / 4 * source / np.sum(weight * h**2 * r12 * r1 * r2 / rho**6)
