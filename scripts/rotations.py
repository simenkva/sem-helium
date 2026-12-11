"""Checks and data for the chapter on rotations (@sec-rotations).

Stages:
    check    numerical checks of every formula of the chapter against brute force in
             six dimensions; writes figures/data/rotation_checks.json
    weights  body-frame components of the computed 2 1P and 2 3P states and the
             distribution of their norm over K; writes figures/data/rotation_weights.json
    body     P states and 2p^2 3P^e solved in the body frame along R (helium_sem.body),
             against the laboratory frame; writes figures/data/body_frame.json
    truncation  3 1D with |K| <= K_max in the body frame; writes body_truncation.json
    expectation  mean values of distances in the body frame (BodyProblem.scalar_form)
             against the laboratory frame; writes figures/data/body_expectation.json
    dipole   oscillator strengths S -> P in both frames, and the line 2p^2 3P^e ->
             1s2p 3P^o, in the length and (body frame) velocity gauges; writes
             figures/data/body_dipole.json

Usage: python scripts/rotations.py [stage ...]
"""

import json
import sys
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from helium_sem.lines import Line  # noqa: E402
from helium_sem.rotations import (  # noqa: E402
    body_frame,
    euler_zyz,
    harmonic_body_components,
    rotation_zyz,
    wigner_D,
    wigner_d,
)
from helium_sem.state import piecewise_gauss  # noqa: E402
from helium_sem.storage import unpack  # noqa: E402

DATA = ROOT / "figures" / "data"
rng = np.random.default_rng(2024)


def save(name, obj):
    (DATA / f"{name}.json").write_text(json.dumps(obj, indent=1))
    print("wrote", name)


# -- a two-vector system with random body components ---------------------------------

a_, b_, t_ = sp.symbols("a b t", positive=True)


def random_components(J, parity=None):
    """Smooth random Phi_K(a, b, theta) that vanish like sin^|K| at collinear shapes."""
    out = {}
    for K in range(-J, J + 1):
        c = rng.uniform(-1, 1, 4)
        out[K] = (
            sp.exp(-sp.Rational(7, 10) * a_ - sp.Rational(1, 2) * b_ + c[0] * a_ * b_ / 5)
            * (1 + c[1] * sp.cos(t_) + c[2] * sp.cos(t_) ** 2 + c[3] * a_ * sp.cos(t_))
            * sp.sin(t_) ** abs(K)
        )
    return out


def lambdify(phis):
    num = {}
    for K, f in phis.items():
        exprs = (
            f,
            sp.diff(a_ * f, a_, 2) / a_,
            sp.diff(b_ * f, b_, 2) / b_,
            sp.diff(f, t_),
            -sp.diff(sp.sin(t_) * sp.diff(f, t_), t_) / sp.sin(t_) + K**2 * f / sp.sin(t_) ** 2,
        )
        num[K] = [sp.lambdify((a_, b_, t_), e, "numpy") for e in exprs]
    return num


def assemble(J, M, num, a, b):
    """Psi(a, b) = sum_K conj(D^J_MK(Omega)) Phi_K(|a|, |b|, theta), frame along a."""
    R, th = body_frame(a, b)
    al, be, ga = euler_zyz(R)
    A, Bn = np.linalg.norm(a), np.linalg.norm(b)
    return sum(np.conj(wigner_D(J, M, K, al, be, ga)) * num[K][0](A, Bn, th) for K in num)


def laplacian(f, x, idx, h):
    out = 0
    for i in idx:
        e = np.zeros(6)
        e[i] = h
        out += (-f(x + 2 * e) + 16 * f(x + e) - 30 * f(x) + 16 * f(x - e) - f(x - 2 * e)) / (
            12 * h * h
        )
    return out


def lam(J, K, s):
    """lambda_+-(J, K) = sqrt(J(J+1) - K(K +- 1))."""
    return np.sqrt(J * (J + 1) - K * (K + s))


def body_kinetic(J, num, A, Bn, th, mua, mub):
    """2T in the body frame (@eq-rot-body-kinetic), component by component."""
    out = {}
    for K in num:
        f, fa, fb, ft, lt = (g(A, Bn, th) for g in num[K])
        val = (
            -fa / mua
            - fb / mub
            + (1 / (mua * A * A) + 1 / (mub * Bn * Bn)) * lt
            + (J * (J + 1) - 2 * K * K) * f / (mua * A * A)
        )
        if K - 1 in num:
            g = num[K - 1]
            val -= lam(J, K, -1) * (g[3](A, Bn, th) - (K - 1) / np.tan(th) * g[0](A, Bn, th)) / (
                mua * A * A
            )
        if K + 1 in num:
            g = num[K + 1]
            val += lam(J, K, +1) * (g[3](A, Bn, th) + (K + 1) / np.tan(th) * g[0](A, Bn, th)) / (
                mua * A * A
            )
        out[K] = val
    return out


def check_kinetic(J, mua=1.0, mub=0.37, points=8):
    num = lambdify(random_components(J))
    errors = {h: 0.0 for h in (4e-3, 2e-3)}
    scale = 0.0
    for _ in range(points):
        M = int(rng.integers(-J, J + 1))
        x = rng.normal(size=6) * 0.9
        a, b = x[:3], x[3:]
        R, th = body_frame(a, b)
        al, be, ga = euler_zyz(R)
        comps = body_kinetic(J, num, np.linalg.norm(a), np.linalg.norm(b), th, mua, mub)
        predicted = sum(np.conj(wigner_D(J, M, K, al, be, ga)) * comps[K] for K in comps)
        psi = lambda y: assemble(J, M, num, y[:3], y[3:])  # noqa: E731
        for h in errors:
            brute = -laplacian(psi, x, range(3), h) / mua - laplacian(psi, x, range(3, 6), h) / mub
            errors[h] = max(errors[h], abs(brute - predicted))
        scale = max(scale, abs(predicted))
    return dict(J=J, max_error={str(h): e for h, e in errors.items()}, scale=scale)


def check_symmetries(J, points=6):
    """Parity and exchange in the frames along r and along R (@tbl-rot-symmetry)."""
    num = lambdify(random_components(J))
    out = {}
    for axis in ("r", "R"):
        err_p, err_x = 0.0, 0.0
        for _ in range(points):
            M = int(rng.integers(-J, J + 1))
            Rv, rv = rng.normal(size=3), rng.normal(size=3)
            # Parity: (R, r) -> (-R, -r). Prediction: component K becomes
            # (-1)^(J+K) Phi_{-K} at the same shape.
            a, b = (rv, Rv) if axis == "r" else (Rv, rv)
            lhs = assemble(J, M, num, -a, -b)
            Rm, th = body_frame(a, b)
            al, be, ga = euler_zyz(Rm)
            A, Bn = np.linalg.norm(a), np.linalg.norm(b)
            rhs = sum(
                np.conj(wigner_D(J, M, K, al, be, ga)) * (-1) ** (J + K) * num[-K][0](A, Bn, th)
                for K in num
            )
            err_p = max(err_p, abs(lhs - rhs))
            # Exchange: R -> -R, r -> r, so theta -> pi - theta.
            if axis == "r":
                lhs = assemble(J, M, num, rv, -Rv)
                Rm, th = body_frame(rv, Rv)
                al, be, ga = euler_zyz(Rm)
                A, Bn = np.linalg.norm(rv), np.linalg.norm(Rv)
                # Prediction: (-1)^K Phi_K(pi - theta).
                rhs = sum(
                    np.conj(wigner_D(J, M, K, al, be, ga))
                    * (-1) ** K
                    * num[K][0](A, Bn, np.pi - th)
                    for K in num
                )
            else:
                lhs = assemble(J, M, num, -Rv, rv)
                Rm, th = body_frame(Rv, rv)
                al, be, ga = euler_zyz(Rm)
                A, Bn = np.linalg.norm(Rv), np.linalg.norm(rv)
                # Prediction: (-1)^J Phi_{-K}(pi - theta).
                rhs = sum(
                    np.conj(wigner_D(J, M, K, al, be, ga))
                    * (-1) ** J
                    * num[-K][0](A, Bn, np.pi - th)
                    for K in num
                )
            err_x = max(err_x, abs(lhs - rhs))
        out[axis] = dict(parity=err_p, exchange=err_x)
    return dict(J=J, **out)


def check_harmonics(J, points=6):
    """R_+^(J-l) r_+^l = sum_K conj(D^J_JK) T_K in both frames (@eq-rot-map)."""
    err = 0.0
    for _ in range(points):
        Rv, rv = rng.normal(size=3), rng.normal(size=3)
        for axis in ("r", "R"):
            a, b = (rv, Rv) if axis == "r" else (Rv, rv)
            Rm, th = body_frame(a, b)
            al, be, ga = euler_zyz(Rm)
            for l in range(J + 1):
                lab = (Rv[0] + 1j * Rv[1]) ** (J - l) * (rv[0] + 1j * rv[1]) ** l
                comps = harmonic_body_components(
                    J, l, np.linalg.norm(Rv), np.linalg.norm(rv), th, axis
                )
                body = sum(np.conj(wigner_D(J, J, K, al, be, ga)) * v for K, v in comps.items())
                err = max(err, abs(lab - body))
    return dict(J=J, max_error=err)


def body_projection(J, f, a, b, samples=40):
    """Body components Phi_K of f (an M = J function of the two vectors) at one shape,
    by least squares over random rotations of the configuration."""
    Rm, th = body_frame(a, b)
    rows, vals = [], []
    for _ in range(samples):
        al, be, ga = rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)
        Q = rotation_zyz(al, be, ga)
        Om = euler_zyz(Q @ Rm)
        rows.append([np.conj(wigner_D(J, J, K, *Om)) for K in range(-J, J + 1)])
        vals.append(f(Q @ a, Q @ b))
    sol, *_ = np.linalg.lstsq(np.array(rows), np.array(vals), rcond=None)
    return dict(zip(range(-J, J + 1), sol))


def check_unnatural(J, points=4):
    """(R x r)_+ R_+^(J-1-l) r_+^l: no K = 0 component, (-1)^K Phi_-K = -Phi_K."""
    plus = lambda x: x[0] + 1j * x[1]  # noqa: E731
    k0, sym = 0.0, 0.0
    for _ in range(points):
        Rv, rv = rng.normal(size=3), rng.normal(size=3)
        for l in range(J):
            f = lambda R_, r_: plus(np.cross(R_, r_)) * plus(R_) ** (J - 1 - l) * plus(r_) ** l  # noqa: E731
            phi = body_projection(J, f, rv, Rv)  # frame along r
            k0 = max(k0, abs(phi[0]))
            sym = max(sym, max(abs((-1) ** K * phi[-K] + phi[K]) for K in phi))
    return dict(J=J, K0=k0, parity_relation=sym)


def check_dipole(Jf, Ji, n=12):
    """Orientation integral of conj(Psi'_J'M') r_q Psi_JM at one shape against
    8 pi^2/(2J'+1) <J M 1 q|J' M'> sum <J K 1 mu|J' K+mu> conj(Phi'_K+mu) r'_mu Phi_K,
    with r'_0 = z and r'_+-1 = -+h/sqrt(2) (helium_sem.body.dipole_forms)."""
    from numpy.polynomial.legendre import leggauss

    from helium_sem.rotations import clebsch_gordan

    h, z = rng.uniform(0.3, 2), rng.uniform(-1, 1)
    r0 = np.array([h, 0.0, z])  # r in the frame along R: x' > 0, y' = 0
    rb = {0: z, 1: -h / np.sqrt(2), -1: h / np.sqrt(2)}
    phi_i = {K: complex(*rng.normal(size=2)) for K in range(-Ji, Ji + 1)}
    phi_f = {K: complex(*rng.normal(size=2)) for K in range(-Jf, Jf + 1)}
    xa = 2 * np.pi * np.arange(2 * n) / (2 * n)  # trapezoid in alpha, gamma: exact
    xb, wb = leggauss(n)
    err, scale = 0.0, 0.0
    for M in range(-Ji, Ji + 1):
        for q in (-1, 0, 1):
            Mf = M + q
            if abs(Mf) > Jf:
                continue
            total = 0j
            for al in xa:
                for cb, w in zip(xb, wb):
                    be = np.arccos(cb)
                    for ga in xa:
                        x = rotation_zyz(al, be, ga) @ r0
                        rq = {1: -(x[0] + 1j * x[1]) / np.sqrt(2), 0: x[2],
                              -1: (x[0] - 1j * x[1]) / np.sqrt(2)}[q]
                        psi_i = sum(np.conj(wigner_D(Ji, M, K, al, be, ga)) * v
                                    for K, v in phi_i.items())
                        psi_f = sum(np.conj(wigner_D(Jf, Mf, K, al, be, ga)) * v
                                    for K, v in phi_f.items())
                        total += w * np.conj(psi_f) * rq * psi_i
            total *= (2 * np.pi / (2 * n)) ** 2
            body = sum(clebsch_gordan(Ji, K, 1, mu, Jf, K + mu) * np.conj(phi_f[K + mu])
                       * rb[mu] * phi_i[K]
                       for K in phi_i for mu in (-1, 0, 1) if abs(K + mu) <= Jf)
            body *= 8 * np.pi**2 / (2 * Jf + 1) * clebsch_gordan(Ji, M, 1, q, Jf, Mf)
            err, scale = max(err, abs(total - body)), max(scale, abs(body))
    return dict(Jf=Jf, Ji=Ji, max_error=err / scale)


def check_velocity(Jf, Ji, n=10, step=1e-5):
    """As check_dipole for grad_r: lab gradient by central differences in 6D against
    g^0_K = d_z Phi_K, g^(+-1)_K = -+(d_h -+ K/h) Phi_K / sqrt(2) in the frame along R."""
    from numpy.polynomial.legendre import leggauss

    from helium_sem.rotations import clebsch_gordan

    Rlen, h0, z0 = rng.uniform(0.5, 2), rng.uniform(0.3, 2), rng.uniform(-1, 1)
    coef = {(J, K): rng.normal(size=4) for J in {Ji, Jf} for K in range(-J, J + 1)}

    def phi(J, K, h, z):
        a, b, c, d = coef[J, K]
        return h ** abs(K) * (a + b * z + c * h**2 + d * z * h) * np.exp(-0.3 * h**2 - 0.2 * z**2)

    def body_g(J, K, mu):
        dh = (phi(J, K, h0 + step, z0) - phi(J, K, h0 - step, z0)) / (2 * step)
        dz = (phi(J, K, h0, z0 + step) - phi(J, K, h0, z0 - step)) / (2 * step)
        if mu == 0:
            return dz
        return -mu * (dh - mu * K * phi(J, K, h0, z0) / h0) / np.sqrt(2)

    def psi(J, Rv, rv):
        """Psi_JM for all M at a configuration, frame along R."""
        Rm, _ = body_frame(Rv, rv)
        Om = euler_zyz(Rm)
        z = rv @ Rv / np.linalg.norm(Rv)
        h = np.linalg.norm(rv - z * Rv / np.linalg.norm(Rv))
        return np.array([sum(np.conj(wigner_D(J, M, K, *Om)) * phi(J, K, h, z)
                             for K in range(-J, J + 1)) for M in range(-J, J + 1)])

    R0, r0 = np.array([0.0, 0.0, Rlen]), np.array([h0, 0.0, z0])
    xa = 2 * np.pi * np.arange(2 * n) / (2 * n)
    xb, wb = leggauss(n)
    total = np.zeros((2 * Jf + 1, 2 * Ji + 1, 3), complex)  # (M', M, q)
    for al in xa:
        for cb, w in zip(xb, wb):
            be = np.arccos(cb)
            for ga in xa:
                Q = rotation_zyz(al, be, ga)
                Rv, rv = Q @ R0, Q @ r0
                grad = []
                for e in np.eye(3):
                    grad.append((psi(Ji, Rv, rv + step * e) - psi(Ji, Rv, rv - step * e))
                                / (2 * step))
                gx, gy, gz = grad
                comps = {1: -(gx + 1j * gy) / np.sqrt(2), 0: gz, -1: (gx - 1j * gy) / np.sqrt(2)}
                pf = np.conj(psi(Jf, Rv, rv))
                for iq, q in enumerate((-1, 0, 1)):
                    total[:, :, iq] += w * np.outer(pf, comps[q])
    total *= (2 * np.pi / (2 * n)) ** 2
    err, scale = 0.0, 0.0
    for M in range(-Ji, Ji + 1):
        for iq, q in enumerate((-1, 0, 1)):
            Mf = M + q
            if abs(Mf) > Jf:
                continue
            body = sum(clebsch_gordan(Ji, K, 1, mu, Jf, K + mu) * phi(Jf, K + mu, h0, z0)
                       * body_g(Ji, K, mu)
                       for K in range(-Ji, Ji + 1) for mu in (-1, 0, 1) if abs(K + mu) <= Jf)
            body *= 8 * np.pi**2 / (2 * Jf + 1) * clebsch_gordan(Ji, M, 1, q, Jf, Mf)
            err = max(err, abs(total[Mf + Jf, M + Ji, iq] - body))
            scale = max(scale, abs(body))
    return dict(Jf=Jf, Ji=Ji, max_error=err / scale)


def check_conventions():
    """Y_lm(Q x) = sum_k conj(D^l_mk(Q)) Y_lk(x) and d^J_{-K,K}(pi) = (-1)^(J+K)."""
    from scipy.special import sph_harm_y

    al, be, ga = rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)
    Q = rotation_zyz(al, be, ga)
    x = rng.normal(size=3)

    def Y(l, m, y):
        r = np.linalg.norm(y)
        return sph_harm_y(l, m, np.arccos(y[2] / r), np.arctan2(y[1], y[0]))

    err = 0.0
    for l in range(4):
        for m in range(-l, l + 1):
            rhs = sum(np.conj(wigner_D(l, m, k, al, be, ga)) * Y(l, k, x) for k in range(-l, l + 1))
            err = max(err, abs(Y(l, m, Q @ x) - rhs))
    d_err = max(
        abs(wigner_d(J, -K, K, np.pi) - (-1) ** (J + K)) for J in range(5) for K in range(-J, J + 1)
    )
    return dict(D_convention=err, d_pi=float(d_err))


def check():
    out = dict(conventions=check_conventions())
    print(out["conventions"])
    out["kinetic"] = [check_kinetic(J) for J in (1, 2, 3)]
    print(out["kinetic"])
    out["symmetries"] = [check_symmetries(J) for J in (1, 2, 3)]
    print(out["symmetries"])
    out["harmonics"] = [check_harmonics(J) for J in (1, 2, 3, 4)]
    print(out["harmonics"])
    out["unnatural"] = [check_unnatural(J) for J in (1, 2, 3)]
    print(out["unnatural"])
    out["dipole"] = [check_dipole(Jf, Ji) for Jf, Ji in ((1, 0), (1, 1), (2, 1), (1, 2), (3, 2), (2, 2))]
    print(out["dipole"])
    out["velocity"] = [check_velocity(Jf, Ji) for Jf, Ji in ((1, 0), (1, 1), (2, 1), (1, 2), (2, 2))]
    print(out["velocity"])
    save("rotation_checks", out)


def octant_grid(state, n=12):
    """Tensor Gauss grid over the mesh of a state: points (u, v, w) and weights."""
    lu, lv = state.problem.line_u, state.problem.line_v
    xu, wu = piecewise_gauss(lu.edges, n)
    xv, wv = piecewise_gauss(lv.edges, n)
    U, V, Wc = np.meshgrid(xu, xv, xv, indexing="ij")
    weights = wu[:, None, None] * wv[None, :, None] * wv[None, None, :]
    return U, V, Wc, weights


def body_components(state, U, V, Wc, axis):
    """Phi_K = sum_l F_l T_Kl on a grid (@eq-rot-map), and the shape variables."""
    J = state.problem.J
    r12, r1, r2 = V + Wc, U + Wc, U + V
    R = r12
    r = np.sqrt(np.maximum(0.5 * (r1**2 + r2**2) - 0.25 * r12**2, 0.0))
    Rr = 0.5 * (r2**2 - r1**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.where(R * r > 0, Rr / (R * r), 1.0)
    theta = np.arccos(np.clip(cos, -1, 1))
    F = [state.perimetric(U, V, Wc, channel=l) for l in range(J + 1)]
    phi = {}
    for l in range(J + 1):
        for K, t in harmonic_body_components(J, l, R, r, theta, axis).items():
            phi[K] = phi.get(K, 0) + t * F[l]
    return phi, dict(r12=r12, r1=r1, r2=r2, R=R, r=r)


def weights():
    from numpy.polynomial.polynomial import polyval3d

    from helium_sem.operators import harmonic_norm, harmonic_overlaps

    states = np.load(DATA / "p_states.npz")
    out = {}
    edges = np.linspace(0, 30, 61)
    for label, prefix in (("2 1P", "p2"), ("2 3P", "tp2")):
        state = unpack(states, prefix)
        J = state.problem.J
        U, V, Wc, w = octant_grid(state, n=24)
        weight = w * (V + Wc) * (U + Wc) * (U + V)  # W du dv dw, proportional to the measure
        # Norm from the orientation averages of the solid harmonics.
        A = harmonic_overlaps(J)
        F = [state.perimetric(U, V, Wc, channel=l) for l in range(J + 1)]
        lab = sum(
            polyval3d(U, V, Wc, A[a][b]) * F[a] * F[b] for a in range(J + 1) for b in range(J + 1)
        )
        norm_lab = 8 * np.pi**2 * harmonic_norm(J) * np.sum(weight * lab)
        entry = dict(energy=state.energy)
        for axis in ("r", "R"):
            phi, shape = body_components(state, U, V, Wc, axis)
            per_K = {K: float(np.sum(weight * np.abs(v) ** 2)) for K, v in phi.items()}
            norm_body = 8 * np.pi**2 / (2 * J + 1) * sum(per_K.values())
            outer = np.maximum(shape["r1"], shape["r2"])
            profile = {}
            for K, v in phi.items():
                hist, _ = np.histogram(outer, bins=edges, weights=weight * np.abs(v) ** 2)
                profile[str(K)] = hist.tolist()
            total = sum(per_K.values())
            entry[axis] = dict(
                fractions={str(K): x / total for K, x in per_K.items()},
                norm_body=norm_body,
                norm_lab=norm_lab,
                profile=profile,
            )
            print(label, axis, {K: f"{x / total:.3e}" for K, x in per_K.items()},
                  "norms", norm_body, norm_lab)
        out[label] = entry
    out["edges"] = edges.tolist()
    save("rotation_weights", out)


# Clamped-nucleus references: Aznabaev, Bekbaev and Korobov (2018) for the P states,
# Mukherjee and Mukherjee, PRA 69, 064501 (2004), -0.7105001556, for 2p^2 3P^e; the digits
# beyond those are from later work quoted in EPJ D (2009).
REF_BODY = {"2 1P": -2.123843086498101, "2 3P": -2.133164190779283,
            "2p2 3Pe": -0.71050015567833}


def body():
    """Energies in the body frame along R against the laboratory frame, by degree."""
    import time

    from helium_sem import Problem, solve
    from helium_sem.body import BodyProblem

    rows = []
    cases = (("2 1P", 1, 1, -2.2), ("2 3P", -1, 1, -2.2), ("2p2 3Pe", -1, -1, -0.75))
    for p in (4, 5, 6):
        lu = Line((0, 0.2, 1, 3, 7, 12), (p, p, p, p - 1, p - 2))
        lv = Line((0, 0.04, 0.2, 1, 3, 7, 14, 25), (p,) * 6 + (p - 1,))
        for name, exchange, parity, shift in cases:
            row = dict(state=name, p=p)
            t = time.time()
            bp = BodyProblem(lu, lv, exchange=exchange, J=1, parity=parity)
            row["body"] = float(solve(bp, shift=shift).energies[0])
            row["size"] = int(bp.size)
            row["time_body"] = time.time() - t
            if parity > 0:
                t = time.time()
                row["lab"] = float(solve(Problem(lu, lv, exchange=exchange, J=1),
                                         shift=shift).energies[0])
                row["time_lab"] = time.time() - t
                if p == 6:
                    trunc = BodyProblem(lu, lv, exchange=exchange, J=1, K_max=0)
                    row["body_K0"] = float(solve(trunc, shift=shift).energies[0])
            for key in ("body", "lab", "body_K0"):
                if key in row:
                    row[key + "_error"] = row[key] - REF_BODY[name]
            rows.append(row)
            print(row, flush=True)
            save("body_frame", dict(references=REF_BODY, rows=rows))


def truncation():
    """3 1D (1s3d) with the body-frame expansion truncated at |K| <= K_max."""
    from helium_sem import Problem, solve
    from helium_sem.body import BodyProblem

    exact = -2.055620732852246  # Aznabaev, Bekbaev and Korobov (2018)
    p = 5
    lu = Line((0, 0.2, 1, 3, 7, 12), (p, p, p, p - 1, p - 2))
    lv = Line((0, 0.04, 0.2, 1, 3, 7, 14, 25, 40), (p,) * 7 + (p - 1,))
    rows = []
    for K_max in (0, 1, 2):
        e = float(solve(BodyProblem(lu, lv, J=2, K_max=K_max), shift=-2.07).energies[0])
        rows.append(dict(K_max=K_max, energy=e, error=e - exact))
        print(rows[-1], flush=True)
    lab = float(solve(Problem(lu, lv, J=2), shift=-2.07).energies[0])
    save("body_truncation", dict(state="3 1D", reference=exact, p=p, rows=rows,
                                 lab=lab, lab_error=lab - exact))


# 2p^2 3P^e, infinite mass: Chi, Hsiang and Sheng (2006), table 8. Their r2 is our
# r1 (electron-nucleus) and their r1 our r12.
MEAN_2P2 = {"1/r1": 0.41809816667770, "1/r12": 0.2513923553540, "r1": 3.089879033146,
            "r12": 4.676371886388, "r1^2": 11.79098787761, "r12^2": 25.06816973162}


def expectation():
    """<r1>, <r12>, <1/r1>, ... in both frames, graded meshes, by degree."""
    import time

    from helium_sem import Problem, solve
    from helium_sem.body import BodyProblem

    rows = []
    for p in (5, 6, 7):
        meshes = {
            # Graded towards both axes, where the body frame needs it (@sec-rot-implementation).
            1: (Line((0, 0.05, 0.25, 1, 3, 7, 12), (p,) * 4 + (p - 1, p - 2)),
                Line((0, 0.01, 0.05, 0.25, 1, 3, 7, 14, 25), (p,) * 7 + (p - 1,))),
            # 2p^2 is compact and needs full degree out to 10 bohr in u.
            -1: (Line((0, 0.5, 2, 5, 10), (p,) * 4),
                 Line((0, 0.05, 0.25, 1, 3, 7, 14, 25), (p,) * 7)),
        }
        cases = (("2 1P", 1, 1, -2.2), ("2 3P", -1, 1, -2.2), ("2p2 3Pe", -1, -1, -0.75))
        for name, exchange, parity, shift in cases:
            if p == 7 and parity > 0:
                continue  # beyond the memory of a laptop for the P states
            lu, lv = meshes[parity]
            frames = [("body", BodyProblem(lu, lv, exchange=exchange, J=1, parity=parity))]
            if parity > 0:
                frames.append(("lab", Problem(lu, lv, exchange=exchange, J=1)))
            for frame, problem in frames:
                t = time.time()
                state = solve(problem, shift=shift).state(0)
                row = dict(state=name, p=p, frame=frame, size=int(problem.size),
                           energy=float(state.energy),
                           error=float(state.energy) - REF_BODY[name],
                           virial=float(state.virial_ratio()))
                row.update({k: float(v) for k, v in state.mean_values().items()})
                row["time"] = time.time() - t
                rows.append(row)
                print(row, flush=True)
                save("body_expectation", dict(references=REF_BODY, mean_2p2=MEAN_2P2,
                                              rows=rows))


# Length form, infinite mass: Sims, Padhy and Ruiz (2026) for the singlets, the
# extrapolated value of Zhang et al. (2015) for the triplet (@tbl-eigen-oscillator).
REF_F = {"1 1S-2 1P": 0.2761647039, "2 1S-2 1P": 0.3764402880, "2 3S-2 3P": 0.5390864}
ALPHA, AU_TIME = 7.2973525693e-3, 2.4188843265864e-17  # CODATA 2022
BOHR_ANGSTROM = 0.529177210544


def dipole():
    """Body-frame dipole couplings (helium_sem.body.dipole_form) by degree."""
    import time

    from helium_sem import Problem, solve
    from helium_sem.body import BodyProblem, dipole_form, line_strength, oscillator_strength
    from helium_sem.dipole import dipole_form as lab_form
    from helium_sem.dipole import oscillator_strength as lab_strength

    out = dict(references=REF_F, oscillator=[], line_2p2=[])
    for p in (4, 5, 6):
        lu = Line((0, 0.05, 0.25, 1, 3, 7, 12), (p,) * 6)
        lv = Line((0, 0.01, 0.05, 0.25, 1, 3, 7, 14, 25), (p,) * 8)
        t = time.time()
        # Unnatural parity: 2p^2 3P^e -> 1s2p 3P^o, the only state the lab frame lacks.
        up = solve(BodyProblem(lu, lv, J=1, parity=-1, exchange=-1), shift=-0.75).state(0)
        lo = solve(BodyProblem(lu, lv, J=1, exchange=-1), shift=-2.2).state(0)
        K = dipole_form(up.problem, lo.problem)
        Kv = dipole_form(up.problem, lo.problem, "velocity")
        S, dE = line_strength(up, lo, K), up.energy - lo.energy
        row = dict(p=p, size_2p2=int(up.problem.size), size_2P=int(lo.problem.size),
                   error_2p2=up.energy - REF_BODY["2p2 3Pe"],
                   error_2P=lo.energy - REF_BODY["2 3P"], S=S,
                   f=oscillator_strength(up, lo, K),
                   S_velocity=line_strength(up, lo, Kv, "velocity"),
                   f_velocity=oscillator_strength(up, lo, Kv, "velocity"),
                   A=4 / 3 * ALPHA**3 * dE**3 * S / 3 / AU_TIME,
                   wavelength=2 * np.pi / (ALPHA * dE) * BOHR_ANGSTROM)
        row["time"] = time.time() - t
        out["line_2p2"].append(row)
        print(row, flush=True)
        if p == 4:
            continue
        # S -> P in both frames on the same mesh.
        for exchange, shift_S, name in ((1, -2.95, ("1 1S-2 1P", "2 1S-2 1P")),
                                        (-1, -2.2, ("2 3S-2 3P",))):
            t = time.time()
            f = {}
            for frame, P in (("body", BodyProblem), ("lab", Problem)):
                s_ = solve(P(lu, lv, J=0, exchange=exchange), k=len(name), shift=shift_S)
                p_ = solve(P(lu, lv, J=1, exchange=exchange), shift=-2.2)
                if frame == "body":
                    K = dipole_form(p_.problem, s_.problem)
                    Kv = dipole_form(p_.problem, s_.problem, "velocity")
                    f[frame] = [oscillator_strength(p_.state(0), s_.state(i), K)
                                for i in range(len(name))]
                    f["velocity"] = [oscillator_strength(p_.state(0), s_.state(i), Kv, "velocity")
                                     for i in range(len(name))]
                else:
                    K = lab_form(p_.problem, s_.problem)
                    f[frame] = [lab_strength(p_.state(0), s_.state(i), K)
                                for i in range(len(name))]
            for i, key in enumerate(name):
                row = dict(p=p, transition=key, body=f["body"][i], lab=f["lab"][i],
                           body_velocity=f["velocity"][i],
                           reference=REF_F[key], time=time.time() - t)
                out["oscillator"].append(row)
                print(row, flush=True)
        save("body_dipole", out)


STAGES = dict(check=check, weights=weights, body=body, truncation=truncation,
              expectation=expectation, dipole=dipole)

if __name__ == "__main__":
    for name in sys.argv[1:] or list(STAGES):
        STAGES[name]()
