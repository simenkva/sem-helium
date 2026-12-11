"""Checks of the rotation conventions and of the body-frame components (@sec-rotations)."""

import numpy as np
import pytest
from scipy.special import sph_harm_y
from sympy.physics.quantum.cg import CG

from helium_sem.rotations import (
    body_frame,
    euler_zyz,
    harmonic_body_components,
    rotation_zyz,
    stretched_cg,
    wigner_D,
    wigner_d,
)

rng = np.random.default_rng(7)


def Y(l, m, x):
    r = np.linalg.norm(x)
    return sph_harm_y(l, m, np.arccos(x[2] / r), np.arctan2(x[1], x[0]))


def test_wigner_convention():
    """Y_lm(Q x) = sum_k conj(D^l_mk(Q)) Y_lk(x) for Q = Rz(alpha) Ry(beta) Rz(gamma)."""
    al, be, ga = 0.7, 1.1, -2.3
    Q = rotation_zyz(al, be, ga)
    x = rng.normal(size=3)
    for l in range(4):
        for m in range(-l, l + 1):
            rhs = sum(np.conj(wigner_D(l, m, k, al, be, ga)) * Y(l, k, x) for k in range(-l, l + 1))
            assert abs(Y(l, m, Q @ x) - rhs) < 1e-13
    for J in range(5):
        for K in range(-J, J + 1):
            assert wigner_d(J, -K, K, np.pi) == pytest.approx((-1) ** (J + K), abs=1e-14)


def test_euler_round_trip():
    Q = rotation_zyz(0.3, 2.0, -1.2)
    assert np.allclose(rotation_zyz(*euler_zyz(Q)), Q, atol=1e-14)


def test_stretched_clebsch_gordan():
    for j1, j2 in ((1, 1), (2, 1), (3, 2)):
        for m1 in range(-j1, j1 + 1):
            for m2 in range(-j2, j2 + 1):
                exact = float(CG(j1, m1, j2, m2, j1 + j2, m1 + m2).doit())
                assert stretched_cg(j1, m1, j2, m2) == pytest.approx(exact, abs=1e-14)


@pytest.mark.parametrize("axis", ["R", "r"])
@pytest.mark.parametrize("J", [1, 2, 3])
def test_harmonic_body_components(J, axis):
    """sum_K conj(D^J_JK) Phi_K reproduces R_+^(J-l) r_+^l (@eq-rot-map)."""
    for _ in range(3):
        Rv, rv = rng.normal(size=3), rng.normal(size=3)
        a, b = (Rv, rv) if axis == "R" else (rv, Rv)
        frame, theta = body_frame(a, b)
        angles = euler_zyz(frame)
        for l in range(J + 1):
            lab = (Rv[0] + 1j * Rv[1]) ** (J - l) * (rv[0] + 1j * rv[1]) ** l
            comps = harmonic_body_components(
                J, l, np.linalg.norm(Rv), np.linalg.norm(rv), theta, axis
            )
            body = sum(np.conj(wigner_D(J, J, K, *angles)) * v for K, v in comps.items())
            assert abs(lab - body) < 1e-12 * max(1.0, abs(lab))
            # Natural parity: Phi_-K = (-1)^K Phi_K.
            for K, v in comps.items():
                assert abs(comps.get(-K, 0.0) - (-1) ** K * v) < 1e-12 * max(1.0, abs(v))
