"""Checks of the helium package on small grids (a few seconds in total)."""

import numpy as np
import pytest
from numpy.polynomial.polynomial import polyval3d

from helium_sem import HELIUM, HELIUM4, HYDRIDE, Line, Problem, System, solve
from helium_sem import hylleraas as hy
from helium_sem.dipole import dipole_form, oscillator_strength
from helium_sem.hartree_fock import HartreeFock
from helium_sem.operators import weight_and_potential, weighted_metric
from helium_sem.state import fock_log_coefficient

E_1S = -2.903724377034119598


def small(p=6):
    return Line((0, 1, 3, 8), (p,) * 3), Line((0, 0.25, 1, 3, 7, 14), (p,) * 5)


def test_flux_vanishes_on_faces():
    rng = np.random.default_rng(0)
    for system in (HELIUM, HELIUM4, System(1.0, 1.0)):
        C = weighted_metric(system)
        for face in range(3):
            q = rng.random((3, 7)) * 4
            q[face] = 0
            for j in range(3):
                assert np.allclose(polyval3d(*q, C[face, j]), 0, atol=1e-13)


def test_polynomial_degrees():
    W, P = weight_and_potential(2.0)
    assert W.shape == (3, 3, 3) and P.shape == (3, 3, 3)
    assert weighted_metric(HELIUM).shape == (3, 3, 3, 3, 3)


def test_ground_state_upper_bound_and_accuracy():
    lu, lv = small(6)
    sol = solve(Problem(lu, lv), shift=-2.95)
    assert E_1S < sol.energies[0] < E_1S + 1e-5


def test_extra_quadrature_changes_nothing():
    lu, lv = small(4)
    e0 = solve(Problem(lu, lv), shift=-2.95).energies[0]
    e1 = solve(Problem(lu, lv, extra_quadrature=2), shift=-2.95).energies[0]
    assert abs(e0 - e1) < 1e-12


def test_finite_mass_shift():
    lu, lv = small(6)
    e_inf = solve(Problem(lu, lv), shift=-2.95).energies[0]
    e_4 = solve(Problem(lu, lv, system=HELIUM4), shift=-2.95).energies[0]
    # Korobov and Yelkhovsky minus the clamped value: 4.198193e-4
    assert abs((e_4 - e_inf) - 4.198193e-4) < 2e-7


def test_shift_above_ground_state_is_detected():
    lu, lv = small(4)
    with pytest.raises(ValueError):
        solve(Problem(lu, lv), shift=-2.5)


def test_virial_and_cusps():
    lu, lv = small(7)
    state = solve(Problem(lu, lv), shift=-2.95).state(0)
    assert abs(state.virial_ratio() - 2) < 1e-4
    assert abs(state.cusp_eN(np.array([1.0]))[0] + 2) < 0.05
    assert abs(state.cusp_ee(np.array([0.5]))[0] - 0.5) < 0.05


def test_oscillator_strength():
    lu = Line((0, 1, 3, 8), (6, 6, 5))
    lv = Line((0, 0.5, 2, 5, 10, 18, 30), (6, 6, 6, 6, 6, 6))
    s = solve(Problem(lu, lv), shift=-2.95).state(0)
    p = solve(Problem(lu, lv, J=1), shift=-2.15).state(0)
    assert abs(oscillator_strength(p, s) - 0.27616) < 5e-3
    # The velocity gauge: <P|r|S> = -<P|grad_r|S> / (mu_r dE) for eigenstates.
    assert abs(oscillator_strength(p, s, gauge="velocity") - 0.27616) < 5e-3


def test_velocity_form_is_integrated_exactly():
    """The velocity integrand is polynomial: more quadrature points change nothing."""
    lu, lv = Line((0, 1, 3, 8), (4,) * 3), Line((0, 0.25, 1, 3, 7, 14), (4,) * 5)
    rng = np.random.default_rng(5)
    forms = []
    for extra in (0, 2):
        P = Problem(lu, lv, J=1, extra_quadrature=extra)
        S = Problem(lu, lv, J=0, extra_quadrature=extra)
        forms.append(dipole_form(P, S, "velocity"))
    x, y = rng.normal(size=P.size), rng.normal(size=S.size)
    a, b = (x @ (K @ y) for K in forms)
    assert a == pytest.approx(b, rel=1e-12)


def test_hartree_fock():
    hf = HartreeFock(Line((0, 0.5, 2, 6, 15, 30), (12,) * 5))
    assert abs(hf.solve() + 2.8616799956) < 1e-9


def test_hylleraas_three_terms():
    e, k = hy.optimize(hy.THREE_TERMS)
    assert abs(e + 2.902432) < 1e-6
    assert hy.optimize(hy.THREE_TERMS, HYDRIDE, (0.5, 3.0))[0] < -0.5


def test_fock_coefficient():
    for Z in (1.0, 2.0, 3.0):
        c = fock_log_coefficient(System(Z))
        assert abs(-2 * c + 2 * (np.pi - 2) * Z / (3 * np.pi)) < 1e-10
