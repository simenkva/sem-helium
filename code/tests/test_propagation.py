"""Checks of the Crank-Nicolson propagation (helium_sem.propagation, @sec-laser)."""

import numpy as np
import pytest

from helium_sem import Line
from helium_sem.body import BodyProblem, dipole_form
from helium_sem.propagation import CrankNicolson, LaserProblem, Pulse, kappa
from helium_sem.solver import BlockLU


def tiny():
    return (Line((0, 0.2, 1, 3, 8), (3,) * 4),
            Line((0, 0.04, 0.2, 1, 3, 7, 14, 25), (3,) * 7))


def test_block_lu_complex_shift():
    lu, lv = tiny()
    problem = BodyProblem(lu, lv, J=2)
    a, b = 0.025j, 1.0
    rng = np.random.default_rng(0)
    rhs = rng.normal(size=problem.size) + 1j * rng.normal(size=problem.size)
    x = BlockLU(problem, a, b).solve(rhs)
    residual = a * (problem.A @ x) + b * (problem.M @ x) - rhs
    assert np.linalg.norm(residual) < 1e-8 * np.linalg.norm(rhs)


def test_field_free_step_is_the_cayley_transform():
    """Without field an eigenstate only acquires (1 - i dt E/2) / (1 + i dt E/2)."""
    lu, lv = tiny()
    lp = LaserProblem(lu, lv, J_max=1)
    c0, E = lp.ground_state(shift=-2.95)
    dt = 0.1
    c1 = CrankNicolson(lp, dt).step(c0, 0.0, Pulse(0.0, 1.0, 1.0))
    phase = (1 - 0.5j * dt * E) / (1 + 0.5j * dt * E)
    assert np.linalg.norm(c1 - phase * c0) < 1e-9 * np.linalg.norm(c0)


@pytest.mark.parametrize("gauge", ["length", "velocity"])
def test_weak_pulse_against_first_order(gauge):
    """A weak pulse near 1 1S -> 2 1P: population of 2 1P from first-order theory,
    with the same discrete states and the matrix element of the same gauge."""
    lu, lv = tiny()
    lp = LaserProblem(lu, lv, J_max=1, gauge=gauge)
    c0, E0 = lp.ground_state(shift=-2.95)
    EP, VP = lp.eigenstates(1, k=1, shift=-2.2)
    omega = EP[0] - E0
    pulse = Pulse(A0=1e-3 / omega, omega=omega, T=12.0)
    c, _ = CrankNicolson(lp, 0.04).run(c0, pulse, pulse.T)
    assert np.vdot(c, lp.M(c)).real == pytest.approx(1, abs=1e-9)
    population = abs(np.vdot(VP[:, 0], lp.M(c))) ** 2
    K = dipole_form(lp.blocks[1], lp.blocks[0], gauge)
    X = VP[lp.offsets[1]:, 0].real @ (K @ c0[: lp.offsets[1]].real)
    if gauge == "velocity":
        X *= -lp.system.inv_mu_r / omega  # <f|r|i> = -<f|grad_r|i> / (mu_r dE)
    first_order = kappa(lp.system) ** 2 * X**2 / 3 * abs(pulse.spectrum(omega)) ** 2
    assert population == pytest.approx(first_order, rel=2e-2)
