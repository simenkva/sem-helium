"""Checks of the body-frame discretization along R (helium_sem.body, @sec-rotations)."""

import numpy as np
import pytest

from helium_sem import Line, Problem, solve
from helium_sem.body import BodyProblem, body_components

E_2P1 = -2.123843086498101
E_2P3 = -2.133164190779283
E_PP3 = -0.71050015567833  # 2p^2 3P^e


def small(p=4):
    return (Line((0, 0.2, 1, 3, 8), (p,) * 4),
            Line((0, 0.04, 0.2, 1, 3, 7, 14, 25), (p,) * 7))


def test_s_states_agree_with_the_laboratory_frame():
    """At J = 0 only K = 0 remains and the two discretizations coincide."""
    lu, lv = small()
    body = solve(BodyProblem(lu, lv, J=0), shift=-2.95).energies[0]
    lab = solve(Problem(lu, lv, J=0), shift=-2.95).energies[0]
    assert body == pytest.approx(lab, abs=1e-11)


def test_symmetric_and_converged_quadrature():
    lu, lv = small()
    a, b = BodyProblem(lu, lv, J=2), BodyProblem(lu, lv, J=2, points=30)
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=a.size), rng.normal(size=a.size)
    scale = abs(x @ (a.A @ y))
    assert abs(x @ (a.A @ y) - y @ (a.A @ x)) < 1e-12 * scale
    assert abs(x @ (a.M @ y) - y @ (a.M @ x)) < 1e-12 * abs(x @ (a.M @ y))
    assert abs(x @ (a.A @ y) - x @ (b.A @ y)) < 1e-11 * scale


@pytest.mark.parametrize("exchange, exact", [(1, E_2P1), (-1, E_2P3)])
def test_p_states(exchange, exact):
    lu, lv = small()
    body = solve(BodyProblem(lu, lv, exchange=exchange, J=1), shift=-2.2).energies[0]
    assert exact < body < exact + 1e-3


def test_unnatural_parity_2p2():
    """2p^2 3P^e, the lowest state with unnatural parity: one component, K = 1."""
    lu, lv = small()
    problem = BodyProblem(lu, lv, exchange=-1, J=1, parity=-1)
    assert problem.channels == (1,)
    result = solve(problem, shift=-0.75)
    assert E_PP3 < result.energies[0] < E_PP3 + 1e-3
    # Phi_1 = h chi_1 vanishes on the faces of the octant.
    phi = body_components(result.state(0), 0.0, 1.0, 2.0)
    assert abs(phi[1]) < 1e-14


def test_truncation_in_K_is_variational():
    lu, lv = small()
    full = solve(BodyProblem(lu, lv, J=1), shift=-2.2).energies[0]
    k0 = solve(BodyProblem(lu, lv, J=1, K_max=0), shift=-2.2).energies[0]
    assert full < k0


# 2p^2 3P^e for infinite mass, Chi, Hsiang and Sheng (2006), table 8.
MEAN_PP3 = {"1/r1": 0.41809816667770, "1/r12": 0.2513923553540, "r1": 3.089879033146,
            "r12": 4.676371886388, "r1^2": 11.79098787761, "r12^2": 25.06816973162}


def test_expectation_values_agree_with_the_laboratory_frame_at_J0():
    lu, lv = small()
    body = solve(BodyProblem(lu, lv, J=0), shift=-2.95).state(0)
    lab = solve(Problem(lu, lv, J=0), shift=-2.95).state(0)
    mb, ml = body.mean_values(), lab.mean_values()
    for key in ml:
        assert mb[key] == pytest.approx(ml[key], rel=1e-12)
    assert body.virial_ratio() == pytest.approx(lab.virial_ratio(), rel=1e-12)


def test_expectation_values_2p2():
    """Mean values of the unnatural-parity state against the literature."""
    lu, lv = small()
    state = solve(BodyProblem(lu, lv, exchange=-1, J=1, parity=-1), shift=-0.75).state(0)
    values = state.mean_values()
    for key, exact in MEAN_PP3.items():
        assert values[key] == pytest.approx(exact, rel=2e-3)
    assert state.virial_ratio() == pytest.approx(2, abs=1e-3)
