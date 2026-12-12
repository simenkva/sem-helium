"""Checks of the body-frame discretization along R (helium_sem.body, @sec-rotations)."""

import numpy as np
import pytest

from helium_sem import Line, Problem, solve
from helium_sem.body import (
    BodyProblem,
    body_components,
    dipole_form,
    line_strength,
    oscillator_strength,
)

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


@pytest.mark.parametrize("final, initial", [((2, 1), (1, 1)), ((1, -1), (1, 1)),
                                            ((2, -1), (2, 1)), ((3, -1), (2, -1))])
def test_line_strength_is_symmetric(final, initial):
    """(2J+1) X^2 does not depend on which state is called initial."""
    lu = Line((0, 0.2, 1, 3, 8), (3,) * 4)
    lv = Line((0, 0.04, 0.2, 1, 3, 7, 14, 25), (3,) * 7)
    (Jf, pf), (Ji, pi) = final, initial
    f = BodyProblem(lu, lv, J=Jf, parity=pf, exchange=-1)
    i = BodyProblem(lu, lv, J=Ji, parity=pi, exchange=-1)
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=f.size), rng.normal(size=i.size)
    forward = (2 * Ji + 1) * (x @ (dipole_form(f, i) @ y)) ** 2
    backward = (2 * Jf + 1) * (y @ (dipole_form(i, f) @ x)) ** 2
    assert forward == pytest.approx(backward, rel=1e-12)


def test_dipole_selection_rules():
    lu, lv = small(3)
    assert dipole_form(BodyProblem(lu, lv, J=2), BodyProblem(lu, lv, J=0)) is None  # parity
    assert dipole_form(BodyProblem(lu, lv, J=1), BodyProblem(lu, lv, J=0, exchange=-1)) is None


def test_oscillator_strength_1S_2P():
    """The body frame reproduces 1 1S -> 2 1P (Sims et al. 2026), as the laboratory frame does."""
    lu, lv = small()
    s = solve(BodyProblem(lu, lv, J=0), shift=-2.95).state(0)
    p = solve(BodyProblem(lu, lv, J=1), shift=-2.2).state(0)
    assert abs(oscillator_strength(p, s) - 0.2761647039) < 5e-3


def test_line_2p2_to_2P():
    """2p^2 3P^e -> 1s2p 3P^o against the converged value of scripts/rotations.py."""
    lu, lv = small()
    up = solve(BodyProblem(lu, lv, J=1, parity=-1, exchange=-1), shift=-0.75).state(0)
    lo = solve(BodyProblem(lu, lv, J=1, exchange=-1), shift=-2.2).state(0)
    assert line_strength(up, lo) == pytest.approx(0.570874, rel=1e-3)
    assert line_strength(lo, up) == pytest.approx(line_strength(up, lo), rel=1e-12)


@pytest.mark.parametrize("final, initial", [((1, 1), (0, 1)), ((2, 1), (1, 1)),
                                            ((1, -1), (1, 1)), ((3, -1), (2, -1))])
def test_velocity_form_is_antihermitian(final, initial):
    """grad_r is anti-Hermitian: the magnitudes of the two orders agree, with the
    opposite relative sign to the Hermitian length form."""
    lu = Line((0, 0.2, 1, 3, 8), (3,) * 4)
    lv = Line((0, 0.04, 0.2, 1, 3, 7, 14, 25), (3,) * 7)
    (Jf, pf), (Ji, pi) = final, initial
    f = BodyProblem(lu, lv, J=Jf, parity=pf, exchange=1)
    i = BodyProblem(lu, lv, J=Ji, parity=pi, exchange=1)
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=f.size), rng.normal(size=i.size)
    out = {}
    for gauge in ("length", "velocity"):
        forward = np.sqrt(2 * Ji + 1) * (x @ (dipole_form(f, i, gauge) @ y))
        backward = np.sqrt(2 * Jf + 1) * (y @ (dipole_form(i, f, gauge) @ x))
        assert abs(forward) == pytest.approx(abs(backward), rel=1e-12)
        out[gauge] = np.sign(forward * backward)
    assert out["length"] == -out["velocity"]


def test_velocity_gauge():
    """Length and velocity forms agree as the states converge."""
    lu, lv = small()
    s = solve(BodyProblem(lu, lv, J=0), shift=-2.95).state(0)
    p = solve(BodyProblem(lu, lv, J=1), shift=-2.2).state(0)
    assert abs(oscillator_strength(p, s, gauge="velocity") - 0.2761647039) < 1e-2
    up = solve(BodyProblem(lu, lv, J=1, parity=-1, exchange=-1), shift=-0.75).state(0)
    lo = solve(BodyProblem(lu, lv, J=1, exchange=-1), shift=-2.2).state(0)
    assert line_strength(up, lo, gauge="velocity") == pytest.approx(0.570874, rel=3e-3)
    # The velocity line strength, too, is symmetric in the two states.
    assert line_strength(lo, up, gauge="velocity") == pytest.approx(
        line_strength(up, lo, gauge="velocity"), rel=1e-12)


def test_nodal_mass():
    """Diagonal M: equal to the laboratory nodal mass at J = 0, positive for every K."""
    lu, lv = small()
    body = BodyProblem(lu, lv, J=0, nodal_mass=True)
    lab = Problem(lu, lv, J=0, nodal_mass=True)
    lab_diagonal = sum(np.kron(np.diag(U), X.diagonal()) for U, X in lab.M.terms)
    assert np.abs(body.mass_diagonal() - lab_diagonal).max() < 1e-14 * lab_diagonal.max()
    for J, parity in ((2, 1), (1, -1)):
        p = BodyProblem(lu, lv, J=J, parity=parity, exchange=-1, nodal_mass=True)
        for U, X in p.M.terms:
            X = X.toarray() if hasattr(X, "toarray") else X
            assert not np.any(X - np.diag(np.diag(X)))
        assert p.mass_diagonal().min() > 0
    # Underintegrating the mass moves the energy by much less than the mesh error.
    e = solve(BodyProblem(lu, lv, exchange=-1, J=1, nodal_mass=True), shift=-2.2).energies[0]
    assert abs(e - E_2P3) < 1e-3
