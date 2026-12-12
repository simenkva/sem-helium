"""Lattice densities of helium_sem.density against the exact quadrature of State."""

import numpy as np

from helium_sem import BodyProblem, Line
from helium_sem.density import densities
from helium_sem.propagation import LaserProblem
from helium_sem.solver import solve
from helium_sem.state import State


def lines():
    return Line((0, 0.2, 1, 3), (4,) * 3), Line((0, 0.04, 0.2, 1, 3, 7), (4,) * 5)


def test_ground_state_densities_against_quadrature():
    """J = 0: D(r), I(s) and the norm to second order in the spacing."""
    lu, lv = lines()
    p = BodyProblem(lu, lv, J=0)
    sol = solve(p, shift=-2.95)
    state = State(p, sol.vectors[:, 0], sol.energies[0])
    errors = []
    for h in (0.05, 0.025):
        d = densities([p], sol.vectors[:, 0], spacing=h)
        r, s = d["r"], d["s"]
        k = [np.argmin(abs(r - x)) for x in (0.5, 1.0, 2.0)]
        exact = state.radial_density(r[k])
        assert np.allclose(d["radial"][0][k], exact, rtol=4 * h**2 * 4)
        ks = [np.argmin(abs(s - x)) for x in (0.5, 1.0, 2.0)]
        assert np.allclose(d["intracule"][0][ks], state.intracule(s[ks]), rtol=0.03 * (h / 0.05) ** 2)
        errors.append(abs(d["norm"][0] - 1))
        # rho(r1, r2) is symmetric for a singlet, and its regions add up to the norm.
        assert np.allclose(d["rho12"][0], d["rho12"][0].T, atol=1e-12 * d["rho12"][0].max())
        assert np.isclose(d["regions"][0].sum(), d["norm"][0])
    assert errors[1] < 1e-3 and errors[1] < errors[0] / 3  # second order


def test_populations_of_a_state_over_several_J():
    """Each J integrates to its population c_J^H M_J c_J."""
    lu, lv = lines()
    lp = LaserProblem(lu, lv, J_max=1)
    g, _ = lp.ground_state(shift=-2.95)
    _, e = lp.eigenstates(1, k=1, shift=-2.1)
    c = (g + 1j * e[:, 0]) / np.sqrt(2)
    pops = [np.vdot(lp.part(c, J), lp.blocks[J].M @ lp.part(c, J)).real for J in range(2)]
    d = densities(lp.blocks, c, spacing=0.025, radius=3.0)
    assert np.allclose(d["norm"], pops, rtol=1e-3)
    # The excited 1P state reaches farther: more of it lies beyond 3 bohr.
    assert d["regions"][1][1] / pops[1] > d["regions"][0][1] / pops[0]
