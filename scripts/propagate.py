"""Time propagation (@sec-laser-propagation): stiffness and a weak-field test.

Stages:
    stiffness  largest eigenvalue of M^-1 A with the nodal mass, J = 0, 1, 2, in the
               laboratory and body frames; writes figures/data/propagation_stiffness.json
    weak       a weak 5-cycle pulse resonant with 1 1S -> 2 1P, Crank-Nicolson in both
               gauges and three time steps, against first-order perturbation theory;
               writes figures/data/propagation_weak.json

Usage: python scripts/propagate.py [stage ...]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from helium_sem import BodyProblem, Line, Problem  # noqa: E402
from helium_sem.body import dipole_form  # noqa: E402
from helium_sem.propagation import CrankNicolson, LaserProblem, Pulse, kappa  # noqa: E402

DATA = ROOT / "figures" / "data"


def save(name, obj):
    (DATA / f"{name}.json").write_text(json.dumps(obj, indent=1))
    print("wrote", name, flush=True)


def mesh(p):
    """The small test mesh of the body-frame tests, degree p."""
    return (Line((0, 0.2, 1, 3, 8), (p,) * 4),
            Line((0, 0.04, 0.2, 1, 3, 7, 14, 25), (p,) * 7))


def largest(problem, diagonal):
    s = 1 / np.sqrt(diagonal)
    n = problem.size
    op = LinearOperator((n, n), matvec=lambda x: s * (problem.A @ (s * x)), dtype=float)
    return float(eigsh(op, k=1, which="LA", tol=1e-6, return_eigenvectors=False)[0])


def stiffness():
    rows = []
    for p in (3, 4):
        lu, lv = mesh(p)
        for J in (0, 1, 2):
            lab = Problem(lu, lv, J=J, nodal_mass=True)
            lab_diagonal = sum(np.kron(np.diag(U), np.diag(X)) for U, X in lab.M.terms)
            body = BodyProblem(lu, lv, J=J, nodal_mass=True)
            rows.append(dict(p=p, J=J, size=int(body.size), lab=largest(lab, lab_diagonal),
                             body=largest(body, body.mass_diagonal())))
            print(rows[-1], flush=True)
    save("propagation_stiffness", rows)


def weak():
    lu, lv = mesh(3)
    rows = []
    for gauge in ("length", "velocity"):
        lp = LaserProblem(lu, lv, J_max=1, gauge=gauge)
        c0, E0 = lp.ground_state(shift=-2.95)
        EP, VP = lp.eigenstates(1, k=2, shift=-2.2)
        omega = EP[0] - E0
        pulse = Pulse(A0=1e-3 / omega, omega=omega, T=40.0)
        K = dipole_form(lp.blocks[1], lp.blocks[0], gauge)
        first = []
        for n in range(2):
            X = VP[lp.offsets[1]:, n].real @ (K @ c0[: lp.offsets[1]].real)
            if gauge == "velocity":
                X *= -lp.system.inv_mu_r / (EP[n] - E0)
            first.append(kappa(lp.system) ** 2 * X**2 / 3
                         * abs(pulse.spectrum(EP[n] - E0)) ** 2)
        for dt in (0.04, 0.02, 0.01):
            t = time.time()
            cn = CrankNicolson(lp, dt)
            c, _ = cn.run(c0, pulse, pulse.T)
            populations = [float(abs(np.vdot(VP[:, n], lp.M(c))) ** 2) for n in range(2)]
            rows.append(dict(gauge=gauge, dt=dt, size=lp.size, E0=float(E0),
                             EP=EP.tolist(), omega=float(omega), E_peak=1e-3, T=pulse.T,
                             norm_error=float(np.vdot(c, lp.M(c)).real - 1),
                             populations=populations, first_order=[float(f) for f in first],
                             gmres_mean=float(np.mean(cn.iterations)),
                             gmres_max=int(max(cn.iterations)), seconds=time.time() - t))
            print(rows[-1], flush=True)
            save("propagation_weak", rows)


STAGES = dict(stiffness=stiffness, weak=weak)

if __name__ == "__main__":
    for name in sys.argv[1:] or list(STAGES):
        STAGES[name]()
