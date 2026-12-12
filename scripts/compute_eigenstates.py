"""Calculations behind chapters eigenstates.qmd, wavefunctions.qmd and hylleraas.qmd.

    python scripts/compute_eigenstates.py                 # all stages
    python scripts/compute_eigenstates.py convergence     # one or more stages

Stages and their outputs in figures/data/:

    convergence  ground-state energy against the degree, ungraded and graded meshes
    corner       Fock residual along a ray, energies and stiffness for 0-3 grading levels
    spectrum     excited S and P states, oscillator strengths, H-, Li+, Ps-
    properties   the most accurate ground state (clamped and 4He), expectation values,
                 cusps, densities, Hartree-Fock reference; stores states for figures
    hylleraas    Hylleraas-type expansions recomputed with the weak form
    oscillator   oscillator strengths on refined meshes, length and velocity gauges

The largest runs need about 16 GB of memory and a few minutes each.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from helium_sem import (  # noqa: E402
    HELIUM, HELIUM4, HYDRIDE, LITHIUM_ION, POSITRONIUM_ION, Line, Problem, solve,
)
from helium_sem import hylleraas as hy  # noqa: E402
from helium_sem.dipole import dipole_form, oscillator_strength  # noqa: E402
from helium_sem.hartree_fock import HartreeFock  # noqa: E402
from helium_sem.state import fock_log_coefficient, intracule_density  # noqa: E402
from helium_sem.storage import pack  # noqa: E402

DATA = ROOT / "figures" / "data"
DATA.mkdir(parents=True, exist_ok=True)

# Reference energies, clamped nucleus: Schwartz (2006) for the ground state, Aznabaev, Bekbaev
# and Korobov, PRA 98, 012510 (2018) for the excited states.
E_1S = -2.903724377034119598311
REF_S1 = [E_1S, -2.145974046054417415805, -2.061271989740908650, -2.033586717030725]
REF_S3 = [-2.175229378236791305739, -2.068689067472457192, -2.036512083098236]
REF_P1 = [-2.123843086498101, -2.055146362091943]
REF_P3 = [-2.133164190779283, -2.058081084274275]
REF_4HE = -2.90330455772794023  # Korobov and Yelkhovsky (2001), M = 7294.299508
REF_HMINUS = -0.527751016544377196  # Nakashima and Nakatsuji (2007)
REF_LIPLUS = -7.279913412669306  # Nakashima and Nakatsuji (2007)
REF_PSMINUS = -0.262005070232980107  # Frolov (2007)
# Oscillator strengths, length form: Sims, Padhy and Ruiz, Atoms 14, 80 (2026) for the
# singlets; extrapolated value of Zhang et al., PRA 92, 012515 (2015) for the triplet.
REF_F = {"1S-2P": 0.2761647039, "1S-3P": 0.0734348964, "2S-2P": 0.3764402880,
         "2S-3P": 0.1513416658, "2T-2P": 0.5390864}


def line(edges, degrees):
    return Line(tuple(float(e) for e in edges), tuple(int(p) for p in degrees))


def graded(outer, p, levels, sigma=0.2, h=1.0, drop=2, p_min=3):
    """Edges 0, h sigma^L, ..., h sigma, then ``outer`` (which starts at h)."""
    small = [h * sigma**k for k in range(levels, 0, -1)]
    edges = [0.0] + small + list(outer)
    degrees = [max(p_min, p - drop * (levels - i)) for i in range(levels)]
    degrees += [p] * (len(outer))
    return line(edges, degrees)


def run(problem, k=1, shift=None):
    t = time.time()
    sol = solve(problem, k=k, shift=shift)
    return sol, time.time() - t


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save(name, payload):
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=1, default=_plain))
    print(f"wrote {name}.json", flush=True)


def log(*args):
    print(*args, flush=True)


# -- stages -------------------------------------------------------------------


def convergence():
    rows = []
    meshes = {
        "ungraded": lambda p: (line((0, 1, 3, 8), (p,) * 3), line((0, 1, 3, 7, 14), (p,) * 4)),
        "graded1": lambda p: (graded((1, 3, 8), p, 1), graded((1, 3, 7, 14), p, 1)),
        "graded2": lambda p: (graded((1, 3, 8), p, 2), graded((1, 3, 7, 14), p, 2)),
    }
    degrees = {"ungraded": range(4, 14), "graded1": range(4, 13), "graded2": range(4, 12)}
    for name, make in meshes.items():
        for p in degrees[name]:
            lu, lv = make(p)
            problem = Problem(lu, lv)
            sol, dt = run(problem, shift=-2.95)
            row = dict(mesh=name, p=p, size=problem.size, energy=sol.energies[0],
                       error=sol.energies[0] - E_1S, seconds=dt)
            log(row)
            rows.append(row)
            save("convergence", rows)


def nodal_diagonal(problem):
    return sum(np.kron(np.diag(U), X.diagonal()) for U, X in problem.M.terms)


def largest_eigenvalue(problem):
    """Largest eigenvalue of M^-1 A with the nodal (diagonal) mass matrix."""
    d = nodal_diagonal(problem)
    s = 1 / np.sqrt(d)
    n = problem.size
    op = LinearOperator((n, n), matvec=lambda x: s * (problem.A @ (s * x)), dtype=float)
    return eigsh(op, k=1, which="LA", tol=1e-6, return_eigenvectors=False)[0]


def corner():
    rows, curves = [], {}
    t = np.geomspace(1e-4, 0.6, 80)
    for levels in range(4):
        lu = graded((1, 3, 8), 8, levels)
        lv = graded((1, 3, 7, 14), 8, levels)
        problem = Problem(lu, lv)
        sol, dt = run(problem, shift=-2.95)
        state = sol.state(0)
        rho, res, h = state.fock_residual(t, ray=(0.0, 1.0, 1.0))
        nodal = Problem(lu, lv, nodal_mass=True)
        nodal_sol, _ = run(nodal, shift=-2.95)
        lam = largest_eigenvalue(nodal)
        row = dict(levels=levels, size=problem.size, energy=sol.energies[0],
                   error=sol.energies[0] - E_1S, nodal_energy=nodal_sol.energies[0],
                   nodal_error=nodal_sol.energies[0] - E_1S, lambda_max=lam, seconds=dt,
                   smallest=min(np.diff(lu.edges)))
        log(row)
        rows.append(row)
        curves[str(levels)] = dict(rho=rho.tolist(), residual=res.tolist(), h=float(h[0]))
        save("corner", dict(rows=rows, curves=curves, c_log=fock_log_coefficient(HELIUM)))


def spectrum():
    out = {}
    # Excited S states on a long mesh.
    lu = line((0, 1, 3, 8, 14), (10, 10, 10, 8))
    lv = line((0, 0.5, 2, 5, 10, 18, 30, 45, 64), (6, 8, 8, 8, 8, 8, 8, 8))
    states = {}
    for label, ex, shift, ref in (("singlet_S", 1, -2.95, REF_S1), ("triplet_S", -1, -2.2, REF_S3)):
        problem = Problem(lu, lv, exchange=ex)
        sol, dt = run(problem, k=len(ref), shift=shift)
        out[label] = dict(size=problem.size, energies=sol.energies.tolist(), reference=ref,
                          errors=(sol.energies - ref).tolist(), seconds=dt,
                          residuals=sol.residuals.tolist())
        log(label, out[label])
        states[label] = sol
        save("spectrum", out)
    np.savez_compressed(DATA / "excited_states.npz",
                        **pack(states["singlet_S"].state(1), "s2"),
                        **pack(states["singlet_S"].state(2), "s3"),
                        **pack(states["triplet_S"].state(0), "t2"),
                        **pack(states["triplet_S"].state(1), "t3"))

    # P states and oscillator strengths on a common mesh.
    lu = line((0, 1, 3, 7, 12), (7, 7, 6, 4))
    lv = line((0, 0.5, 2, 5, 10, 18, 30, 48), (6, 8, 8, 8, 8, 8, 8))
    sols = {}
    for label, ex, J, k, shift in (("S1", 1, 0, 2, -2.95), ("S3", -1, 0, 1, -2.2),
                                   ("P1", 1, 1, 2, -2.15), ("P3", -1, 1, 2, -2.15)):
        problem = Problem(lu, lv, exchange=ex, J=J)
        sol, dt = run(problem, k=k, shift=shift)
        sols[label] = sol
        ref = {"S1": REF_S1, "S3": REF_S3, "P1": REF_P1, "P3": REF_P3}[label][:k]
        out[f"pmesh_{label}"] = dict(size=problem.size, energies=sol.energies.tolist(),
                                     reference=ref, errors=(sol.energies - ref).tolist(),
                                     seconds=dt)
        log(label, out[f"pmesh_{label}"])
    K1 = dipole_form(sols["P1"].problem, sols["S1"].problem)
    K3 = dipole_form(sols["P3"].problem, sols["S3"].problem)
    f = {
        "1S-2P": oscillator_strength(sols["P1"].state(0), sols["S1"].state(0), K1),
        "1S-3P": oscillator_strength(sols["P1"].state(1), sols["S1"].state(0), K1),
        "2S-2P": oscillator_strength(sols["P1"].state(0), sols["S1"].state(1), K1),
        "2S-3P": oscillator_strength(sols["P1"].state(1), sols["S1"].state(1), K1),
        "2T-2P": oscillator_strength(sols["P3"].state(0), sols["S3"].state(0), K3),
    }
    out["oscillator_strengths"] = {k: dict(value=v, reference=REF_F[k]) for k, v in f.items()}
    log(out["oscillator_strengths"])
    save("spectrum", out)
    np.savez_compressed(DATA / "p_states.npz", **pack(sols["P1"].state(0), "p2"),
                        **pack(sols["P3"].state(0), "tp2"))

    # Other two-electron systems.
    others = (
        ("H-", HYDRIDE, line((0, 1, 3, 8, 16), (10, 10, 8, 6)),
         line((0, 0.5, 2, 5, 10, 18, 30, 45, 64), (6, 8, 8, 8, 8, 8, 8, 8)), -0.6, REF_HMINUS),
        ("Li+", LITHIUM_ION, line((0, 2 / 3, 2, 16 / 3), (12, 12, 12)),
         line((0, 1 / 6, 2 / 3, 2, 14 / 3, 28 / 3), (10, 10, 12, 12, 10)), -7.4, REF_LIPLUS),
        ("Ps-", POSITRONIUM_ION, line((0, 2, 6, 14, 26), (8, 8, 8, 6)),
         line((0, 1, 4, 10, 20, 36, 56, 80), (6, 8, 8, 8, 8, 8, 8)), -0.3, REF_PSMINUS),
    )
    for label, system, lu, lv, shift, ref in others:
        problem = Problem(lu, lv, system=system)
        sol, dt = run(problem, shift=shift)
        out[label] = dict(size=problem.size, energy=sol.energies[0], reference=ref,
                          error=sol.energies[0] - ref, seconds=dt,
                          virial=sol.state(0).virial_ratio())
        log(label, out[label])
        save("spectrum", out)


def properties():
    out = {}
    lu = line((0, 1, 3, 8), (14, 14, 14))
    lv = line((0, 0.25, 1, 3, 7, 14), (10, 10, 12, 12, 10))
    for label, system, ref in (("He", HELIUM, E_1S), ("4He", HELIUM4, REF_4HE)):
        problem = Problem(lu, lv, system=system)
        sol, dt = run(problem, shift=-2.95)
        state = sol.state(0)
        row = dict(size=problem.size, energy=sol.energies[0], reference=ref,
                   error=sol.energies[0] - ref, seconds=dt, residual=sol.residuals[0],
                   virial=state.virial_ratio())
        if label == "He":
            row.update(state.mean_values())
            row.update(delta_eN=state.delta_eN(), delta_ee=state.delta_ee())
            axis = np.linspace(0.02, 6.0, 120)
            out["cusp_axis"] = axis.tolist()
            out["cusp_eN"] = state.cusp_eN(axis).tolist()
            out["cusp_ee"] = state.cusp_ee(axis).tolist()
            s = np.linspace(0.0, 6.0, 241)
            out["s"] = s.tolist()
            out["intracule"] = state.intracule(s).tolist()
            out["radial"] = state.radial_density(s).tolist()
            np.savez_compressed(DATA / "ground_state.npz", **pack(state, "gs"))
            hf = HartreeFock(line((0, 0.5, 2, 6, 15, 30), (14,) * 5))
            out["hf_energy"] = hf.solve()
            out["hf_orbital_energy"] = hf.orbital_energy
            out["hf_intracule"] = intracule_density(hf.perimetric, lu, lv, s).tolist()
            np.savez_compressed(DATA / "hartree_fock.npz", edges=np.array(hf.line.edges),
                                degrees=np.array(hf.line.degrees), coefficients=hf.coefficients)
        out[label] = row
        log(label, row)
        save("properties", out)


def hylleraas():
    rows = []
    for order in range(1, 10):
        terms = hy.basis(order)
        e, k = hy.optimize(terms, bracket=(2.5, 7.0))
        rows.append(dict(order=order, terms=len(terms), energy=e, k=k, error=e - E_1S))
        log(rows[-1])
    special = {}
    for name, terms in (("one", [(0, 0, 0)]), ("three", hy.THREE_TERMS), ("six", hy.SIX_TERMS)):
        e, k = hy.optimize(terms)
        special[name] = dict(terms=len(terms), energy=e, k=k, error=e - E_1S)
    hminus = {n: hy.optimize(t, HYDRIDE, (0.5, 3.0))[0]
              for n, t in (("one", [(0, 0, 0)]), ("three", hy.THREE_TERMS))}
    save("hylleraas", dict(orders=rows, special=special, hminus=hminus))


def oscillator():
    """Mesh dependence of the oscillator strengths in both gauges (@tbl-eigen-oscillator)."""
    base_u = ((0, 1, 3, 7, 12), (7, 7, 6, 4))
    base_v = ((0, 0.5, 2, 5, 10, 18, 30, 48), (6, 8, 8, 8, 8, 8, 8))
    meshes = {
        "base": (base_u, base_v),
        "v refined": (base_u, ((0, 0.5, 2, 5, 10, 18, 30, 48, 64), (6, 8, 8, 8, 8, 8, 8, 6))),
        "u refined": (((0, 1, 3, 7, 12), (8, 8, 7, 5)), base_v),
    }
    rows = []
    for name, (u, v) in meshes.items():
        lu, lv = line(*u), line(*v)
        s1 = solve(Problem(lu, lv, exchange=1, J=0), k=2, shift=-2.95)
        p1 = solve(Problem(lu, lv, exchange=1, J=1), k=2, shift=-2.15)
        pairs = {"1S-2P": (0, 0), "1S-3P": (1, 0), "2S-2P": (0, 1), "2S-3P": (1, 1)}
        f = {}
        for gauge in ("length", "velocity"):
            K = dipole_form(p1.problem, s1.problem, gauge)
            f[gauge] = {key: oscillator_strength(p1.state(i), s1.state(j), K, gauge)
                        for key, (i, j) in pairs.items()}
            del K
        row = dict(mesh=name, size_P=p1.problem.size, S=s1.energies.tolist(),
                   P=p1.energies.tolist(), f=f["length"], f_velocity=f["velocity"])
        del s1, p1
        if name == "base":
            # The triplet in both gauges, as in @tbl-eigen-oscillator.
            s3 = solve(Problem(lu, lv, exchange=-1, J=0), k=1, shift=-2.2)
            p3 = solve(Problem(lu, lv, exchange=-1, J=1), k=1, shift=-2.15)
            for gauge, key in (("length", "f"), ("velocity", "f_velocity")):
                K = dipole_form(p3.problem, s3.problem, gauge)
                row[key]["2T-2P"] = oscillator_strength(p3.state(0), s3.state(0), K, gauge)
                del K
            del s3, p3
        rows.append(row)
        log(rows[-1])
        save("oscillator", rows)


STAGES = dict(hylleraas=hylleraas, properties=properties, convergence=convergence, corner=corner,
              spectrum=spectrum, oscillator=oscillator)

if __name__ == "__main__":
    for name in sys.argv[1:] or list(STAGES):
        log(f"== {name}")
        STAGES[name]()
