"""Time propagation (@sec-laser-propagation): stiffness and a weak-field test.

Stages:
    stiffness  largest eigenvalue of M^-1 A with the nodal mass, J = 0, 1, 2, in the
               laboratory and body frames; writes figures/data/propagation_stiffness.json
    weak       a weak 5-cycle pulse resonant with 1 1S -> 2 1P, Crank-Nicolson in both
               gauges and three time steps, against first-order perturbation theory;
               writes figures/data/propagation_weak.json
    resonance  complex eigenvalues of A - i eta Gamma at J = 0 near the 2s^2 and 2p^2 1S
               resonances, along eta, on two meshes; writes figures/data/cap_resonance.json
    absorb     an XUV pulse above the ionization threshold, with and without absorber:
               the probability absorbed against the probability excited;
               writes figures/data/cap_absorb.json
    schwarz    the patch preconditioner (solver.AdditiveSchwarz) against the block LU:
               memory, time and GMRES iterations for one step matrix on four meshes,
               and the absorb run with eta = 1 repeated with it;
               writes figures/data/schwarz.json
    single     the patches of the schwarz stage stored in single precision, with flexible
               GMRES: memory, iterations and the absorb run;
               writes figures/data/single.json
    workers    wall time of the step on 1, 2, 4, 8 worker processes (HELIUM_WORKERS,
               HELIUM_JMAX): factorization, preconditioner, products;
               writes figures/data/workers.json
    strongfield
               GMRES iterations of the Crank-Nicolson step at the peak of an 800 nm
               field of 1e14 and 4e14 W/cm^2, both gauges, J_max = 2, 4, 8, K_max = 2,
               with patches of one and two cells stored in single precision;
               writes figures/data/strongfield.json

Usage: python scripts/propagate.py [stage ...]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs, eigsh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from helium_sem import BodyProblem, Line, Problem  # noqa: E402
from helium_sem.body import dipole_form  # noqa: E402
from helium_sem.propagation import (  # noqa: E402
    Absorber, CrankNicolson, LaserProblem, Pulse, kappa)
from helium_sem.solver import AdditiveSchwarz, BlockLU, fgmres  # noqa: E402

DATA = ROOT / "figures" / "data"


def save(name, obj):
    (DATA / f"{name}.json").write_text(json.dumps(obj, indent=1, default=lambda o: o.item()))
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
            lab_diagonal = sum(np.kron(np.diag(U), X.diagonal()) for U, X in lab.M.terms)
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


# Bürgers, Wintgen and Rost, J. Phys. B 28, 3163 (1995): (E, Gamma), Gamma the full width.
RESONANCES = {"2s2": (-0.777867, 0.004541), "2p2": (-0.6219273, 0.0002156)}
CAP_V = (0, 0.3, 1.5, 4, 8, 12, 16, 20, 24)  # v and w edges; the absorber starts at 16
CAP_U = (0, 0.5, 2, 5, 10)


def cap_mesh(pu, pv):
    return Line(CAP_U, (pu,) * 4), Line(CAP_V, (pv,) * 8)


def resonance():
    rows = []
    for pu, pv in ((4, 6), (5, 7)):
        p = BodyProblem(*cap_mesh(pu, pv), J=0)
        G, M = p.absorber(16.0, power=2), p.M
        for eta in (0.3, 1.0, 2.0, 3.0, 5.0, 10.0):
            for name, (E_ref, _) in RESONANCES.items():
                t = time.time()
                F = BlockLU(p, 1.0, -E_ref, [(-1j * eta, G)])
                op = LinearOperator((p.size,) * 2, matvec=lambda x: F.solve(M @ x), dtype=complex)
                theta = eigs(op, k=6, which="LM", tol=1e-12, return_eigenvectors=False)
                E = E_ref + 1 / theta
                E = E[np.argmin(abs(E - E_ref))]
                rows.append(dict(pu=pu, pv=pv, size=int(p.size), eta=eta, state=name,
                                 E=float(E.real), Gamma=float(-2 * E.imag),
                                 seconds=time.time() - t))
                print(rows[-1], flush=True)
                del F, op
        save("cap_resonance", rows)


def absorb():
    """One-photon ionization by a weak XUV pulse, length gauge.

    Without absorber the probability excited out of the ground state is conserved
    after the pulse. With it, that probability must end up absorbed, apart from
    what stays in bound states.
    """
    lu, lv = cap_mesh(3, 5)
    pulse = Pulse(A0=0.01 / 1.3, omega=1.3, T=30.0)
    dt, every = 0.1, 10
    rows = []
    for absorber in (None, Absorber(16.0, 1.0), Absorber(16.0, 3.0)):
        t = time.time()
        lp = LaserProblem(lu, lv, J_max=1, absorber=absorber)
        c0, E0 = lp.ground_state(shift=-2.95)
        cn = CrankNicolson(lp, dt)

        def observe(time_, c):
            return dict(t=time_, norm=lp.norm2(c),
                        J1=float(np.vdot(lp.part(c, 1), lp.blocks[1].M @ lp.part(c, 1)).real))

        # Without absorber nothing changes the excited probability after the pulse.
        t_end = pulse.T if absorber is None else 90.0
        c, history = cn.run(c0, pulse, t_end, observe, every)
        rows.append(dict(eta=None if absorber is None else absorber.eta,
                         start=None if absorber is None else absorber.start,
                         size=lp.size, E0=float(E0), omega=pulse.omega, T=pulse.T, E_peak=0.01, dt=dt,
                         history=history, gmres_mean=float(np.mean(cn.iterations)),
                         seconds=time.time() - t))
        print({k: v for k, v in rows[-1].items() if k != "history"}, history[-1], flush=True)
        save("cap_absorb", rows)


def _iterations(p, S, F, b, tol=1e-12):
    """Flexible GMRES iterations, right-preconditioned with F, and the true relative residual."""
    x, count = fgmres(S, F.solve, b, tol=tol, restart=200, maxiter=1)
    return count, float(np.linalg.norm(S(x) - b) / np.linalg.norm(b))


def schwarz():
    """Restricted additive Schwarz in (v, w) against the block LU along u."""
    import gc

    dt, eta = 0.05, 1.0
    rows = []
    for pu, pv in ((3, 5), (4, 6), (5, 7), (6, 8)):
        for J in (0, 1):
            p = BodyProblem(*cap_mesh(pu, pv), J=J)
            G = p.absorber(16.0, power=2)
            nu, nvw = p.A.block_shape
            b = np.random.default_rng(1).standard_normal(p.size) * (1 + 1j)
            S = lambda x: p.M @ x + 0.5j * dt * (p.A @ x) + 0.5 * dt * eta * (G @ x)  # noqa: E731
            extra = [(0.5 * dt * eta, G)]
            row = dict(pu=pu, pv=pv, J=J, size=p.size, n_vw=nvw, dt=dt, eta=eta, cases=[])
            # The block LU holds n_cells dense blocks of (p_u + 1) n_vw rows.
            block_bytes = 4 * 16 * ((pu + 1) * nvw) ** 2
            configs = ([("block", None)] if block_bytes < 12e9 else []) + \
                [("schwarz", (1, 1)), ("schwarz", (2, 1))]
            for kind, cfg in configs:
                t = time.time()
                if kind == "block":
                    F = BlockLU(p, 0.5j * dt, 1.0, extra)
                else:
                    F = AdditiveSchwarz(p, 0.5j * dt, 1.0, extra, cells=cfg[0], overlap=cfg[1])
                factor = time.time() - t
                t = time.time()
                its, res = _iterations(p, S, F, b)
                case = dict(kind=kind, cells=cfg and cfg[0], overlap=cfg and cfg[1],
                            factor_seconds=factor, solve_seconds=time.time() - t,
                            memory=F.memory, iterations=its, residual=res,
                            patches=None if kind == "block" else len(F.parts))
                row["cases"].append(case)
                print(pu, pv, J, p.size, case, flush=True)
                del F
                gc.collect()
            if not any(c["kind"] == "block" for c in row["cases"]):
                row["block_estimate"] = block_bytes
            rows.append(row)
            del p, G
            gc.collect()
            save("schwarz", dict(solve=rows))

    # The absorb run with eta = 1, now with patches of two cells.
    lu, lv = cap_mesh(3, 5)
    pulse = Pulse(A0=0.01 / 1.3, omega=1.3, T=30.0)
    lp = LaserProblem(lu, lv, J_max=1, absorber=Absorber(16.0, 1.0))
    c0, E0 = lp.ground_state(shift=-2.95)
    t = time.time()
    cn = CrankNicolson(lp, 0.1, factor=lambda *a: AdditiveSchwarz(*a, cells=2, overlap=1))
    factor = time.time() - t

    def observe(time_, c):
        return dict(t=time_, norm=lp.norm2(c),
                    J1=float(np.vdot(lp.part(c, 1), lp.blocks[1].M @ lp.part(c, 1)).real))

    t = time.time()
    c, history = cn.run(c0, pulse, 90.0, observe, 10)
    steps = len(cn.iterations)
    its = np.array(cn.iterations)
    during = its[: int(round(pulse.T / 0.1))]
    after = its[int(round(pulse.T / 0.1)):]
    prop = dict(size=lp.size, factor_seconds=factor, step_seconds=(time.time() - t) / steps,
                memory=sum(F.memory for F in cn.factors),
                iterations_pulse=float(during.mean()), iterations_after=float(after.mean()),
                iterations_max=int(its.max()), history=history)
    print({k: v for k, v in prop.items() if k != "history"}, history[-1], flush=True)
    save("schwarz", dict(solve=rows, propagation=prop))


def single():
    """Patch factors in single precision against double, with flexible GMRES."""
    import gc

    dt, eta = 0.05, 1.0
    rows = []
    for pu, pv in ((3, 5), (4, 6), (5, 7)):
        for J in (0, 1):
            p = BodyProblem(*cap_mesh(pu, pv), J=J)
            G = p.absorber(16.0, power=2)
            b = np.random.default_rng(1).standard_normal(p.size) * (1 + 1j)
            S = lambda x: p.M @ x + 0.5j * dt * (p.A @ x) + 0.5 * dt * eta * (G @ x)  # noqa: E731
            for cells in (1, 2):
                for precision in ("double", "single"):
                    t = time.time()
                    F = AdditiveSchwarz(p, 0.5j * dt, 1.0, [(0.5 * dt * eta, G)], cells=cells,
                                        single=precision == "single")
                    factor = time.time() - t
                    t = time.time()
                    its, res = _iterations(p, S, F, b)
                    rows.append(dict(pu=pu, pv=pv, J=J, size=p.size, cells=cells,
                                     precision=precision, memory=F.memory, iterations=its,
                                     residual=res, factor_seconds=factor,
                                     solve_seconds=time.time() - t))
                    print(rows[-1], flush=True)
                    del F
                    gc.collect()
            save("single", dict(solve=rows))

    # The absorb run with eta = 1 and patches of two cells, now in single precision.
    lu, lv = cap_mesh(3, 5)
    pulse = Pulse(A0=0.01 / 1.3, omega=1.3, T=30.0)
    lp = LaserProblem(lu, lv, J_max=1, absorber=Absorber(16.0, 1.0))
    c0, E0 = lp.ground_state(shift=-2.95)
    t = time.time()
    cn = CrankNicolson(lp, 0.1, factor=lambda *a: AdditiveSchwarz(*a, cells=2, single=True))
    factor = time.time() - t

    def observe(time_, c):
        return dict(t=time_, norm=lp.norm2(c))

    t = time.time()
    c, history = cn.run(c0, pulse, 90.0, observe, 10)
    its = np.array(cn.iterations)
    prop = dict(size=lp.size, factor_seconds=factor, step_seconds=(time.time() - t) / its.size,
                memory=sum(F.memory for F in cn.factors), iterations_mean=float(its.mean()),
                iterations_max=int(its.max()), history=history)
    print({k: v for k, v in prop.items() if k != "history"}, history[-1], flush=True)
    save("single", dict(solve=rows, propagation=prop))


STRONG_V = (0, 0.3, 1.5) + tuple(range(4, 49, 4))  # 48 bohr, three quiver amplitudes
STRONG_U = (0, 0.5, 2, 5, 10)
STRONG_ABSORBER = 40.0


def strongfield():
    """GMRES iterations of the step matrix at the peak of a strong 800 nm field.

    The patches are block diagonal in J and leave out the field, which couples J to
    J +- 1. The step matrix M + (dt/2) eta Gamma + i (dt/2) (A + field) is taken at the
    peak of the field: E = E0, A = 0 in the length gauge, A = A0 = E0/omega in the
    velocity gauge. Random right-hand side, relative residual 1e-12.
    """
    import gc

    omega = 45.5634 / 800  # 800 nm
    E0 = np.sqrt(1e14 / 3.50945e16)  # 1e14 W/cm^2
    lu, lv = Line(STRONG_U, (3,) * (len(STRONG_U) - 1)), Line(STRONG_V, (5,) * (len(STRONG_V) - 1))
    absorber = Absorber(STRONG_ABSORBER, 1.0)
    top = {g: LaserProblem(lu, lv, J_max=8, K_max=2, gauge=g, absorber=absorber)
           for g in ("length", "velocity")}
    blocks, gammas = top["length"].blocks, top["length"].absorbers
    top["velocity"].__dict__.update(blocks=blocks, absorbers=gammas)
    couplings = {g: lp.couplings for g, lp in top.items()}
    out = dict(E0=E0, omega=omega, A0=E0 / omega, v_max=STRONG_V[-1], absorber=STRONG_ABSORBER,
               pu=3, pv=5, K_max=2, rows=[])
    for dt, cells_list, J_list in ((0.05, (1, 2), (2, 4, 8)), (0.02, (1,), (8,))):
        for cells in cells_list:
            factors, memory, seconds = [], [], []
            for J, p in enumerate(blocks):
                if J > max(j for j in J_list if cells == 1 or j <= 4):
                    break
                t = time.time()
                factors.append(AdditiveSchwarz(p, 0.5j * dt, 1.0, [(0.5 * dt * absorber.eta, gammas[J])],
                                               cells=cells, single=True))
                memory.append(factors[-1].memory)
                seconds.append(time.time() - t)
            for J_max in J_list:
                if J_max >= len(factors):
                    continue
                size = sum(p.size for p in blocks[: J_max + 1])
                b = np.array([1, 1j]) @ np.random.default_rng(0).standard_normal((2, size))
                for gauge in ("length", "velocity"):
                    lp = LaserProblem(lu, lv, J_max=J_max, K_max=2, gauge=gauge, absorber=absorber)
                    lp.__dict__.update(blocks=blocks[: J_max + 1], absorbers=gammas[: J_max + 1],
                                       couplings={J: c for J, c in couplings[gauge].items() if J < J_max})

                    def precondition(r):
                        x = np.empty_like(r)
                        for J in range(J_max + 1):
                            x[lp.offsets[J] : lp.offsets[J + 1]] = factors[J].solve(lp.part(r, J))
                        return x

                    for scale in ((0.0, 1.0, 2.0) if gauge == "length" else (1.0, 2.0)):
                        E, A = (scale * E0, 0.0) if gauge == "length" else (0.0, scale * E0 / omega)

                        def S(x):
                            return lp.M(x) + 0.5j * dt * (lp.H0(x) + lp.field_term(x, E, A))

                        t = time.time()
                        x, count = fgmres(S, precondition, b, tol=1e-12, restart=200, maxiter=1)
                        row = dict(dt=dt, cells=cells, J_max=J_max, gauge=gauge, scale=scale,
                                   size=lp.size, iterations=count,
                                   residual=float(np.linalg.norm(S(x) - b) / np.linalg.norm(b)),
                                   seconds=time.time() - t,
                                   memory_GB=sum(memory[: J_max + 1]) / 1e9,
                                   factor_seconds=sum(seconds[: J_max + 1]))
                        out["rows"].append(row)
                        print(row, flush=True)
                        save("strongfield", out)
            del factors
            gc.collect()


def workers():
    """Wall time of the step on worker processes: factorization, preconditioner, products.

    The strong-field mesh, J_max from HELIUM_JMAX (default 4), worker counts from
    HELIUM_WORKERS (default 1,2,4,8); one-cell patches in single precision. With
    more than one worker, the workers also compute the products.
    """
    import os
    import platform

    J_max = int(os.environ.get("HELIUM_JMAX", 4))
    counts = [int(w) for w in os.environ.get("HELIUM_WORKERS", "1,2,4,8").split(",")]
    from helium_sem.solver import Patches

    dt, omega = 0.05, 45.5634 / 800
    E0 = np.sqrt(1e14 / 3.50945e16)
    lu = Line(STRONG_U, (3,) * (len(STRONG_U) - 1))
    lv = Line(STRONG_V, (5,) * (len(STRONG_V) - 1))
    t = time.time()
    base = LaserProblem(lu, lv, J_max=J_max, K_max=2, absorber=Absorber(STRONG_ABSORBER, 1.0))
    base.blocks, base.absorbers, base.couplings
    out = dict(machine=platform.machine(), processor=platform.processor(), cores=os.cpu_count(),
               J_max=J_max, size=base.size, assemble_seconds=time.time() - t, rows=[])
    b = np.array([1, 1j]) @ np.random.default_rng(0).standard_normal((2, base.size))
    for w in counts:
        lp = LaserProblem(lu, lv, J_max=J_max, K_max=2, absorber=base.absorber, threads=w)
        lp.__dict__.update(blocks=base.blocks, absorbers=base.absorbers, couplings=base.couplings)
        t = time.time()
        cn = CrankNicolson(lp, dt, factor=Patches(cells=1, single=True, workers=w))
        factor = time.time() - t
        t = time.time()
        for _ in range(5):
            cn._precondition(b)
        apply = (time.time() - t) / 5
        S, _ = cn.operators(E0, 0.0)
        t = time.time()
        for _ in range(5):
            S(b)
        product = (time.time() - t) / 5
        t = time.time()
        x, its = fgmres(S, cn._precondition, b, tol=1e-12, restart=200, maxiter=1)
        row = dict(workers=w, factor_seconds=factor, apply_seconds=apply,
                   product_seconds=product, solve_seconds=time.time() - t, iterations=its,
                   memory=cn.memory)
        cn.close()
        out["rows"].append(row)
        print(row, flush=True)
        save("workers", out)


STAGES = dict(stiffness=stiffness, weak=weak, resonance=resonance, absorb=absorb,
              strongfield=strongfield, single=single, workers=workers,
              schwarz=schwarz)

if __name__ == "__main__":
    for name in sys.argv[1:] or list(STAGES):
        STAGES[name]()
