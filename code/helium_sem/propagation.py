"""Time propagation in a linearly polarized field (@sec-laser), body frame along R.

A state that starts with M = 0 and natural parity keeps both in a field along z
(@sec-laser-symmetry). It is expanded over J = 0..J_max,

    Psi(t) = sum_J Psi_J0,   Psi_J0 = sum_K conj(D^J_0K(Omega)) Phi_JK,

with the shape functions of ``BodyProblem``. The coefficients of each J are
scaled so that the mass block is M_J and the norm is sum_J c_J^H M_J c_J
(@eq-rot-norm up to a common factor). The field couples J to J +- 1 only.

Length gauge:    H(t) = H0 - kappa E(t) z_r,         z_r the matrix of r_z,
velocity gauge:  H(t) = H0 - i (kappa/mu_r) A(t) G,  G the matrix of d/dz_r,

with E = -dA/dt and kappa from @eq-dipole-jacobi. For M = 0 the Wigner-Eckart
theorem and @eq-rot-dipole give the block of r_z between J' and J as
sqrt((2J+1)/(2J'+1)) <J 0 1 0 | J' 0> X, with X = ``body.dipole_form``.

Crank-Nicolson,

    (M + i dt/2 H(t + dt/2)) c(t + dt) = (M - i dt/2 H(t + dt/2)) c(t),

is unitary in the M norm and stable for any time step, so the stiffness of
@sec-laser-stiffness does not limit dt. The field-free matrix is block diagonal
in J and is factored once per J (``solver.BlockLU``); the field term is handled
by GMRES with that factorization as the preconditioner. ``solver.AdditiveSchwarz``
replaces the exact factorization by patches in (v, w) when it does not fit in memory.

An ``Absorber`` adds -i eta Gamma to H0 (@eq-cap), with Gamma = ``BodyProblem.absorber``
per J. Gamma is block diagonal in J, so it goes into the factorization: the step
matrix is M + (dt/2) eta Gamma + i (dt/2) H. With it the scheme is a contraction,
and exactly

    |c(t + dt)|^2 - |c(t)|^2 = -2 dt eta cbar^H Gamma cbar,   cbar = (c(t) + c(t + dt))/2,

in the M norm, whatever the field (@eq-cap-norm).
"""

import json
import os
import signal
import time
from dataclasses import dataclass
from functools import cached_property, partial
from pathlib import Path

import numpy as np

from .body import BodyProblem, dipole_form
from .lines import Line
from .operators import HELIUM, System
from .rotations import clebsch_gordan
from .solver import BlockLU, fgmres, parallel, solve


def kappa(system):
    """Dipole factor of @eq-dipole-jacobi, d = kappa r: 2 (M + m Z) / (M + 2 m)."""
    if np.isinf(system.M):
        return 2.0
    return 2 * (system.M + system.m * system.Z) / (system.M + 2 * system.m)


def _real_matvec(K, x):
    """K @ x for a real operator K and a complex vector x."""
    return K @ x


@dataclass(frozen=True)
class Absorber:
    """-i eta Gamma, Gamma = g(v) + g(w) [+ g(u)], g = ((q - q0)/L)^power beyond q0."""

    start: float
    eta: float
    power: int = 2
    start_u: float | None = None


@dataclass(frozen=True)
class LaserProblem:
    """Natural parity, M = 0, J = 0..J_max, one exchange symmetry, body frame along R."""

    line_u: Line
    line_v: Line
    J_max: int = 2
    system: System = HELIUM
    exchange: int = 1
    K_max: int | None = None
    gauge: str = "length"
    absorber: Absorber | None = None
    threads: int = 1  # for the products, one J per job (solver.parallel)

    def __post_init__(self):
        if self.gauge not in ("length", "velocity"):
            raise ValueError("gauge must be 'length' or 'velocity'")

    @cached_property
    def blocks(self):
        return [BodyProblem(self.line_u, self.line_v, self.system, self.exchange, J,
                            K_max=self.K_max) for J in range(self.J_max + 1)]

    @cached_property
    def offsets(self):
        return np.cumsum([0] + [p.size for p in self.blocks])

    @property
    def size(self):
        return int(self.offsets[-1])

    def part(self, c, J):
        return c[self.offsets[J] : self.offsets[J + 1]]

    @cached_property
    def absorbers(self):
        """Gamma per J, or None."""
        a = self.absorber
        if a is None:
            return None
        return [p.absorber(a.start, a.power, a.start_u) for p in self.blocks]

    @cached_property
    def couplings(self):
        """{J: K_(J+1, J)}: the z component of r (length) or of grad_r (velocity)."""
        out = {}
        for J in range(self.J_max):
            final, initial = self.blocks[J + 1], self.blocks[J]
            scale = np.sqrt((2 * J + 1) / (2 * J + 3)) * clebsch_gordan(J, 0, 1, 0, J + 1, 0)
            K = dipole_form(final, initial, self.gauge)
            out[J] = (scale, K, K.T)
        return out

    def _apply(self, c, key):
        """M c, A c, Gamma c, or the field operator (without the field) on c."""
        out = np.zeros(self.size, complex)

        def product(K, x, into, scale=1.0, add=False):
            y = _real_matvec(K, x)
            if add:
                into += scale * y
            else:
                into[:] = y

        if key in ("M", "A", "Gamma"):
            mats = self.absorbers if key == "Gamma" else [getattr(p, key) for p in self.blocks]
            parallel([partial(product, K, self.part(c, J), self.part(out, J))
                      for J, K in enumerate(mats)], self.threads)
            return out
        # Symmetric (length) or antisymmetric (velocity) coupling between J and J + 1,
        # in two passes so that the jobs of a pass write to disjoint blocks.
        sign = 1.0 if self.gauge == "length" else -1.0
        up, down = [], []
        for J, (scale, K, KT) in self.couplings.items():
            lo, hi = slice(*self.offsets[J : J + 2]), slice(*self.offsets[J + 1 : J + 3])
            up.append(partial(product, K, c[lo], out[hi], scale, True))
            down.append(partial(product, KT, c[hi], out[lo], sign * scale, True))
        parallel(up, self.threads)
        parallel(down, self.threads)
        return out

    def M(self, c):
        return self._apply(c, "M")

    def H0(self, c):
        """The field-free Hamiltonian, A - i eta Gamma with an absorber."""
        out = self._apply(c, "A")
        if self.absorber is not None:
            out -= 1j * self.absorber.eta * self.Gamma(c)
        return out

    def Gamma(self, c):
        return self._apply(c, "Gamma")

    def norm2(self, c):
        """c^H M c, the probability left on the mesh."""
        return float(np.real(np.vdot(c, self.M(c))))

    def interaction(self, c):
        """z_r c (length) or G c (velocity), the operator the field multiplies."""
        return self._apply(c, "D")

    def field_coefficient(self, E, A):
        """f with field part f D c: -kappa E (length) or -i (kappa/mu_r) A (velocity)."""
        k = kappa(self.system)
        if self.gauge == "length":
            return -k * E
        return -1j * k * self.system.inv_mu_r * A

    def field_term(self, c, E, A):
        """The field part of H(t) c: -kappa E z_r c or -i (kappa/mu_r) A G c."""
        return self.field_coefficient(E, A) * self.interaction(c)

    def ground_state(self, shift=None):
        """The lowest J = 0 eigenstate as a full vector, normalized as c^H M c = 1."""
        sol = solve(self.blocks[0], shift=shift)
        c = np.zeros(self.size, complex)
        c[: self.offsets[1]] = sol.vectors[:, 0]
        return c, sol.energies[0]

    def eigenstates(self, J, k=1, shift=None):
        """Lowest k eigenstates of block J, as (energies, full vectors)."""
        sol = solve(self.blocks[J], k=k, shift=shift)
        vectors = np.zeros((self.size, k), complex)
        vectors[self.offsets[J] : self.offsets[J + 1]] = sol.vectors
        return sol.energies, vectors


@dataclass
class Pulse:
    """A(t) = A0 sin^2(pi t / T) sin(omega t + phase) on [0, T], and E = -dA/dt.

    A and E both vanish at the ends, so the pulse carries no net momentum and
    the velocity gauge is well defined after it.
    """

    A0: float
    omega: float
    T: float
    phase: float = 0.0

    def A(self, t):
        if not 0 <= t <= self.T:
            return 0.0
        return self.A0 * np.sin(np.pi * t / self.T) ** 2 * np.sin(self.omega * t + self.phase)

    def E(self, t):
        if not 0 <= t <= self.T:
            return 0.0
        s, c = np.sin(np.pi * t / self.T), np.cos(np.pi * t / self.T)
        envelope, d_envelope = s**2, 2 * s * c * np.pi / self.T
        x = self.omega * t + self.phase
        return -self.A0 * (d_envelope * np.sin(x) + envelope * self.omega * np.cos(x))

    def spectrum(self, w, n=4000):
        """int E(t) exp(i w t) dt, by Gauss-Legendre quadrature over [0, T]."""
        x, wt = np.polynomial.legendre.leggauss(n)
        t = self.T * (x + 1) / 2
        E = np.array([self.E(ti) for ti in t])
        return np.sum(wt * self.T / 2 * E * np.exp(1j * w * t))


class CrankNicolson:
    """Crank-Nicolson steps of a ``LaserProblem`` with a fixed time step.

    ``factor(block, a, b, extra)`` factors the field-free step matrix of one J,
    a A + b M + sum c_i K_i, and has a ``solve`` method: ``solver.BlockLU`` (exact,
    the default) or ``solver.AdditiveSchwarz`` (approximate, with far less memory).
    Flexible GMRES (``solver.fgmres``) is preconditioned from the right with it, so
    ``tol`` bounds the relative residual of the step equations whatever the
    preconditioner, also one stored in single precision.

    ``factor`` may instead be a ``solver.Patches``, which builds the patches of all J
    at once and can spread them over worker processes; ``close`` then stops them.
    The workers then also compute the products with the step matrix, each a set of
    (v, w) rows of one J, with M + i (dt/2) H0 combined into one Kronecker sum, and
    those of ``dipoles``.
    """

    def __init__(self, problem, dt, tol=1e-12, factor=BlockLU):
        self.problem, self.dt, self.tol = problem, dt, tol
        a = problem.absorber
        extra = [[]] * len(problem.blocks) if a is None else \
            [[(0.5 * dt * a.eta, G)] for G in problem.absorbers]
        if hasattr(factor, "build"):
            terms = [[(p.A, 0.5j * dt), (p.M, 1.0)] + [(K, c) for c, K in e]
                     for p, e in zip(problem.blocks, extra)]
            self.preconditioner = factor.build(problem.blocks, terms)
        else:
            from .solver import _PerJ

            self.preconditioner = _PerJ(problem.blocks, [
                factor(p, 0.5j * dt, 1.0, e) for p, e in zip(problem.blocks, extra)])
        self.exact = factor is BlockLU
        self.iterations = []
        self.distributed = hasattr(self.preconditioner, "load_products")
        if self.distributed:
            self.preconditioner.load_products(self._product_tasks(terms))

    def _product_tasks(self, terms):
        """Row chunks of every J: about four per worker, with their share of the operators."""
        from .operators import KroneckerSum

        p, n_jobs = self.problem, 4 * self.preconditioner.workers
        offsets = p.offsets
        per_J = max(1, -(-n_jobs // len(p.blocks)))
        gauges = {g: (p.couplings if g == p.gauge else self.twin(g).couplings, 1.0 if g == "length" else -1.0)
                  for g in ("length", "velocity")}
        tasks = []
        for J, block in enumerate(p.blocks):
            nu, nvw = block.A.block_shape
            P = KroneckerSum.combine(terms[J])
            near = {}
            for g, (couplings, sign) in gauges.items():
                near[g] = []
                if J > 0:
                    scale, K, _ = couplings[J - 1]
                    near[g].append((int(offsets[J - 1]), p.blocks[J - 1].A.block_shape[1], scale, K))
                if J < len(p.blocks) - 1:
                    scale, _, KT = couplings[J]
                    near[g].append((int(offsets[J + 1]), p.blocks[J + 1].A.block_shape[1],
                                    sign * scale, KT))
            bounds = np.linspace(0, nvw, min(per_J, nvw) + 1).astype(int)
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                P_rows = P.rows(lo, hi)
                couplings = {g: [(o, n, [(U, s * X) for U, X in D.rows(lo, hi)]) for o, n, s, D in near_g]
                             for g, near_g in near.items()}
                cost = sum(X.nnz if hasattr(X, "nnz") else X.size for _, X in P_rows) + \
                    sum(X.nnz if hasattr(X, "nnz") else X.size
                        for _, _, D in couplings[p.gauge] for _, X in D)
                tasks.append((cost, (int(offsets[J]), nu, nvw, int(lo), int(hi), P_rows,
                                     block.M.rows(lo, hi), couplings)))
        return tasks

    def twin(self, gauge):
        """The problem in ``gauge``, sharing the blocks: for the dipole in the other form."""
        p = self.problem
        if gauge == p.gauge:
            return p
        if not hasattr(self, "_twins"):
            self._twins = {}
        if gauge not in self._twins:
            from dataclasses import replace

            q = replace(p, gauge=gauge)
            q.__dict__.update(blocks=p.blocks, absorbers=p.absorbers)
            self._twins[gauge] = q
        return self._twins[gauge]

    def mass(self, c):
        """M c, on the workers where there are workers."""
        if self.distributed:
            return self.preconditioner.apply(c, m=1.0)
        return self.problem.M(c)

    def dipoles(self, c):
        """(<z_r>, <d/dz_r>) = (c^H Z c, c^H G c), Z and G the matrices of both gauges.

        <z_r> is gauge invariant. c^H G c is imaginary, G being antisymmetric, and
        -i <d/dz_r> / mu_r is the velocity in the length gauge; in the velocity gauge
        the field adds kappa A / mu_r.
        """
        out = []
        for g in ("length", "velocity"):
            if self.distributed:
                Dc = self.preconditioner.apply(c, name=g, d=1.0)
            else:
                Dc = self.twin(g).interaction(c)
            out.append(np.vdot(c, Dc))
        return out[0].real, out[1]

    def operators(self, E, A):
        """(S, R): x -> S x, the step matrix with the field (E, A), and c -> R c, the rhs."""
        p, h = self.problem, 0.5j * self.dt
        coef = h * p.field_coefficient(E, A)
        if self.distributed:
            pre, g = self.preconditioner, p.gauge
            return (lambda x: pre.apply(x, p=1.0, name=g, d=coef),
                    lambda c: pre.apply(c, p=-1.0, m=2.0, name=g, d=-coef))

        def H(x):
            return p.H0(x) + (p.field_term(x, E, A) if (E or A) else 0)

        return (lambda x: p.M(x) + h * H(x)), (lambda c: p.M(c) - h * H(c))

    @property
    def factors(self):
        """The factor of each J, where the preconditioner is held in this process."""
        return getattr(self.preconditioner, "factors", None)

    @property
    def memory(self):
        """Bytes held by the preconditioner, in this process and its workers."""
        return self.preconditioner.memory

    def close(self):
        self.preconditioner.close()

    def _precondition(self, r):
        return self.preconditioner.solve(r)

    def step(self, c, t, pulse):
        """c(t) -> c(t + dt), with the field at the midpoint."""
        tm = t + self.dt / 2
        E, A = pulse.E(tm), pulse.A(tm)
        S, R = self.operators(E, A)
        rhs = R(c)
        x0 = self._precondition(rhs)  # the field-free step
        if self.exact and not (E or A):
            self.iterations.append(0)
            return x0
        x, steps = fgmres(S, self._precondition, rhs, x0, tol=self.tol)
        self.iterations.append(steps)
        return x

    def run(self, c, pulse, t_end, observe=None, every=1, checkpoint=None, interval=3600.0):
        """Propagate from t = 0 to t_end; observe(t, c) is called every ``every`` steps.

        With ``checkpoint`` (a file name) the run saves the state, the step, the records
        and the iteration counts there every ``interval`` seconds of wall time and at
        the end, and a run given an existing checkpoint continues from it instead of
        from c: interrupted and resumed, or extended to a later t_end, it gives the
        same state and records as one uninterrupted run. SIGTERM and SIGUSR1, which
        Slurm sends before the time limit, save a checkpoint and stop with SystemExit.
        The records must be JSON (dicts of numbers, for instance).
        """
        steps = int(round(t_end / self.dt))
        records, start = [], 0
        if checkpoint is not None and Path(checkpoint).exists():
            c, start, records, its = _load_checkpoint(checkpoint, self.dt, self.problem.size)
            self.iterations = its + self.iterations
        stop = []
        old = {}
        if checkpoint is not None:
            for sig in (signal.SIGTERM, signal.SIGUSR1):
                try:
                    old[sig] = signal.signal(sig, lambda s, _: stop.append(s))
                except ValueError:  # not in the main thread
                    pass
        try:
            saved = time.monotonic()
            for i in range(start, steps):
                c = self.step(c, i * self.dt, pulse)
                if observe is not None and (i + 1) % every == 0:
                    records.append(observe((i + 1) * self.dt, c))
                if checkpoint is None:
                    continue
                if stop or time.monotonic() - saved > interval or i + 1 == steps:
                    _save_checkpoint(checkpoint, c, i + 1, self.dt, records, self.iterations)
                    saved = time.monotonic()
                if stop:
                    raise SystemExit(f"signal {stop[0]} at step {i + 1} of {steps}; "
                                     f"checkpoint saved in {checkpoint}")
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)
        return c, records


def _save_checkpoint(path, c, step, dt, records, iterations):
    """Write to a temporary file and rename it, so a checkpoint is never half written."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, c=c, step=step, dt=dt, iterations=np.asarray(iterations, int),
                 records=json.dumps(records, default=lambda o: o.item()))
    os.replace(tmp, path)


def _load_checkpoint(path, dt, size):
    with np.load(path) as d:
        if not np.isclose(float(d["dt"]), dt) or d["c"].size != size:
            raise ValueError(f"checkpoint {path} has dt = {float(d['dt'])} and "
                             f"{d['c'].size} unknowns, not {dt} and {size}")
        return (d["c"].copy(), int(d["step"]), json.loads(str(d["records"])),
                list(d["iterations"]))
