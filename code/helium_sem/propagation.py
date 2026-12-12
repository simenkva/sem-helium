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

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from .body import BodyProblem, dipole_form
from .lines import Line
from .operators import HELIUM, System
from .rotations import clebsch_gordan
from .solver import BlockLU, solve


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
        if key in ("M", "A", "Gamma"):
            mats = self.absorbers if key == "Gamma" else [getattr(p, key) for p in self.blocks]
            for J, K in enumerate(mats):
                out[self.offsets[J] : self.offsets[J + 1]] = _real_matvec(K, self.part(c, J))
            return out
        # Symmetric (length) or antisymmetric (velocity) coupling between J and J + 1.
        sign = 1.0 if self.gauge == "length" else -1.0
        for J, (scale, K, KT) in self.couplings.items():
            lo, hi = slice(*self.offsets[J : J + 2]), slice(*self.offsets[J + 1 : J + 3])
            out[hi] += scale * _real_matvec(K, c[lo])
            out[lo] += sign * scale * _real_matvec(KT, c[hi])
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

    def field_term(self, c, E, A):
        """The field part of H(t) c: -kappa E z_r c or -i (kappa/mu_r) A G c."""
        k = kappa(self.system)
        if self.gauge == "length":
            return -k * E * self.interaction(c)
        return -1j * k * self.system.inv_mu_r * A * self.interaction(c)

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
    GMRES is preconditioned from the right with it, so ``tol`` bounds the relative
    residual of the step equations whatever the preconditioner.
    """

    def __init__(self, problem, dt, tol=1e-12, factor=BlockLU):
        self.problem, self.dt, self.tol = problem, dt, tol
        a = problem.absorber
        extra = [[]] * len(problem.blocks) if a is None else \
            [[(0.5 * dt * a.eta, G)] for G in problem.absorbers]
        self.factors = [factor(p, 0.5j * dt, 1.0, e) for p, e in zip(problem.blocks, extra)]
        self.exact = factor is BlockLU
        self.iterations = []

    def _precondition(self, r):
        p = self.problem
        out = np.empty_like(r, dtype=complex)
        for J, F in enumerate(self.factors):
            out[p.offsets[J] : p.offsets[J + 1]] = F.solve(p.part(r, J))
        return out

    def step(self, c, t, pulse):
        """c(t) -> c(t + dt), with the field at the midpoint."""
        p, h = self.problem, 0.5j * self.dt
        tm = t + self.dt / 2
        E, A = pulse.E(tm), pulse.A(tm)

        def H(x):
            return p.H0(x) + (p.field_term(x, E, A) if (E or A) else 0)

        rhs = p.M(c) - h * H(c)
        if self.exact and not (E or A):
            self.iterations.append(0)
            return self._precondition(rhs)
        n = p.size
        # Right preconditioning: S P^-1 y = rhs, x = P^-1 y.
        op = LinearOperator(
            (n, n), dtype=complex,
            matvec=lambda y: (lambda x: p.M(x) + h * H(x))(self._precondition(y)))
        count = [0]

        def callback(_):
            count[0] += 1

        y, info = gmres(op, rhs, x0=rhs, rtol=self.tol, atol=0, restart=100, maxiter=50,
                        callback=callback, callback_type="pr_norm")
        if info:
            raise RuntimeError(f"GMRES did not converge at t = {t} (info {info})")
        self.iterations.append(count[0])
        return self._precondition(y)

    def run(self, c, pulse, t_end, observe=None, every=1):
        """Propagate from t = 0 to t_end; observe(t, c) is called every ``every`` steps."""
        steps = int(round(t_end / self.dt))
        records = []
        for i in range(steps):
            c = self.step(c, i * self.dt, pulse)
            if observe is not None and (i + 1) % every == 0:
                records.append(observe((i + 1) * self.dt, c))
        return c, records
