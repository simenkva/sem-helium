"""Restricted Hartree-Fock for the 1s^2 ground state, on one radial line of elements.

The orbital is phi(r) = g(r) / sqrt(4 pi) with int r^2 g^2 dr = 1, and g is
expanded on the same Radau/Lobatto elements as each perimetric direction. The
Fock operator for 1s^2 contains the Hartree potential of one electron,

    J(r) = (1/r) int_0^r s^2 g(s)^2 ds + int_r^inf s g(s)^2 ds,

and E_HF = 2 h + J_11. This is the reference for the Coulomb hole.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh

from .lines import Line
from .state import piecewise_gauss


@dataclass
class HartreeFock:
    line: Line
    Z: float = 2.0
    n_quad: int = 0

    def __post_init__(self):
        n = self.n_quad or max(self.line.degrees) + 6
        self.x, self.w = piecewise_gauss(np.asarray(self.line.edges), n)
        self.val, self.der = self.line.evaluate(self.x)
        self._ref = leggauss(n)

    def orbital(self, coefficients, r):
        return self.line.evaluate(np.asarray(r, float))[0] @ coefficients

    def hartree(self, coefficients, r):
        """J(r) at points r, from exact cell-wise integration of the orbital."""
        r = np.atleast_1d(np.asarray(r, float))
        xg, wg = self._ref
        edges = np.asarray(self.line.edges)
        g = lambda s: self.orbital(coefficients, s)  # noqa: E731

        def cumulative(power, upper):
            out = np.zeros_like(upper)
            for i, b in enumerate(upper):
                cuts = np.r_[edges[edges < b], b]
                for a0, a1 in zip(cuts[:-1], cuts[1:]):
                    s = (a0 + a1) / 2 + (a1 - a0) / 2 * xg
                    out[i] += np.sum((a1 - a0) / 2 * wg * s**power * g(s) ** 2)
            return out

        inside = cumulative(2, r)
        total_first = np.sum(self.w * self.x * (self.val @ coefficients) ** 2)
        outside = total_first - cumulative(1, r)
        return np.where(r > 0, inside / np.where(r > 0, r, 1), 0.0) + outside

    def solve(self, tol=1e-13, max_iter=200):
        x, w, val, der = self.x, self.w, self.val, self.der
        h = (val.T * (w * (-self.Z * x))) @ val + 0.5 * (der.T * (w * x**2)) @ der
        M = (val.T * (w * x**2)) @ val
        J = np.zeros_like(x)
        energy_old = 0.0
        for it in range(max_iter):
            F = h + (val.T * (w * x**2 * J)) @ val
            eps, vecs = eigh(F, M, subset_by_index=(0, 0))
            c = vecs[:, 0] * np.sign(vecs[0, 0])
            J_new = self.hartree(c, x)
            one = c @ h @ c
            coulomb = np.sum(w * x**2 * (val @ c) ** 2 * J_new)
            energy = 2 * one + coulomb
            J = 0.5 * J + 0.5 * J_new if it < 3 else J_new
            if abs(energy - energy_old) < tol and it > 3:
                break
            energy_old = energy
        self.coefficients, self.energy, self.orbital_energy = c, energy, eps[0]
        return energy

    def pair_function(self, r12, r1, r2):
        """F_HF = g(r1) g(r2), on the scale of State.__call__ (Psi = F / 4 pi)."""
        r1, r2 = np.broadcast_arrays(np.asarray(r1, float), np.asarray(r2, float))
        shape = r1.shape
        g1 = self.orbital(self.coefficients, r1.ravel())
        g2 = self.orbital(self.coefficients, r2.ravel())
        return (g1 * g2).reshape(shape)

    def perimetric(self, u, v, w):
        """F_HF(u, v, w) = g(u + w) g(u + v)."""
        return self.pair_function(v + w, u + w, u + v)
