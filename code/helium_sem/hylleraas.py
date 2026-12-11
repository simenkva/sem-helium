"""Hylleraas's variational functions, evaluated with the book's weak form.

Hylleraas (1929) used s = r1 + r2, t = r1 - r2 and r12 (his u), and the basis

    phi_nlm = exp(-k s / 2) s^n t^(2l) r12^m .

In perimetric coordinates s = 2u + v + w, t = w - v and r12 = v + w, so every
integrand of the weak form is exp(-k (2u + v + w)) times a polynomial, and
Gauss-Laguerre rules in u, v, w integrate it exactly. The energy is minimized
over the scale k.
"""

import numpy as np
from numpy.polynomial.laguerre import laggauss
from numpy.polynomial.polynomial import polyval3d
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar

from .operators import HELIUM, weight_and_potential, weighted_metric

THREE_TERMS = [(0, 0, 0), (0, 0, 1), (0, 1, 0)]  # 1, r12, t^2
SIX_TERMS = THREE_TERMS + [(1, 0, 0), (2, 0, 0), (0, 0, 2)]  # + s, s^2, r12^2


def matrices(terms, k, system=HELIUM, n=16):
    """Energy and overlap matrices of the basis ``terms`` = [(n, l, m), ...]."""
    x, wx = laggauss(n)
    # exp(-k(2u + v + w)): u = x / (2k), v = y / k, w = z / k.
    u, v, w = np.meshgrid(x / (2 * k), x / k, x / k, indexing="ij")
    weight = np.einsum("i,j,k->ijk", wx, wx, wx) / (2 * k**3)
    s, t, r12 = 2 * u + v + w, w - v, v + w
    vals, grads = [], []
    for (a, b, c) in terms:
        P = s**a * t ** (2 * b) * r12**c
        dPs = a * s ** max(a - 1, 0) * t ** (2 * b) * r12**c - k / 2 * P
        dPt = 2 * b * s**a * t ** max(2 * b - 1, 0) * r12**c
        dPr = c * s**a * t ** (2 * b) * r12 ** max(c - 1, 0)
        # d/du = 2 d/ds, d/dv = d/ds - d/dt + d/dr12, d/dw = d/ds + d/dt + d/dr12.
        vals.append(P)
        grads.append(np.array([2 * dPs, dPs - dPt + dPr, dPs + dPt + dPr]))
    W, Pot = (polyval3d(u, v, w, c) for c in weight_and_potential(system.Z))
    C = weighted_metric(system)
    Cq = np.array([[polyval3d(u, v, w, C[i, j]) for j in range(3)] for i in range(3)])
    N = len(terms)
    A, S = np.zeros((N, N)), np.zeros((N, N))
    for i in range(N):
        for j in range(i, N):
            kin = 0.5 * np.einsum("aijk,abijk,bijk->ijk", grads[i], Cq, grads[j])
            A[i, j] = A[j, i] = np.sum(weight * (kin + Pot * vals[i] * vals[j]))
            S[i, j] = S[j, i] = np.sum(weight * W * vals[i] * vals[j])
    return A, S


def energy(terms, k, system=HELIUM):
    A, S = matrices(terms, k, system)
    return eigh(A, S, eigvals_only=True, subset_by_index=(0, 0))[0]


def optimize(terms, system=HELIUM, bracket=(2.0, 5.0)):
    """(E, k): the lowest energy and the optimal scale of exp(-k s / 2)."""
    res = minimize_scalar(lambda k: energy(terms, k, system), bounds=bracket,
                          method="bounded", options={"xatol": 1e-10})
    return res.fun, res.x


def basis(order):
    """All (n, l, m) with n + 2l + m <= order, the usual Hylleraas sequence."""
    return [(a, b, c) for N in range(order + 1) for a in range(N + 1)
            for b in range(N // 2 + 1) for c in range(N + 1) if a + 2 * b + c == N]
