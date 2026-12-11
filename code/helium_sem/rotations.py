"""Rotations of the particle triangle: Wigner functions and body frames.

Conventions (@sec-rotations):

* ``wigner_D(j, m1, m2, alpha, beta, gamma) = exp(-i m1 alpha) d^j_{m1 m2}(beta)
  exp(-i m2 gamma)`` represents the active rotation ``Rz(alpha) Ry(beta) Rz(gamma)``,
  so that ``Y_lm(Q x) = sum_k conj(D^l_mk(Q)) Y_lk(x)``.
* A body frame is fixed by two vectors ``a`` and ``b``: z' along ``a``, y' along
  ``a x b``, x' = y' x z'. ``b`` then lies in the x'z' half-plane with x' > 0 at
  the polar angle theta from ``a``.
* A state with angular momentum ``J, M`` is ``Psi = sum_K conj(D^J_MK(Omega)) Phi_K``
  with ``Omega`` the rotation that carries the body axes to the laboratory axes.
"""

from math import comb, factorial

import numpy as np
from scipy.special import sph_harm_y


def wigner_d(j, m1, m2, beta):
    """Wigner's small d^j_{m1 m2}(beta), for arrays of beta."""
    beta = np.asarray(beta, float)
    c, s = np.cos(beta / 2), np.sin(beta / 2)
    out = np.zeros_like(beta)
    pref = np.sqrt(
        factorial(j + m1) * factorial(j - m1) * factorial(j + m2) * factorial(j - m2)
    )
    for k in range(2 * j + 1):
        e = (j + m2 - k, k, m1 - m2 + k, j - m1 - k)
        if min(e) < 0:
            continue
        den = factorial(e[0]) * factorial(e[1]) * factorial(e[2]) * factorial(e[3])
        out = out + (-1) ** (m1 - m2 + k) * pref / den * c ** (2 * j + m2 - m1 - 2 * k) * s ** (
            m1 - m2 + 2 * k
        )
    return out


def wigner_D(j, m1, m2, alpha, beta, gamma):
    """D^j_{m1 m2}(alpha, beta, gamma) for the active rotation Rz Ry Rz."""
    return np.exp(-1j * m1 * np.asarray(alpha)) * wigner_d(j, m1, m2, beta) * np.exp(
        -1j * m2 * np.asarray(gamma)
    )


def rotation_zyz(alpha, beta, gamma):
    """The matrix Rz(alpha) Ry(beta) Rz(gamma)."""

    def rz(t):
        c, s = np.cos(t), np.sin(t)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    c, s = np.cos(beta), np.sin(beta)
    ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return rz(alpha) @ ry @ rz(gamma)


def euler_zyz(R):
    """Euler angles (alpha, beta, gamma) of rotation matrices R (..., 3, 3)."""
    R = np.asarray(R, float)
    beta = np.arccos(np.clip(R[..., 2, 2], -1.0, 1.0))
    alpha = np.arctan2(R[..., 1, 2], R[..., 0, 2])
    gamma = np.arctan2(R[..., 2, 1], -R[..., 2, 0])
    return alpha, beta, gamma


def body_frame(a, b):
    """Rotation carrying body axes to laboratory axes, and the angle between a and b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ez = a / np.linalg.norm(a, axis=-1, keepdims=True)
    ey = np.cross(a, b)
    ey = ey / np.linalg.norm(ey, axis=-1, keepdims=True)
    ex = np.cross(ey, ez)
    R = np.stack([ex, ey, ez], axis=-1)
    cos = np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return R, np.arccos(np.clip(cos, -1.0, 1.0))


def stretched_cg(j1, m1, j2, m2):
    """<j1 m1 j2 m2 | j1+j2, m1+m2>, the Clebsch-Gordan coefficient of the stretched coupling."""
    J, M = j1 + j2, m1 + m2
    if abs(m1) > j1 or abs(m2) > j2:
        return 0.0
    return np.sqrt(comb(2 * j1, j1 + m1) * comb(2 * j2, j2 + m2) / comb(2 * J, J + M))


def clebsch_gordan(j1, m1, j2, m2, J, M):
    """<j1 m1 j2 m2 | J M> for integer angular momenta (Racah's formula)."""
    if (m1 + m2 != M or not abs(j1 - j2) <= J <= j1 + j2
            or abs(m1) > j1 or abs(m2) > j2 or abs(M) > J):
        return 0.0
    f = factorial
    pre = ((2 * J + 1) * f(J + j1 - j2) * f(J - j1 + j2) * f(j1 + j2 - J) / f(j1 + j2 + J + 1)
           * f(J + M) * f(J - M) * f(j1 - m1) * f(j1 + m1) * f(j2 - m2) * f(j2 + m2))
    total = 0.0
    for k in range(j1 + j2 - J + 1):
        args = (k, j1 + j2 - J - k, j1 - m1 - k, j2 + m2 - k, J - j2 + m1 + k, J - j1 - m2 + k)
        if min(args) >= 0:
            denominator = 1
            for a in args:
                denominator *= f(a)
            total += (-1) ** k / denominator
    return float(np.sqrt(pre) * total)


def plus_power_norm(n):
    """c_n with r^n Y_nn(r_hat) = c_n (x + i y)^n."""
    return (-1) ** n * np.sqrt(factorial(2 * n + 1) / (4 * np.pi)) / (2**n * factorial(n))


def harmonic_body_components(J, l, R, r, theta, axis="r"):
    """Body components of R_+^(J-l) r_+^l, the harmonic multiplying F_l (@eq-natural-parity).

    Returns {K: values} with R_+^(J-l) r_+^l at the laboratory configuration equal to
    sum_K conj(D^J_JK(Omega)) * values[K]. ``axis`` names the vector on z': "r" or "R".
    theta is the angle between the Jacobi vectors R and r.
    """
    j1, j2 = J - l, l
    scale = R**j1 * r**j2 / (plus_power_norm(j1) * plus_power_norm(j2))
    out = {}
    for K in range(-J, J + 1):
        total = 0.0
        for m1 in range(-j1, j1 + 1):
            m2 = K - m1
            if abs(m2) > j2:
                continue
            if axis == "r":
                # r on z', R in the x'z' half-plane at angle theta.
                yR = sph_harm_y(j1, m1, theta, 0.0)
                yr = np.sqrt((2 * j2 + 1) / (4 * np.pi)) if m2 == 0 else 0.0
            else:
                yR = np.sqrt((2 * j1 + 1) / (4 * np.pi)) if m1 == 0 else 0.0
                yr = sph_harm_y(j2, m2, theta, 0.0)
            total = total + stretched_cg(j1, m1, j2, m2) * yR * yr
        if np.any(total != 0):
            out[K] = scale * total
    return out
