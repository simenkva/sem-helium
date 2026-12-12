"""Dipole coupling between S states (J = 0) and P states (J = 1, odd parity).

With the nucleus clamped at the origin the dipole operator of the electrons is
D = x1 + x2 = -2 r, where r points from the electron midpoint to the nucleus.
(For neutral helium the dipole about the center of mass is -2 r for any nuclear
mass.) The spherical component D_+ = -2 r_+ couples the J = 0 state to the
component M = 1 of a J = 1 state,

    Psi_11 = R_+ G_0(u, v, w) + r_+ G_1(u, v, w),

and the orientation average <conj(Phi_a) r_+> = c_1 A[a][1] of
``harmonic_overlaps(1)`` reduces the matrix element to a weighted integral over
the perimetric octant (@eq-dipole-reduced).

The velocity form uses grad_r instead of r. On an S state F(r12, r1, r2), with
x1 - X_N = R/2 - r and x2 - X_N = -R/2 - r,

    grad_r F = r (F_r1/r1 + F_r2/r2) + (R/2) (F_r2/r2 - F_r1/r1),

again a combination of R and r, so the same orientation averages reduce it. The
weight W cancels 1/r1 and 1/r2, and the integrand stays polynomial. For eigenstates
[H, r] = -grad_r/mu_r turns it into an estimate of the length-form element.
"""

import numpy as np

from .operators import (
    B,
    _add,
    _mul,
    assemble,
    distance_polynomials,
    harmonic_norm,
    harmonic_overlaps,
    trim,
    weight_and_potential,
)


def dipole_form(problem_P, problem_S, gauge="length"):
    """Matrix K with X = c_P^T K c_S.

    Length gauge: X = int W sum_a A[a][1] G_a F d^3q, the element of r_+.
    Velocity gauge: the element of (grad_r)_+, with r_+ F replaced by
    R_+ (F_r2/r2 - F_r1/r1)/2 + r_+ (F_r1/r1 + F_r2/r2).
    """
    if gauge not in ("length", "velocity"):
        raise ValueError("gauge must be 'length' or 'velocity'")
    if problem_P.J != 1 or problem_S.J != 0:
        raise ValueError("need a J = 1 problem and a J = 0 problem")
    if (problem_P.line_u, problem_P.line_v) != (problem_S.line_u, problem_S.line_v):
        raise ValueError("both problems must use the same lines")
    if problem_P.exchange != problem_S.exchange:
        return None  # the dipole operator conserves the exchange symmetry
    W, _ = weight_and_potential(problem_S.system.Z)
    A = harmonic_overlaps(1)
    if gauge == "length":
        forms = {(a, 0): [(_mul(W, A[a][1]), None, None)] for a in range(2)}
    else:
        r12, r1, r2 = distance_polynomials()
        # W times the radial operators, as {d: polynomial} for d_r1 (1) and d_r2 (2).
        along_R = {1: -_mul(r12, r2) / 2, 2: _mul(r12, r1) / 2}
        along_r = {1: _mul(r12, r2), 2: _mul(r12, r1)}
        forms = {}
        for a in range(2):
            terms = []
            for d in (1, 2):
                poly = _add(_mul(A[a][0], along_R[d]), _mul(A[a][1], along_r[d]))
                terms += [(B[j, d] * poly, None, j) for j in range(3) if B[j, d]]
            forms[a, 0] = terms
    kmax = max(max(trim(p).shape) - 1 for terms in forms.values() for p, *_ in terms)
    return assemble(forms, problem_P.moments(kmax=max(kmax, 4)), problem_P.symmetrizers,
                    problem_S.symmetrizers)


def reduced_dipole(state_P, state_S, form=None, gauge="length"):
    """|<Psi_10| D_z |Psi_00>| for vectors normalized as c^T M c = 1.

    ``form`` must be ``dipole_form(P, S, gauge)``. In the velocity gauge
    <P| r |S> = -<P| grad_r |S> / (mu_r (E_P - E_S)).
    """
    if form is None:
        form = dipole_form(state_P.problem, state_S.problem, gauge)
    X = state_P.vector @ (form @ state_S.vector)
    if gauge == "velocity":
        X = -state_S.problem.system.inv_mu_r * X / (state_P.energy - state_S.energy)
    # <Psi_11| r_+ |Psi_00> = sqrt(c_1) X, and |<10|D_z|00>| = |<11|D_+|00>| / sqrt(2).
    return 2 * np.sqrt(harmonic_norm(1)) * abs(X) / np.sqrt(2)


def oscillator_strength(state_P, state_S, form=None, gauge="length"):
    """Absorption oscillator strength S -> P, 2 dE |<10|D_z|00>|^2, in either gauge."""
    d = reduced_dipole(state_P, state_S, form, gauge)
    return 2 * abs(state_P.energy - state_S.energy) * d**2
