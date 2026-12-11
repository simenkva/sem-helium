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
"""

import numpy as np

from .operators import _mul, assemble, harmonic_norm, harmonic_overlaps, weight_and_potential


def dipole_form(problem_P, problem_S):
    """Matrix K with X = c_P^T K c_S = int W sum_a A[a][1] G_a F d^3q."""
    if problem_P.J != 1 or problem_S.J != 0:
        raise ValueError("need a J = 1 problem and a J = 0 problem")
    if (problem_P.line_u, problem_P.line_v) != (problem_S.line_u, problem_S.line_v):
        raise ValueError("both problems must use the same lines")
    if problem_P.exchange != problem_S.exchange:
        return None  # the dipole operator conserves the exchange symmetry
    W, _ = weight_and_potential(problem_S.system.Z)
    A = harmonic_overlaps(1)
    forms = {(a, 0): [(_mul(W, A[a][1]), None, None)] for a in range(2)}
    return assemble(forms, problem_P.moments(kmax=4), problem_P.symmetrizers,
                    problem_S.symmetrizers)


def reduced_dipole(state_P, state_S, form=None):
    """|<Psi_10| D_z |Psi_00>| for vectors normalized as c^T M c = 1."""
    form = dipole_form(state_P.problem, state_S.problem) if form is None else form
    X = state_P.vector @ (form @ state_S.vector)
    # <Psi_11| r_+ |Psi_00> = sqrt(c_1) X, and |<10|D_z|00>| = |<11|D_+|00>| / sqrt(2).
    return 2 * np.sqrt(harmonic_norm(1)) * abs(X) / np.sqrt(2)


def oscillator_strength(state_P, state_S, form=None):
    """Absorption oscillator strength S -> P in the length form, 2 dE |<10|D_z|00>|^2."""
    d = reduced_dipole(state_P, state_S, form)
    return 2 * abs(state_P.energy - state_S.energy) * d**2
