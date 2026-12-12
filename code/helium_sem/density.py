"""Densities of a state over several J in the body frame, on a uniform lattice.

A state Psi = sum_J sum_K conj(D^J_0K(Omega)) Phi_JK of ``LaserProblem`` has, after
the angular integrals, the probability density in perimetric coordinates

    rho_J(u, v, w) = sum_K m_K W h^2K |chi_JK(u, v, w)|^2,    Phi_JK = h^K chi_JK,

with W = r12 r1 r2, h^2 = 4 u v w (u + v + w)/(v + w)^2, m_0 = 1 and m_K = 2 for K > 0:
the integrand of the mass matrix (``body.scalar_forms``). It integrates to the
population c_J^H M_J c_J of the block.

``densities`` evaluates rho_J on a uniform lattice of spacing ``spacing`` in u, v and
w, three tensor contractions per channel, and reduces it to

    rho(r1, r2)   the two-electron radial density, r1 = u + w, r2 = u + v;
    D(r)          the density of r1 (of either electron: the state is symmetric);
    I(s)          the density of r12 = v + w (the intracule);
    rho(v, w)     the density in the (v, w) plane, integrated over u;

per J, each normalized to the population of its block, and the probabilities of
the regions inside and outside a radius: both electrons within it (bound and
excited), one beyond it (single ionization), and both beyond it (double).
Every line integral uses the trapezoidal rule on the lattice, with half weights
where the line leaves the domain: at u = 0 and the cutoff in u, and at v = 0 or
w = 0 and the cutoff in v, w, where the density does not vanish (W = r12 r1 r2).
The error is then of second order in the spacing. The densities are pointwise
values, unlike the nodal maps of ``scripts/hhg.py``.
"""

import numpy as np
from numpy.polynomial.polynomial import polygrid3d

from .operators import weight_and_potential


def _trapezoid(n, h):
    w = np.full(n, h)
    w[[0, -1]] = h / 2
    return w


def densities(blocks, c, spacing=0.1, radius=10.0, offsets=None):
    """Densities of the state c over ``blocks`` (one ``BodyProblem`` per J; see above).

    ``offsets`` are the starts of the blocks in c (default: consecutive). Returns a
    dict of arrays, the first axis J: r, rho12 (J, r1, r2), radial (J, r),
    intracule (J, s), vw (J, v, w), norm (J), regions (J, 3) for (both within
    ``radius``, one beyond, both beyond), and the lattices u, v and s. The norm is
    the trapezoidal integral of rho_J over the lattice; the regions are scaled to
    add up to it.
    """
    lu, lv = blocks[0].line_u, blocks[0].line_v
    system = blocks[0].system
    if offsets is None:
        offsets = np.cumsum([0] + [p.size for p in blocks])
    u = np.arange(0, lu.cutoff + spacing / 2, spacing)
    v = np.arange(0, lv.cutoff + spacing / 2, spacing)
    nu_, nv_ = u.size, v.size
    Bu, Bv = lu.evaluate(u)[0], lv.evaluate(v)[0]
    weight_u = _trapezoid(nu_, spacing)
    edge_v = np.zeros(nv_, bool)
    edge_v[[0, -1]] = True
    edge_vw = edge_v[:, None] | edge_v[None, :]  # v or w at an end of its line
    edge_u = np.zeros(nu_, bool)
    edge_u[[0, -1]] = True
    volume = np.einsum("i,j,k->ijk", weight_u, _trapezoid(nv_, spacing), _trapezoid(nv_, spacing))

    # The mass weight per channel K, on the lattice.
    W = polygrid3d(u, v, v, weight_and_potential(system.Z)[0])
    U, V, Wc = u[:, None, None], v[None, :, None], v[None, None, :]
    R2 = (V + Wc) ** 2
    h2 = np.divide(4 * U * V * Wc * (U + V + Wc), R2, out=np.zeros(W.shape), where=R2 > 0)
    del U, V, Wc, R2

    r = np.arange(nu_ + nv_ - 1) * spacing
    out = dict(r=r, u=u, v=v, rho12=[], radial=[], intracule=[], vw=[], norm=[], regions=[])
    n = lv.size
    inside = r <= radius
    for J, p in enumerate(blocks):
        cJ = np.asarray(c[offsets[J] : offsets[J + 1]]).reshape(lu.size, -1)
        rho = np.zeros(W.shape)
        for a, (S, K) in enumerate(zip(p.symmetrizers, p.channels)):
            lo, hi = p.channel_offsets[a], p.channel_offsets[a + 1]
            coef = (S @ cJ[:, lo:hi].T).T.reshape(lu.size, n, n)
            chi = np.tensordot(coef, Bv, axes=([2], [1]))           # (i, j, w)
            chi = np.tensordot(chi, Bv, axes=([1], [1]))            # (i, w, v)
            chi = np.tensordot(Bu, chi, axes=([1], [0]))            # (u, w, v)
            chi = chi.transpose(0, 2, 1)                            # (u, v, w)
            rho += (1 if K == 0 else 2) * W * h2**K * np.abs(chi) ** 2
            del chi
        vw = np.tensordot(weight_u, rho, axes=1)
        # rho12: lines u -> (u, r2 - u, r1 - u); half weight where one ends.
        rho12 = np.zeros((r.size, r.size))  # [r2, r1] while summing over u
        for i in range(nu_):
            half = edge_vw | edge_u[i]
            rho12[i : i + nv_, i : i + nv_] += spacing * np.where(half, 0.5, 1.0) * rho[i]
        rho12 = rho12.T  # [r1, r2]
        s = np.add.outer(np.arange(nv_), np.arange(nv_)).ravel()
        line_weight = spacing * np.where(edge_vw, 0.5, 1.0).ravel()
        intracule = np.bincount(s, weights=vw.ravel() * line_weight, minlength=2 * nv_ - 1)
        radial = rho12.sum(axis=1) * spacing
        cell = spacing**2
        both_in = rho12[np.ix_(inside, inside)].sum() * cell
        both_out = rho12[np.ix_(~inside, ~inside)].sum() * cell
        total = float(np.sum(volume * rho))
        rest = rho12.sum() * cell
        both_in, both_out = both_in * total / rest, both_out * total / rest
        out["rho12"].append(rho12)
        out["radial"].append(radial)
        out["intracule"].append(intracule)
        out["vw"].append(vw)
        out["norm"].append(total)
        out["regions"].append((both_in, total - both_in - both_out, both_out))
    for key in ("rho12", "radial", "intracule", "vw", "norm", "regions"):
        out[key] = np.array(out[key])
    out["s"] = np.arange(2 * nv_ - 1) * spacing
    return out
