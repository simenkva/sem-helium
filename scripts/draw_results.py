"""Figures from stored data: convergence, corner, cusps, densities, wavefunctions, mesh."""

import json
import sys

import numpy as np

from bookstyle import (BLUES, CMAP_DIVERGING, DATA, GREENS, GRID, INK, MUTED, ORANGES, ROOT,
                       SERIES, gradient, plt, save)

sys.path.insert(0, str(ROOT / "code"))
from helium_sem.lines import Line  # noqa: E402
from helium_sem.storage import unpack  # noqa: E402

CMAP_WAVE = gradient(GREENS[1:], "wave")
FLOOR = 1e-15


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


# -- Hylleraas expansions -----------------------------------------------------------

def hylleraas_convergence():
    d = load("hylleraas")
    n = [r["terms"] for r in d["orders"]]
    e = [abs(r["error"]) for r in d["orders"]]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.loglog(n, e, "o-", color=SERIES[0], label="all terms with $n+2l+m\\leq N$")
    for key in ("one", "three", "six"):
        s = d["special"][key]
        ax.plot(s["terms"], abs(s["error"]), "o", color=INK, ms=6, zorder=5)
        ax.annotate(f"{s['terms']} term{'s' if s['terms'] > 1 else ''}",
                    (s["terms"], abs(s["error"])), (6, 6), textcoords="offset points",
                    fontsize=11)
    ax.set_xlabel("number of terms")
    ax.set_ylabel("energy error ($E_\\mathrm{h}$)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "hylleraas-convergence")


# -- ground-state convergence --------------------------------------------------------

LABELS = {"ungraded": "no grading", "graded1": "one geometric level",
          "graded2": "two geometric levels"}


def eigen_convergence():
    rows = load("convergence")
    best = load("properties")["He"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for color, mesh in zip(SERIES, LABELS):
        r = [x for x in rows if x["mesh"] == mesh]
        if not r:
            continue
        p = [x["p"] for x in r]
        n = [x["size"] for x in r]
        e = [max(abs(x["error"]), FLOOR) for x in r]
        a.semilogy(p, e, "o-", color=color, ms=5, label=LABELS[mesh])
        b.semilogy(np.cbrt(n), e, "o-", color=color, ms=5, label=LABELS[mesh])
    b.plot(np.cbrt(best["size"]), max(abs(best["error"]), FLOOR), "*", color=INK, ms=12,
           label="best mesh of the ground-state table")
    a.set_xlabel("degree $p$ in the elements of size $\\geq 1$ bohr")
    a.set_ylabel("energy error ($E_\\mathrm{h}$)")
    b.set_xlabel("(number of unknowns)$^{1/3}$")
    b.legend(fontsize=10.5, loc="lower left")
    fig.tight_layout()
    save(fig, "eigen-convergence")


# -- the corner ----------------------------------------------------------------------

def eigen_corner():
    d = load("corner")
    c_log = d["c_log"]
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    colors = [BLUES[1], BLUES[2], ORANGES[2], ORANGES[4]]
    for color, (key, curve) in zip(colors, d["curves"].items()):
        rho, res = np.array(curve["rho"]), np.array(curve["residual"])
        row = d["rows"][int(key)]
        ax.semilogx(rho, res, color=color,
                    label=f"{key} level{'s' if key != '1' else ''}, smallest element "
                          f"{row['smallest']:.3g}")
    h = d["curves"]["0"]["h"]
    # Fock asymptote through the most refined curve at rho = 0.05.
    rho, res = np.array(d["curves"]["3"]["rho"]), np.array(d["curves"]["3"]["residual"])
    i = np.argmin(abs(rho - 0.05))
    x = np.geomspace(1e-4, 0.8, 50)
    ax.semilogx(x, res[i] + c_log * h * np.log(x / rho[i]), color=INK, lw=1.2, ls=(0, (5, 3)),
                label="Fock: slope $c\\,h$ in $\\log\\varrho$")
    ax.set_xlabel("hyperradius $\\varrho$ along the ray $u=0$, $v=w$ (bohr)")
    ax.set_ylabel("$[F/F(0)-1-F_1]/\\varrho^2$")
    ax.set_ylim(-2.5, 6.5)
    ax.legend(fontsize=10, loc="upper right")
    fig.tight_layout()
    save(fig, "eigen-corner")


# -- cusps ----------------------------------------------------------------------------

def eigen_cusps():
    d = load("properties")
    x = np.array(d["cusp_axis"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.9))
    a.semilogy(x, np.abs(np.array(d["cusp_eN"]) + 2), color=SERIES[0])
    a.set_xlabel("$r_2$ on the axis $r_1=0$ (bohr)")
    a.set_ylabel("$|\\,\\partial_{r_1}F/F+2\\,|$")
    a.set_title("electron–nucleus, exact value $-2$", fontsize=12.5)
    b.semilogy(x, np.abs(np.array(d["cusp_ee"]) - 0.5), color=SERIES[1])
    b.set_xlabel("$r_1=r_2$ on the axis $r_{12}=0$ (bohr)")
    b.set_ylabel("$|\\,\\partial_{r_{12}}F/F-\\frac{1}{2}\\,|$")
    b.set_title("electron–electron, exact value $+\\frac{1}{2}$", fontsize=12.5)
    fig.tight_layout()
    save(fig, "eigen-cusps")


# -- Coulomb hole ----------------------------------------------------------------------

def coulomb_hole():
    d = load("properties")
    s = np.array(d["s"])
    I, Ihf = np.array(d["intracule"]), np.array(d["hf_intracule"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    a.plot(s, Ihf, color=SERIES[0], label="Hartree–Fock")
    a.plot(s, I, color=GREENS[3], label="correlated")
    a.set_xlabel("$r_{12}$ (bohr)")
    a.set_ylabel("probability density of $r_{12}$ (1/bohr)")
    a.legend()
    b.axhline(0, color=MUTED, lw=0.8)
    b.fill_between(s, I - Ihf, color=GREENS[2], alpha=0.35, lw=0)
    b.plot(s, I - Ihf, color=GREENS[3])
    b.set_xlabel("$r_{12}$ (bohr)")
    b.set_ylabel("correlated minus Hartree–Fock")
    fig.tight_layout()
    save(fig, "coulomb-hole")


# -- conditional density -----------------------------------------------------------------

def _hf_orbital():
    hf = np.load(DATA / "hartree_fock.npz")
    line = Line(tuple(hf["edges"]), tuple(int(p) for p in hf["degrees"]))
    c = hf["coefficients"]
    return lambda r: line.evaluate(np.minimum(r.ravel(), line.cutoff))[0] @ c


def conditional_density():
    gs = unpack(np.load(DATA / "ground_state.npz"), "gs")
    g = _hf_orbital()
    a1 = 0.6
    x = np.linspace(-2.5, 2.5, 241)
    X, Zc = np.meshgrid(x, x)
    r2 = np.hypot(X, Zc)
    r12 = np.hypot(X - a1, Zc)
    r1 = np.full_like(X, a1)
    F = gs(r12, r1, r2)
    P = F**2
    Phf = (g(r2) ** 2).reshape(X.shape)
    # normalize both on the plane, so that the difference shows the shape alone
    P /= P.sum()
    Phf /= Phf.sum()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.3), constrained_layout=True)
    vmax = max(P.max(), Phf.max())
    for ax, data, title in ((axes[0], Phf, "Hartree–Fock"), (axes[1], P, "correlated")):
        ax.imshow(data, extent=(x[0], x[-1], x[0], x[-1]), origin="lower",
                  cmap=gradient(ORANGES, "dens"), vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=12.5)
    diff = (P - Phf) / vmax
    m = abs(diff).max()
    im = axes[2].imshow(diff, extent=(x[0], x[-1], x[0], x[-1]), origin="lower",
                        cmap=CMAP_DIVERGING, vmin=-m, vmax=m)
    axes[2].set_title("difference", fontsize=12.5)
    fig.colorbar(im, ax=axes[2], shrink=0.8, label="relative to the peak density")
    for ax in axes:
        ax.grid(False)
        ax.plot(0, 0, "o", color=BLUES[2], ms=8)
        ax.plot(a1, 0, "o", mfc="white", mec=INK, ms=7)
        ax.set_xlabel("$x$ (bohr)")
    axes[0].set_ylabel("$z$ (bohr)")
    save(fig, "conditional-density")


# -- wavefunction maps with the mesh ---------------------------------------------------------

def _slice(ax, state, u0, lim, title, symmetric=False):
    v = np.linspace(0, lim, 301)
    V, W = np.meshgrid(v, v)
    F = state.perimetric(np.full_like(V, u0), V, W)
    F = F / abs(F).max()
    if symmetric:
        cs = ax.contourf(W, V, F, levels=np.linspace(-1, 1, 21), cmap=CMAP_DIVERGING)
    else:
        cs = ax.contourf(W, V, np.sign(F) * np.sqrt(abs(F)), levels=20, cmap=CMAP_DIVERGING,
                         vmin=-1, vmax=1)
    ax.contour(W, V, F, levels=[0], colors=INK, linewidths=1.0)
    edges = [e for e in state.problem.line_v.edges if e <= lim]
    for e in edges:
        ax.axvline(e, color="white", lw=0.6, alpha=0.8)
        ax.axhline(e, color="white", lw=0.6, alpha=0.8)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_title(title, fontsize=12.5)
    ax.set_xlabel("$w$ (bohr)")
    return cs


def _collinear(ax, state, lim, title):
    """r1 r2 F on the face u = 0, where w = r1 and v = r2 (nucleus between the electrons)."""
    x = np.linspace(0, lim, 321)
    R2, R1 = np.meshgrid(x, x, indexing="ij")
    G = R1 * R2 * state.perimetric(np.zeros_like(R1), R2, R1)
    G = G / abs(G).max()
    ax.contourf(R1, R2, np.sign(G) * np.sqrt(abs(G)), levels=np.linspace(-1, 1, 20),
                cmap=CMAP_DIVERGING)
    ax.contour(R1, R2, np.ma.masked_where(abs(G) < 1e-3, G), levels=[0], colors=INK,
               linewidths=1.0)
    for e in state.problem.line_v.edges:
        if 0 < e < lim:
            ax.axvline(e, color="white", lw=0.6, alpha=0.8)
            ax.axhline(e, color="white", lw=0.6, alpha=0.8)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_title(title, fontsize=12.5)
    ax.set_xlabel("$r_1$ (bohr)")


def wave_maps():
    gs = unpack(np.load(DATA / "ground_state.npz"), "gs")
    ex = np.load(DATA / "excited_states.npz")
    panels = [(gs, 4, "$1\\,^1S$"), (unpack(ex, "s2"), 16, "$2\\,^1S$"),
              (unpack(ex, "t2"), 16, "$2\\,^3S$"), (unpack(ex, "s3"), 32, "$3\\,^1S$")]
    fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.9), constrained_layout=True)
    for ax, (state, lim, title) in zip(axes, panels):
        _collinear(ax, state, lim, title)
    axes[0].set_ylabel("$r_2$ (bohr)")
    save(fig, "wave-maps")


def rotation_weights():
    d = load("rotation_weights")
    edges = np.array(d["edges"])
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), sharey=True)
    styles = {"r": dict(color=GREENS[3], label="frame along $\\mathbf{r}$"),
              "R": dict(color=ORANGES[3], label="frame along $\\mathbf{R}$", ls=(0, (5, 2)))}
    for ax, state, title in zip(axes, ("2 1P", "2 3P"), ("$2\\,^1P$", "$2\\,^3P$")):
        for axis, style in styles.items():
            prof = d[state][axis]["profile"]
            k1 = np.array(prof["1"]) + np.array(prof["-1"])
            total = sum(np.array(v) for v in prof.values())
            # Share of |K| = 1 among configurations with the outer electron beyond s.
            tail1, tail = np.cumsum(k1[::-1])[::-1], np.cumsum(total[::-1])[::-1]
            keep = tail > 1e-8 * tail[0]
            frac = 2 * d[state][axis]["fractions"]["1"]
            ax.semilogy(edges[:-1][keep], (tail1 / tail)[keep],
                        label=f"{style['label']}: {100 * frac:.1f} % in total",
                        **{k: v for k, v in style.items() if k != "label"})
        ax.set_title(title, fontsize=12.5)
        ax.set_xlabel("$s$: outer electron at $\\max(r_1,r_2)>s$ (bohr)")
        ax.set_xlim(0, 20)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.legend(fontsize=10.5, loc="upper right")
    axes[0].set_ylabel("share of the norm with $|K|=1$")
    fig.tight_layout()
    save(fig, "rotation-weights")


def mesh_figure():
    gs = unpack(np.load(DATA / "ground_state.npz"), "gs")
    corner = load("corner")
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    edges = (0, 0.008, 0.04, 0.2, 1, 3)
    n = len(edges) - 1
    fig = plt.figure(figsize=(11.5, 5.2))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    style = dict(color=BLUES[2], lw=0.6)
    # Element boundaries on the three coordinate planes, in element-index space.
    for a in range(n + 1):
        ax.plot([a, a], [0, 0], [0, n], **style)
        ax.plot([a, a], [0, n], [0, 0], **style)
        ax.plot([0, 0], [a, a], [0, n], **style)
        ax.plot([0, n], [a, a], [0, 0], **style)
        ax.plot([0, 0], [0, n], [a, a], **style)
        ax.plot([0, n], [0, 0], [a, a], **style)

    def cube(i, j, k, color, alpha):
        x0, y0, z0 = i, j, k
        corners = np.array([[x0 + dx, y0 + dy, z0 + dz] for dx in (0, 1) for dy in (0, 1)
                            for dz in (0, 1)])
        faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4],
                 [1, 3, 7, 5]]
        ax.add_collection3d(Poly3DCollection([corners[f] for f in faces], facecolor=color,
                                             edgecolor=INK, linewidths=0.4, alpha=alpha))

    for t in range(1, n):
        cube(t, 0, 0, ORANGES[1], 0.35)
        cube(0, t, 0, ORANGES[1], 0.35)
        cube(0, 0, t, ORANGES[1], 0.35)
    cube(0, 0, 0, GREENS[3], 0.8)
    ticks = np.arange(n + 1)
    labels = [f"{e:g}" for e in edges]
    for setter in (ax.set_xticks, ax.set_yticks, ax.set_zticks):
        setter(ticks)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_zticklabels(labels, fontsize=9)
    ax.set_xlabel("$u$")
    ax.set_ylabel("$v$")
    ax.set_zlabel("$w$")
    ax.view_init(elev=24, azim=40)
    ax.set_title("elements near the corner, one cell per element", fontsize=12.5)
    ax2 = fig.add_subplot(1, 2, 2)
    line = Line((0, 0.04, 0.2, 1, 3), (4, 6, 8, 8))
    nodes = line.nodes()
    first = line.degrees[0]
    V, W = np.meshgrid(nodes, nodes)
    radau = (V < line.edges[1]) | (W < line.edges[1])
    ax2.plot(W[~radau], V[~radau], ".", color=ORANGES[2], ms=3.5)
    ax2.plot(W[radau], V[radau], ".", color=GREENS[3], ms=3.5)
    for e in line.edges:
        ax2.axvline(e, color=BLUES[2], lw=0.7)
        ax2.axhline(e, color=BLUES[2], lw=0.7)
    ax2.set_xscale("symlog", linthresh=0.05)
    ax2.set_yscale("symlog", linthresh=0.05)
    ax2.set_xlim(0, 3)
    ax2.set_ylim(0, 3)
    ax2.set_aspect("equal")
    ax2.grid(False)
    ax2.set_xlabel("$w$ (bohr), linear below 0.05")
    ax2.set_ylabel("$v$ (bohr)")
    ax2.set_title("nodes in a $(v,w)$ slice: Radau (green), Lobatto (orange)", fontsize=12.5)
    fig.tight_layout()
    save(fig, "mesh")


def main():
    for f in (hylleraas_convergence, eigen_convergence, eigen_corner, eigen_cusps, coulomb_hole,
              conditional_density, wave_maps, mesh_figure, rotation_weights):
        try:
            f()
        except FileNotFoundError as err:
            print(f"skipped {f.__name__}: {err}")


if __name__ == "__main__":
    main()
