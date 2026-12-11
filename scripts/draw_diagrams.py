"""Diagrams that need no stored data: spectrum, octant, element line, cusps, channels."""

import sys

import numpy as np

from bookstyle import (BLUE, BLUES, GREEN, GREENS, GRID, INK, MUTED, ORANGE, ORANGES, ROOT,
                       SERIES, arrow, canvas, electron, label, nucleus, plt, save, tint)

sys.path.insert(0, str(ROOT / "code"))
from helium_sem.lines import Line, lagrange, lobatto, radau_right  # noqa: E402

# -- energy levels ----------------------------------------------------------------

LEVELS = {
    "$^1S$": [-2.903724, -2.145974, -2.061272, -2.033587, -2.021177],
    "$^3S$": [-2.175229, -2.068689, -2.036512, -2.022619],
    "$^1P^o$": [-2.123843, -2.055146, -2.031070],
    "$^3P^o$": [-2.133164, -2.058081, -2.032324],
}
DOUBLY = [("$2s^2\\,^1S$", -0.7779), ("$2s2p\\,^3P^o$", -0.7605), ("$2s2p\\,^1P^o$", -0.6931)]


def spectrum():
    fig, ax = plt.subplots(figsize=(9.6, 6.0))
    ax.grid(False)
    ax.axhspan(-2.0, 0.0, color=tint(BLUES[0], 0.35), lw=0)
    ax.axhspan(0.0, 0.25, color=tint(ORANGES[0], 0.45), lw=0)
    for n in range(1, 6):
        e = -2.0 / n**2
        ax.axhline(e, color=BLUES[2], lw=1.0, ls=(0, (4, 3)) if n > 1 else "-")
        if n <= 2:
            ax.text(6.95, e + 0.02, f"He$^+(n={n})$", va="bottom", ha="right", fontsize=11,
                    color=BLUES[3])
    for i, (name, levels) in enumerate(LEVELS.items()):
        x = 0.6 + i * 1.1
        for k, e in enumerate(levels):
            ax.plot([x - 0.38, x + 0.38], [e, e], color=ORANGES[2], lw=2.2,
                    solid_capstyle="butt")
        ax.text(x, -3.05, name, ha="center", va="top", fontsize=13)
    ax.annotate("$1s^2$, $-2.9037$", (0.98, -2.9037), (1.35, -2.75), fontsize=11,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.annotate("$1s\\,n\\ell$ Rydberg series\nbelow $-2$", (4.2, -2.08), (4.7, -2.6),
                fontsize=11, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    for j, (name, e) in enumerate(DOUBLY):
        x = 5.2
        ax.plot([x - 0.38, x + 0.38], [e, e], color=GREENS[3], lw=2.2, solid_capstyle="butt")
        y = -0.88 + 0.13 * j
        ax.plot([x + 0.4, x + 0.6], [e, y], color=MUTED, lw=0.7)
        ax.text(x + 0.65, y, name, va="center", fontsize=11)
    ax.text(3.0, -1.25, "single-ionization continuum: He$^+$ + e$^-$", ha="center",
            fontsize=12, color=BLUES[3])
    ax.text(3.0, 0.12, "double-ionization continuum: He$^{2+}$ + 2e$^-$", ha="center",
            fontsize=12, color=ORANGES[3])
    ax.text(5.2, -1.0, "doubly excited\n(autoionizing)", ha="center", va="top", fontsize=11,
            color=GREENS[4])
    ax.set_xlim(0, 7.0)
    ax.set_ylim(-3.2, 0.25)
    ax.set_xticks([])
    ax.set_ylabel("energy ($E_\\mathrm{h}$)")
    ax.spines["bottom"].set_visible(False)
    save(fig, "spectrum")


# -- perimetric octant ----------------------------------------------------------

def octant():
    fig, ax = canvas(1000, 640)
    O = np.array([500.0, 300.0])
    e = {"u": np.array([0.0, 1.0]), "v": np.array([-0.87, -0.5]), "w": np.array([0.87, -0.5])}
    L = 250

    def P(u, v, w):
        return O + L * (u * e["u"] + v * e["v"] + w * e["w"])

    faces = {"u": (P(0, 0, 0), P(0, 1, 0), P(0, 1, 1), P(0, 0, 1)),
             "v": (P(0, 0, 0), P(1, 0, 0), P(1, 0, 1), P(0, 0, 1)),
             "w": (P(0, 0, 0), P(1, 0, 0), P(1, 1, 0), P(0, 1, 0))}
    shades = {"u": tint(BLUES[0], 0.30), "v": tint(ORANGES[0], 0.25), "w": tint(ORANGES[0], 0.25)}
    for k, poly in faces.items():
        ax.add_patch(plt.Polygon(poly, closed=True, fc=shades[k], ec="none", zorder=1))
    names = {"u": "$u$:  $r_{12}=0$", "v": "$v$:  $r_1=0$", "w": "$w$:  $r_2=0$"}
    for k in "uvw":
        end = O + 1.12 * L * e[k]
        arrow(ax, O, end, color=INK, width=2.0, head=16)
        off = {"u": (0, 22), "v": (-20, -18), "w": (20, -18)}[k]
        label(ax, end[0] + off[0], end[1] + off[1], names[k], size=15,
              ha={"u": "center", "v": "right", "w": "left"}[k])
    label(ax, O[0] - 14, O[1] + 14, "triple\ncoalescence", size=12, ha="right", va="bottom",
          color=MUTED)
    ax.plot(*O, "o", color=GREENS[3], ms=8, zorder=5)

    def triangle(cx, cy, pts, scale=1.0):
        """pts: positions of (N, e1, e2) in a local frame, drawn with balls."""
        pts = [np.array([cx, cy]) + scale * np.array(p) for p in pts]
        ax.plot([pts[0][0], pts[1][0], pts[2][0], pts[0][0]],
                [pts[0][1], pts[1][1], pts[2][1], pts[0][1]], color=MUTED, lw=1.0, zorder=5)
        nucleus(ax, *pts[0], radius=8, text="")
        electron(ax, *pts[1], radius=6, text="")
        electron(ax, *pts[2], radius=6, text="")
        return pts

    # axes: binary coalescences
    triangle(*(P(0.55, 0, 0) + [40, 0]), [(0, -18), (-6, 18), (6, 18)])
    label(ax, *(P(0.55, 0, 0) + [62, 0]), "electrons meet", size=11.5, ha="left", color=MUTED)
    triangle(*(P(0, 0.62, 0) + [-10, -38]), [(-16, 0), (-16, 0), (22, 0)])
    label(ax, *(P(0, 0.62, 0) + [-10, -62]), "electron 1 at nucleus", size=11.5, color=MUTED)
    triangle(*(P(0, 0, 0.62) + [10, -38]), [(16, 0), (-22, 0), (16, 0)])
    label(ax, *(P(0, 0, 0.62) + [10, -62]), "electron 2 at nucleus", size=11.5, color=MUTED)
    # faces: collinear configurations
    triangle(*P(0, 0.62, 0.62), [(0, 0), (22, 0), (-22, 0)])
    label(ax, *(P(0, 0.62, 0.62) + [0, -22]), "face $u=0$: e – N – e", size=11.5, color=MUTED)
    triangle(*P(0.62, 0, 0.62), [(-24, 0), (24, 0), (4, 0)])
    label(ax, *(P(0.62, 0, 0.62) + [0, -22]), "face $v=0$", size=11.5, color=MUTED)
    triangle(*P(0.62, 0.62, 0), [(24, 0), (-4, 0), (-24, 0)])
    label(ax, *(P(0.62, 0.62, 0) + [0, -22]), "face $w=0$", size=11.5, color=MUTED)
    # interior point
    label(ax, 860, 560, "interior: a proper triangle", size=12, color=MUTED)
    triangle(860, 500, [(0, -24), (-26, 18), (30, 10)])
    label(ax, 140, 590, "exchange: $v \\leftrightarrow w$", size=13, color=GREENS[4])
    save(fig, "perimetric-octant")


# -- one line of elements ---------------------------------------------------------

def element_line():
    line = Line((0, 0.008, 0.04, 0.2, 1, 3, 8), (3, 3, 5, 7, 8, 8))
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.4), gridspec_kw=dict(height_ratios=[1, 1, 2.2]))
    for ax, (lo, hi), title in ((axes[0], (0, 8.3), "the whole line"),
                                (axes[1], (0, 0.26), "near zero, magnified 32×")):
        ax.grid(False)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-1, 1)
        ax.axhline(0, color=MUTED, lw=1)
        for x in line.edges:
            ax.plot([x, x], [-0.5, 0.5], color=BLUES[2], lw=1.4)
        nodes = line.nodes()
        first = nodes[: line.degrees[0]]
        ax.plot(nodes, 0 * nodes, "o", color=ORANGES[2], ms=5.5, zorder=5)
        ax.plot(first, 0 * first, "o", color=GREENS[3], ms=5.5, zorder=6)
        ax.plot(line.cutoff, 0, "o", mfc="white", mec=ORANGES[2], ms=6.5, zorder=6)
        ax.set_title(title, fontsize=12.5)
    axes[1].text(0.003, 0.62, "Radau nodes", color=GREENS[4], fontsize=11)
    axes[0].text(4.2, 0.62, "Lobatto nodes", color=ORANGES[3], fontsize=11)
    axes[0].text(8.0, -0.85, "deleted", color=MUTED, fontsize=10.5, ha="center")
    ax = axes[2]
    x = np.linspace(0, 1.0, 1500)
    val, _ = line.evaluate(x)
    for i, idx in enumerate((0, 2, 3, 5, 8, 10, 13, 17)):
        color = SERIES[i % 3]
        ax.plot(x, val[:, idx], color=color, lw=1.6)
    for xe in line.edges:
        if xe <= 1.0:
            ax.axvline(xe, color=GRID, lw=1.0, zorder=0)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("$x$ (bohr)")
    ax.set_ylabel("$\\phi_i(x)$")
    ax.set_title("some nodal basis functions on $[0,1]$", fontsize=12.5)
    fig.tight_layout()
    save(fig, "element-line")


# -- cusp in coordinates ----------------------------------------------------------

def cusp_coordinates():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.linspace(-2, 2, 801)
    a.plot(x, np.exp(-2 * np.abs(x)), color=ORANGE)
    a.set_xlabel("position along a line through the nucleus (bohr)")
    a.set_ylabel("$e^{-2|\\mathbf{x}|}$")
    r = np.linspace(0, 2, 401)
    b.plot(r, np.exp(-2 * r), color=INK, lw=3.2, alpha=0.25, label="$e^{-2r_1}$")
    for p, color in zip((2, 3, 4), SERIES):
        nodes = 1 - np.cos(np.linspace(0, np.pi, p + 1))
        val, _ = lagrange(nodes, r)
        b.plot(r, val @ np.exp(-2 * nodes), color=color, lw=1.6, label=f"degree {p}")
    b.set_xlabel("$r_1$ (bohr)")
    b.legend()
    fig.tight_layout()
    save(fig, "cusp-coordinates")


# -- x^2 log x ------------------------------------------------------------------

def _interp_error(edges, degrees, f, xs):
    line = Line(tuple(edges), tuple(degrees))
    # keep the node at the cutoff: interpolate on all nodes including the last one
    nodes = np.r_[line.nodes(), line.cutoff]
    vals = np.zeros((xs.size, nodes.size))
    for c in range(line.n_cells):
        a_, b_ = line.edges[c : c + 2]
        at = (xs >= a_) & (xs <= b_)
        v, _ = lagrange(line.reference_nodes(c), 2 * (xs[at] - a_) / (b_ - a_) - 1)
        vals[np.ix_(np.flatnonzero(at), line.dofs(c))] = v
    return vals @ f(nodes) - f(xs), nodes.size - 1


def log_approximation():
    f = lambda x: np.where(x > 0, x**2 * np.log(np.where(x > 0, x, 1)), 0.0)  # noqa: E731
    xs = np.r_[np.geomspace(1e-12, 1e-3, 400), np.linspace(1e-3, 1, 2000)]
    one, geo = [], []
    for p in range(2, 41):
        err, n = _interp_error((0, 1), (p,), f, xs)
        one.append((n, abs(err).max()))
    for L in range(1, 14):
        edges = [0.0] + [0.2**k for k in range(L, -1, -1)]
        degrees = [2 + i for i in range(L + 1)]
        err, n = _interp_error(edges, degrees, f, xs)
        geo.append((n, abs(err).max()))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))
    e1, n1 = _interp_error((0, 1), (20,), f, xs)
    edges = [0.0] + [0.2**k for k in range(5, -1, -1)]
    e2, n2 = _interp_error(edges, [2 + i for i in range(6)], f, xs)
    a.loglog(xs, abs(e1) + 1e-18, color=SERIES[1], lw=1.4, label=f"one element, {n1} nodes")
    a.loglog(xs, abs(e2) + 1e-18, color=SERIES[0], lw=1.4, label=f"geometric, {n2} nodes")
    a.set_ylim(1e-12, 1e-2)
    a.set_xlim(1e-10, 1)
    a.set_xlabel("$x$")
    a.set_ylabel("|interpolation error|")
    a.legend(fontsize=10.5, loc="lower right")
    b.semilogy(*np.array(one).T, "o-", color=SERIES[1], ms=4, label="one element")
    b.semilogy(*np.array(geo).T, "o-", color=SERIES[0], ms=4, label="geometric, $\\sigma=0.2$")
    b.set_xlabel("number of nodes")
    b.set_ylabel("maximum error")
    b.legend()
    fig.tight_layout()
    save(fig, "log-approximation")


# -- channels in the octant -------------------------------------------------------

def channels():
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.grid(False)
    Lb, a0, strip = 60, 46, 9
    ax.add_patch(plt.Rectangle((a0, 0), Lb - a0, Lb, fc=tint(MUTED, 0.18), lw=0))
    ax.add_patch(plt.Rectangle((0, a0), a0, Lb - a0, fc=tint(MUTED, 0.18), lw=0))
    ax.add_patch(plt.Rectangle((0, 0), strip, a0, fc=tint(ORANGES[0], 0.55), lw=0))
    ax.add_patch(plt.Rectangle((0, 0), a0, strip, fc=tint(ORANGES[0], 0.55), lw=0))
    t = np.linspace(0, np.pi / 2, 50)
    ax.add_patch(plt.Polygon(np.c_[np.r_[0, 7 * np.cos(t)], np.r_[0, 7 * np.sin(t)]],
                             fc=BLUES[2], lw=0, alpha=0.85))
    ax.text(1.0, 1.4, "bound", color="white", fontsize=12)
    ax.text(26, 3.5, "single ionization:\nelectron 1 free ($w$ large)", ha="center",
            va="center", fontsize=11.5)
    ax.text(4.5, 27, "single ionization:\nelectron 2 free ($v$ large)", ha="center",
            va="center", fontsize=11.5, rotation=90)
    ax.text(28, 28, "double ionization", ha="center", fontsize=13, color=ORANGES[3])
    ax.text(53, 30, "absorber or\ncomplex scaling", ha="center", va="center", fontsize=11,
            rotation=90, color=MUTED)
    ax.plot([0, Lb], [0, Lb], color=GREENS[3], lw=1.2, ls=(0, (5, 4)))
    ax.text(40, 37, "exchange mirror", rotation=45, color=GREENS[4], fontsize=11)
    ax.set_xlim(0, Lb)
    ax.set_ylim(0, Lb)
    ax.set_xlabel("$w$ (bohr)")
    ax.set_ylabel("$v$ (bohr)")
    ax.set_aspect("equal")
    save(fig, "laser-channels")


# -- the body frame -----------------------------------------------------------------

def body_frame():
    fig, ax = canvas(1150, 620)
    # Left: the triangle in the plane of the page, body axes at the electron pair center.
    e1, e2, N = np.array([120.0, 380.0]), np.array([380.0, 170.0]), np.array([480.0, 330.0])
    C = (e1 + e2) / 2
    ax.plot(*np.array([e1, e2, N, e1]).T, color=GRID, lw=1.2, zorder=1)
    z = (e1 - e2) / np.linalg.norm(e1 - e2)          # z' along R
    x = np.array([-z[1], z[0]])
    if np.dot(x, N - C) < 0:                          # r has a positive x' component
        x = -x
    out = -x
    # R drawn beside the side it lies on, so that the z' axis can lie on the side itself.
    arrow(ax, e2 + 24 * out, e1 + 24 * out, color=ORANGES[3], width=2.4, head=16,
          shrink=(10, 10))
    label(ax, 300, 178, "$\\mathbf{R}=\\mathbf{x}_1-\\mathbf{x}_2$", size=15,
          color=ORANGES[4], ha="right")
    arrow(ax, C, N, color=BLUES[2], width=2.4, head=16, shrink=(0, 17))
    rd = (N - C) / np.linalg.norm(N - C)
    label(ax, *((C + N) / 2 + 20 * np.array([rd[1], -rd[0]])), "$\\mathbf{r}$", size=16,
          color=BLUES[3])
    for vec, name, off in ((z, "$z'$", 24 * x + 6 * z), (x, "$x'$", 16 * x - 14 * z)):
        end = C + 115 * vec
        arrow(ax, C, end, color=INK, width=1.6, head=13, zorder=6)
        label(ax, *(end + off), name, size=15)
    ax.plot(*C, "o", ms=15, mfc="white", mec=INK, mew=1.6, zorder=7)
    ax.plot(*C, "x", ms=8, mew=1.6, color=INK, zorder=8)
    label(ax, C[0] + 30, C[1] - 8, "$y'$", size=14, ha="left")
    # The angle theta between R and r, measured at the pair center.
    t0 = np.degrees(np.arctan2(rd[1], rd[0]))
    t1 = np.degrees(np.arctan2(z[1], z[0]))
    tt = np.radians(np.linspace(t0, t1, 60))
    ax.plot(C[0] + 52 * np.cos(tt), C[1] + 52 * np.sin(tt), color=GREENS[3], lw=1.8, zorder=5)
    tm = np.radians(0.5 * (t0 + t1) + 15)
    label(ax, C[0] + 72 * np.cos(tm), C[1] + 72 * np.sin(tm), "$\\theta$", size=15,
          color=GREENS[4])
    nucleus(ax, *N, radius=17)
    electron(ax, *e1, radius=13)
    electron(ax, *e2, radius=13)
    label(ax, e1[0] - 6, e1[1] + 30, "electron 1", size=12.5, color=MUTED)
    label(ax, e2[0] + 18, e2[1] - 30, "electron 2", size=12.5, color=MUTED)
    label(ax, N[0] + 4, N[1] + 32, "nucleus", size=12.5, color=MUTED)
    label(ax, 300, 90, "body frame along $\\mathbf{R}$: $z'\\parallel\\mathbf{R}$, "
          "$y'\\parallel\\mathbf{R}\\times\\mathbf{r}$ (into the page)", size=13.5)

    # Right: where each frame is undefined, in the perimetric octant.
    O = np.array([880.0, 330.0])
    e = {"u": np.array([0.0, 1.0]), "v": np.array([-0.87, -0.5]), "w": np.array([0.87, -0.5])}
    L = 170

    def P(u, v, w):
        return O + L * (u * e["u"] + v * e["v"] + w * e["w"])

    faces = ((P(0, 0, 0), P(0, 1, 0), P(0, 1, 1), P(0, 0, 1)),
             (P(0, 0, 0), P(1, 0, 0), P(1, 0, 1), P(0, 0, 1)),
             (P(0, 0, 0), P(1, 0, 0), P(1, 1, 0), P(0, 1, 0)))
    for poly in faces:
        ax.add_patch(plt.Polygon(poly, closed=True, fc=tint(BLUES[0], 0.28), ec="none", zorder=1))
    for k in "uvw":
        arrow(ax, O, O + 1.12 * L * e[k], color=MUTED, width=1.3, head=12)
    label(ax, *(O + 1.12 * L * e["u"] + [0, 18]), "$u$", size=15)
    label(ax, *(O + 1.12 * L * e["v"] + [-14, -10]), "$v$", size=15)
    label(ax, *(O + 1.12 * L * e["w"] + [14, -10]), "$w$", size=15)
    ax.plot(*np.array([O, P(1.05, 0, 0)]).T, color=ORANGES[3], lw=5, zorder=3,
            solid_capstyle="butt")
    ax.plot(*np.array([O, P(0, 1.0, 1.0)]).T, color=GREENS[3], lw=5, zorder=3,
            solid_capstyle="butt")
    ax.plot(*np.array([O, P(0, 1.05, 0)]).T, color=BLUES[2], lw=5, zorder=3,
            solid_capstyle="butt")
    ax.plot(*O, "o", color=INK, ms=7, zorder=6)
    rows = [(tint(BLUES[0], 0.6), "faces: collinear shapes, every frame"),
            (ORANGES[3], "$\\mathbf{R}=0$ ($u$ axis): frame along $\\mathbf{R}$"),
            (GREENS[3], "$\\mathbf{r}=0$ ($u=0$, $v=w$): frame along $\\mathbf{r}$"),
            (BLUES[2], "$\\mathbf{x}_1=0$ ($v$ axis): frame along $\\mathbf{x}_1$")]
    for i, (color, text) in enumerate(rows):
        y = 130 - 28 * i
        ax.plot([640, 680], [y, y], color=color, lw=6 if i else 12, solid_capstyle="butt")
        label(ax, 692, y, text, size=12.5, ha="left")
    save(fig, "body-frame")


def main():
    body_frame()
    spectrum()
    octant()
    element_line()
    cusp_coordinates()
    log_approximation()
    channels()


if __name__ == "__main__":
    main()
