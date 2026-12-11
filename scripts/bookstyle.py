"""Shared look of the book's figures.

Colors come from the palette in _brand.yml, which has three gradients that start at
vanilla-custard. Each gradient has a fixed meaning:

    BLUES    the nucleus and its coordinate lines
    ORANGES  the electrons and the laser field
    GREENS   electron correlation: the correlation hole, the electron-electron axis

Inside a gradient, light to dark orders a sequence. Every figure is saved as SVG on
white; the book inverts the images in dark mode (see styles.css).
"""

import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "helium-mpl"))

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
DATA = FIGURES / "data"

_palette = yaml.safe_load((ROOT / "_brand.yml").read_text())["color"]["palette"]


def slot(n):
    return _palette[_palette[f"theme-{n}"]]


INK, CUSTARD = slot(1), slot(5)
BLUES = [slot(n) for n in (4, 3, 2, 1)]  # light to dark
ORANGES = [slot(n) for n in (6, 7, 8, 9, 10)]
GREENS = [slot(n) for n in (15, 14, 13, 12, 11)]
BLUE, ORANGE, GREEN = slot(3), slot(8), slot(13)  # lines and labels in diagrams
# Data series. This triple stays distinguishable with color-vision deficiency.
SERIES = [slot(3), slot(8), slot(14)]
MUTED, GRID = "#5b666b", "#dfe3e4"


def gradient(colors, name, start="#ffffff"):
    return LinearSegmentedColormap.from_list(name, [start, *colors])


CMAP_BLUE = gradient(BLUES, "book-blue")
CMAP_ORANGE = gradient(ORANGES, "book-orange")
CMAP_GREEN = gradient(GREENS[1:], "book-green")
CMAP_DIVERGING = LinearSegmentedColormap.from_list(
    "book-diverging", [BLUES[2], BLUES[1], BLUES[0], "#ffffff", ORANGES[0], ORANGES[1], ORANGES[3]]
)

for _weight in ("Regular", "Medium", "Bold"):
    font_manager.fontManager.addfont(ROOT / f"fonts/Roboto-{_weight}.ttf")
plt.rcParams.update({
    "font.family": "Roboto", "font.size": 12.5, "mathtext.fontset": "stix",
    "svg.fonttype": "path", "svg.hashsalt": "helium", "savefig.dpi": 220,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.markersize": 7,
    "legend.frameon": False, "legend.fontsize": 12, "axes.titlesize": 14,
    "axes.titleweight": "medium", "axes.titlelocation": "left", "axes.titlepad": 10,
    "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
})


def canvas(width=1000, height=500):
    """One drawing surface in pixel-like units, without axes."""
    fig = plt.figure(figsize=(width / 100, height / 100))
    ax = fig.add_axes((0, 0, 1, 1), aspect="equal", xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    return fig, ax


def label(ax, x, y, text, size=14, color=INK, weight="regular", ha="center", va="center", **kw):
    return ax.text(x, y, text, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
                   zorder=kw.pop("zorder", 9), **kw)


def heading(ax, x, y, text, sub=None):
    label(ax, x, y, text, size=16.5, weight="medium")
    if sub:
        label(ax, x, y - 26, sub, size=12.5, color=MUTED)


def arrow(ax, start, end, color=INK, width=1.8, head=14, style="-|>", shrink=(0, 0), **kw):
    patch = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=head, color=color,
                            linewidth=width, shrinkA=shrink[0], shrinkB=shrink[1],
                            joinstyle="miter", zorder=kw.pop("zorder", 4), **kw)
    ax.add_patch(patch)
    return patch


def arc_arrow(ax, center, radius, start, stop, color=GREEN, width=2.2, head=14):
    """Circular arrow between two angles in degrees."""
    t = np.radians(np.linspace(start, stop, 80))
    x, y = center[0] + radius * np.cos(t), center[1] + radius * np.sin(t)
    ax.plot(x[:-6], y[:-6], color=color, lw=width, zorder=4)
    arrow(ax, (x[-12], y[-12]), (x[-1], y[-1]), color, width, head)


def ball(ax, x, y, radius, colors, text=None, size=14):
    """A particle shaded with a gradient, light at the upper left."""
    ramp = LinearSegmentedColormap.from_list("ball", colors)
    n = 22
    for i in range(n):
        s = 1 - i / n
        shift = 0.34 * radius * (1 - s)
        ax.add_patch(Circle((x - shift, y + shift), radius * s, color=ramp(i / (n - 1)), lw=0,
                            zorder=6))
    if text:
        label(ax, x, y - radius * 0.04, text, size=size, color="white", weight="bold", zorder=8)


def nucleus(ax, x, y, radius=17, text="+"):
    ball(ax, x, y, radius, [BLUES[2], BLUES[1]], text, size=radius * 0.95)


def electron(ax, x, y, radius=13, text="−"):
    ball(ax, x, y, radius, [ORANGES[3], ORANGES[1]], text, size=radius * 1.05)


def tint(color, amount):
    """Mix a color with white; amount 1 keeps the color."""
    return tuple(1 - amount * (1 - c) for c in to_rgb(color))



def save(fig, name):
    """Write figures/<name>.svg, and a PNG preview if HELIUM_PREVIEW names a folder."""
    fig.savefig(FIGURES / f"{name}.svg", metadata={"Date": None})
    preview = os.environ.get("HELIUM_PREVIEW")
    if preview:
        fig.savefig(Path(preview) / f"{name}.png", dpi=100)
    plt.close(fig)
