# Spectral Elements for Helium in Perimetric Coordinates

A Quarto book and Python code for the helium atom and helium-like systems. The
wavefunction is written in the perimetric coordinates of the particle triangle and
discretized with tensor-product spectral elements: Gauss–Radau nodes in elements that
touch the coordinate planes (where the Coulomb singularities lie on the axes),
Gauss–Lobatto nodes elsewhere, and geometric grading toward the triple coalescence. No
cusp is imposed; it follows from the variational principle. Both the clamped nucleus
and the finite nuclear mass (pre-Born–Oppenheimer) are treated.

| Folder | Content |
|---|---|
| `chapters/`, `appendices/` | The book. Order and parts are set in `_quarto.yml` |
| `code/helium_sem/` | The solver package; tests in `code/tests/` |
| `scripts/` | Calculations and figures |
| `figures/` | Generated figures, and stored results in `figures/data/` |
| `docs/` | The rendered book, published with GitHub Pages |

## Preview and build

```sh
quarto preview
quarto render --to html      # writes docs/index.html
```

The rendered book in `docs/` is committed and served by GitHub Pages from the
`main` branch, folder `/docs`. To publish, render locally, then commit and push
`docs/`.

## Code

```sh
cd code && python -m pytest tests            # about one minute
python scripts/compute_eigenstates.py        # all results, about an hour, ~20 GB
python scripts/make_figures.py               # all figures from stored data
```

Requires NumPy, SciPy, Matplotlib, PyYAML, and pytest.

## Style

The styling (fonts, palette, light/dark themes) is the same as in the companion book on
H2+: `_brand.yml`, `styles.css`, `theme-colors.scss`, `mathjax-config.html`, and
`fonts/`. Edit the `theme-1` to `theme-15` aliases in `_brand.yml` to change the theme.
In the figures, blue stands for the nucleus, orange for the electrons and the laser
field, and green for electron correlation (`scripts/bookstyle.py`).
