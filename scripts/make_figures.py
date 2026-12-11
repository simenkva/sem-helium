"""Draw every figure of the book from stored data.

    python scripts/make_figures.py

The data come from compute_eigenstates.py (see its docstring).
"""

import draw_diagrams
import draw_results

if __name__ == "__main__":
    draw_diagrams.main()
    draw_results.main()
