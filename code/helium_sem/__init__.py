"""Spectral elements in perimetric coordinates for helium-like three-body systems.

Implements the chapters ``perimetric.qmd`` and ``elements.qmd`` of the book.
"""

from .body import BodyProblem
from .lines import Line, graded_line
from .operators import HELIUM, HELIUM4, HYDRIDE, LITHIUM_ION, POSITRONIUM_ION, Problem, System
from .propagation import Absorber, CrankNicolson, LaserProblem, Pulse
from .solver import Solution, solve

__all__ = [
    "HELIUM", "HELIUM4", "HYDRIDE", "LITHIUM_ION", "POSITRONIUM_ION",
    "Absorber", "BodyProblem", "CrankNicolson", "LaserProblem", "Line", "Problem", "Pulse", "Solution",
    "System", "graded_line", "solve",
]
