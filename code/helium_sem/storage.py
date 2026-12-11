"""Store and reload eigenstates, so that figures can be redrawn without solving."""

import numpy as np

from .lines import Line
from .operators import Problem, System
from .state import State


def pack(state, prefix):
    """Arrays describing a state, with keys starting with ``prefix``."""
    p = state.problem
    s = p.system
    return {
        f"{prefix}_u_edges": np.array(p.line_u.edges),
        f"{prefix}_u_degrees": np.array(p.line_u.degrees),
        f"{prefix}_v_edges": np.array(p.line_v.edges),
        f"{prefix}_v_degrees": np.array(p.line_v.degrees),
        f"{prefix}_system": np.array([s.Z, s.M, s.m]),
        f"{prefix}_symmetry": np.array([p.exchange, p.J]),
        f"{prefix}_vector": state.vector,
        f"{prefix}_energy": np.array(state.energy),
    }


def unpack(data, prefix):
    """Rebuild a State from the arrays written by ``pack``."""
    Z, M, m = data[f"{prefix}_system"]
    exchange, J = (int(x) for x in data[f"{prefix}_symmetry"])
    problem = Problem(
        Line(tuple(data[f"{prefix}_u_edges"]), tuple(int(x) for x in data[f"{prefix}_u_degrees"])),
        Line(tuple(data[f"{prefix}_v_edges"]), tuple(int(x) for x in data[f"{prefix}_v_degrees"])),
        system=System(float(Z), float(M), float(m)),
        exchange=exchange,
        J=J,
    )
    return State(problem, data[f"{prefix}_vector"], float(data[f"{prefix}_energy"]))
