"""Rule base for grid-stress reasoning.

IMPORTANT (research integrity): the rules below are *topological/threshold patterns*
over facts that are present in the data. They are NOT expert-validated and do not
assert physical causality. Two of the thresholds come from documented Grid2Op
mechanics (see below); the `near_limit` threshold (0.9) is a configurable heuristic.

Documented Grid2Op mechanics used (env parameters read from the environment):
  * rho = flow / thermal limit; rho >= 1.0 means the line is above its limit
    (SOFT_OVERFLOW_THRESHOLD = 1.0).
  * A line above its limit for more than NB_TIMESTEP_OVERFLOW_ALLOWED (= 2) consecutive
    steps is automatically disconnected (Grid2Op protection); `timestep_overflow` counts those steps.
"""
from __future__ import annotations
from typing import Dict, Any, List, Tuple
import numpy as np
from .datalog import Rule, Fact, Datalog

NB_TIMESTEP_OVERFLOW_ALLOWED = 2   # Grid2Op parameter of l2rpn_wcci_2022 (verified from env.parameters)

RULES: List[Rule] = [
    Rule("R1_overload_at_substation", ("overload_at_sub", "S", "L"), (("overload", "L"), ("line_at", "L", "S")),
         "A line above its thermal limit is attached to substation S."),
    Rule("R2_trip_risk", ("trip_risk", "L"), (("overload", "L"), ("at_overflow_limit", "L")),
         "Overloaded line that has already used up the allowed overflow steps (Grid2Op auto-disconnection rule)."),
    Rule("R3_co_stressed", ("co_stressed", "L1", "L2"),
         (("near_limit", "L1"), ("line_at", "L1", "S"), ("near_limit", "L2"), ("line_at", "L2", "S"), ("!=", "L1", "L2")),
         "Two near-limit lines share a substation."),
    Rule("R4a_stress_cluster_base", ("stress_cluster", "L1", "L2"), (("co_stressed", "L1", "L2"),),
         "Stress cluster: transitive closure of co-stress (base)."),
    Rule("R4b_stress_cluster_rec", ("stress_cluster", "L1", "L3"),
         (("stress_cluster", "L1", "L2"), ("co_stressed", "L2", "L3"), ("!=", "L1", "L3")),
         "Stress cluster: transitive closure of co-stress (recursive)."),
    Rule("R5_outage_adjacent_stress", ("exposed_stress", "L", "O"),
         (("out_of_service", "O"), ("line_at", "O", "S"), ("near_limit", "L"), ("line_at", "L", "S"), ("!=", "L", "O")),
         "A near-limit line shares a substation with a disconnected line (topological adjacency only)."),
    Rule("R6_stressed_substation", ("stressed_sub", "S"), (("co_stressed", "L1", "L2"), ("line_at", "L1", "S"), ("line_at", "L2", "S")),
         "Substation hosting two co-stressed lines."),
    Rule("R7_cascade_exposure_substation", ("exposed_sub", "S"), (("exposed_stress", "L", "O"), ("line_at", "L", "S")),
         "Substation attached to a line that is near limit and adjacent to an outage."),
]
SYMBOLIC_GLOBAL_NAMES = ["sym_n_overload_at_sub", "sym_n_trip_risk", "sym_n_co_stressed_pairs", "sym_max_cluster_size",
                         "sym_n_exposed_stress", "sym_n_stressed_sub", "sym_n_exposed_sub"]
SYMBOLIC_NODE_NAMES = ["sym_overload_at_sub", "sym_trip_risk_sub", "sym_stressed_sub", "sym_exposed_sub", "sym_in_cluster"]


def line_at_facts(line_to_subs: Dict[int, Tuple[int, int]]) -> List[Fact]:
    out = []
    for l, (a, b) in line_to_subs.items():
        out.append(("line_at", l, a)); out.append(("line_at", l, b))
    return out


def observation_facts(rho: np.ndarray, status: np.ndarray, overflow: np.ndarray, near: float, over: float) -> List[Fact]:
    """Ground dynamic facts for ONE observation from the dense arrays (length n_line)."""
    f: List[Fact] = []
    for l in np.flatnonzero(status == 0): f.append(("out_of_service", int(l)))
    for l in np.flatnonzero((status == 1) & (rho >= near)): f.append(("near_limit", int(l)))
    for l in np.flatnonzero((status == 1) & (rho >= over)): f.append(("overload", int(l)))
    for l in np.flatnonzero((status == 1) & (overflow >= NB_TIMESTEP_OVERFLOW_ALLOWED)): f.append(("at_overflow_limit", int(l)))
    return f


def _cluster_sizes(pairs) -> int:
    """Largest number of distinct lines in one stress cluster."""
    nodes = {a for a, _ in pairs} | {b for _, b in pairs}
    return max((len({b for a2, b in pairs if a2 == a} | {a}) for a in nodes), default=0)


def features_from_result(res, n_sub: int, line_subs: Dict[int, Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray]:
    d = res.derived; g = np.zeros(len(SYMBOLIC_GLOBAL_NAMES), dtype=np.float32); nd = np.zeros((n_sub, len(SYMBOLIC_NODE_NAMES)), dtype=np.float32)
    g[0] = len(d.get("overload_at_sub", ())); g[1] = len(d.get("trip_risk", ())); g[2] = len(d.get("co_stressed", ())) / 2
    g[3] = _cluster_sizes({(f[1], f[2]) for f in d.get("stress_cluster", ())}); g[4] = len(d.get("exposed_stress", ()))
    g[5] = len(d.get("stressed_sub", ())); g[6] = len(d.get("exposed_sub", ()))
    for f in d.get("overload_at_sub", ()): nd[f[1], 0] = 1
    for f in d.get("trip_risk", ()):
        for s in line_subs[f[1]]: nd[s, 1] = 1
    for f in d.get("stressed_sub", ()): nd[f[1], 2] = 1
    for f in d.get("exposed_sub", ()): nd[f[1], 3] = 1
    for f in d.get("stress_cluster", ()):
        for s in line_subs[f[1]]: nd[s, 4] = 1
    return g, nd
