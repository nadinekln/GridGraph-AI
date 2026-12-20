"""Explanation layer. Three DISTINCT components are returned separately:
  1. model attribution  : SHAP values (TreeExplainer) of the XGBoost model        -> statistical, model-specific
  2. graph context      : facts retrieved from the RDF KG with SPARQL              -> descriptive, topological
  3. symbolic trace     : Datalog derivations (rule + supporting facts)           -> formal, deterministic given the facts
None of them asserts physical causality; rules are heuristic and not expert-validated."""
from __future__ import annotations
from typing import Dict, Any, List
import numpy as np
from rdflib import Graph
from gridgraph.knowledge_graph import queries as Q
from gridgraph.reasoning.datalog import Datalog
from gridgraph.reasoning import rules as R
from gridgraph.reasoning.kg_facts import observation_facts_from_kg, line_substations_from_kg

RULE_DOC = {r.name: {"rule": str(r), "doc": r.doc} for r in R.RULES}


def shap_top(model, x: np.ndarray, names: List[str], k: int = 10) -> List[Dict[str, Any]]:
    import shap
    ex = shap.TreeExplainer(model); v = ex.shap_values(x)
    v = np.asarray(v[1] if isinstance(v, list) else v)[0]; base = float(np.ravel(ex.expected_value)[-1])
    top = np.argsort(-np.abs(v))[:k]
    return [{"feature": str(names[j]), "value": float(x[0, j]), "shap": float(v[j])} for j in top] + [{"feature": "(base value, log-odds)", "value": None, "shap": base}]


def symbolic_trace(g: Graph, obs_id: int, topo=None) -> Dict[str, Any]:
    """Facts come from the KG (ComponentState nodes); static topology comes from the KG too."""
    topo = topo or line_substations_from_kg(g)
    facts = observation_facts_from_kg(g, obs_id); res = Datalog(R.RULES, R.line_at_facts(topo)).run(facts)
    def fmt(f): return f"{f[0]}({', '.join(map(str, f[1:]))})"
    proofs = []
    for head, (rule, support) in res.trace.items():
        if head[0] in ("trip_risk", "overload_at_sub", "co_stressed", "exposed_stress", "stressed_sub", "exposed_sub") and (head[0] != "co_stressed" or head[1] < head[2]):
            proofs.append({"conclusion": fmt(head), "rule": rule, "because": [fmt(s) for s in support if s[0] != "line_at"], "topology_facts": [fmt(s) for s in support if s[0] == "line_at"]})
    return {"input_facts": [fmt(f) for f in facts], "n_derived": {k: len(v) for k, v in res.derived.items()}, "proofs": proofs, "rules": RULE_DOC}


def explain(svc, g: Graph, i: int, xgb_names: List[str]) -> Dict[str, Any]:
    obs_id = int(svc.f["obs_id"][i]); out: Dict[str, Any] = {"obs_id": obs_id, "true_label": int(svc.f["y"][i]), "time_to_failure_steps": float(svc.f["ttf"][i])}
    out["predictions"] = svc.predict_obs(i)
    if svc._xgb is not None: out["shap"] = shap_top(svc._xgb, svc.xgb_features(i), xgb_names)
    ctx = {n: Q.run(g, n, obs=obs_id) for n in ("observation_component_states", "abnormal_components", "observation_events", "co_stressed_line_pairs_at_substation")}
    out["graph_context"] = ctx; out["symbolic"] = symbolic_trace(g, obs_id)
    out["evidence_summary"] = [f"{len(ctx['observation_component_states']['rows'])} non-nominal component states retrieved via SPARQL",
                               f"{len(ctx['observation_events']['rows'])} preceding injected events in the same episode (temporal order only)",
                               f"{len(out['symbolic']['proofs'])} symbolic conclusions derived by Datalog"]
    return out
