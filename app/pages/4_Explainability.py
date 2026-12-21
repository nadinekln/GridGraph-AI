import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common
import streamlit as st, numpy as np, pandas as pd
from _common import guard
from gridgraph.explainability.explain import explain
from gridgraph.feature_engineering.views import tabular
st.title("🔍 Explainability"); svc, g = guard(need_kg=True); f = svc.f
te = np.flatnonzero(f["split"] == "test"); default = st.session_state.get("obs_index", int(te[0]))
i = int(st.number_input("Observation index (global)", 0, len(f["y"]) - 1, int(default)))
gg = dict(f); from gridgraph.feature_engineering.views import node_transform; gg["X_node"] = node_transform(f["X_node"][:1]); names = tabular({**gg, "y": f["y"][:1], "G": f["G"][:1]}, "node")[1]
ex = explain(svc, g, i, names)
st.write(f"Observation **{ex['obs_id']}** — truth: {'failure ≤12 steps' if ex['true_label'] else 'no failure'}"); st.write("**Evidence summary:** " + " · ".join(ex["evidence_summary"]))
a, b = st.columns(2)
with a:
    st.subheader("1 · Model attribution (SHAP, XGBoost)")
    if "shap" in ex: st.dataframe(pd.DataFrame(ex["shap"]).round(4), use_container_width=True); st.caption("SHAP explains the statistical model only; it does not state physical cause.")
    st.subheader("Predictions"); st.dataframe(pd.DataFrame([{"model": m, **{k: v for k, v in d.items() if k != 'source'}} for m, d in ex["predictions"].items()]).round(4))
with b:
    st.subheader("2 · Graph context (SPARQL over the KG)")
    for n, r in ex["graph_context"].items():
        with st.expander(f"{n} ({len(r['rows'])} rows, {1000*r['seconds']:.1f} ms)"): st.dataframe(pd.DataFrame(r["rows"], columns=r["vars"])); st.code(r["query"], "sparql")
st.subheader("3 · Symbolic reasoning trace (Datalog)")
sy = ex["symbolic"]; st.write("Input facts (from KG component states):", ", ".join(sy["input_facts"]) or "none")
if not sy["proofs"]: st.info("No rule fired for this observation.")
for p in sy["proofs"]: 
    with st.expander(f"{p['conclusion']}   ⟸ {p['rule']}"): st.write("because:", p["because"]); st.write("topology facts:", p["topology_facts"]); st.code(sy["rules"][p["rule"]]["rule"]); st.caption(sy["rules"][p["rule"]]["doc"])
st.warning("Rules are heuristic topological/threshold patterns, not expert-validated, and graph adjacency does not establish physical causality.")
