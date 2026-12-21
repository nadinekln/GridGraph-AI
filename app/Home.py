import _common  # noqa: F401  (sets sys.path)
import streamlit as st, numpy as np, pandas as pd, plotly.express as px
from _common import guard, results, static_tables, ROOT
st.set_page_config(page_title="GridGraph AI", layout="wide")
st.title("⚡ GridGraph AI — knowledge-driven anomaly detection in electrical networks")
st.caption("Data: Grid2Op `l2rpn_wcci_2022` environment simulated with a do-nothing agent (see docs/dataset_documentation.md). Label: game over within the next 12 steps (1 h).")
svc, _ = guard(); f = svc.f; T = static_tables()
c = st.columns(5); c[0].metric("Observations", f"{len(f['y']):,}"); c[1].metric("Episodes", f"{len(set(f['episode_id'])):,}"); c[2].metric("Positive rate", f"{f['y'].mean():.1%}")
c[3].metric("Substations / lines", f"{len(T['substations'])} / {len(T['lines'])}"); c[4].metric("Loads / generators", f"{len(T['loads'])} / {len(T['gens'])}")
l, r = st.columns(2)
with l:
    st.subheader("Split overview"); sp = pd.DataFrame({"split": f["split"], "y": f["y"]}).groupby("split").agg(observations=("y", "size"), positives=("y", "sum")); st.dataframe(sp)
    st.subheader("Anomaly / failure indicators"); rho = f["line"][:, :, 0]; st_ = f["line"][:, :, 1]
    st.write(pd.DataFrame({"indicator": ["obs with ≥1 line near limit (rho≥0.9)", "obs with ≥1 overloaded line (rho≥1)", "obs with ≥1 disconnected line", "obs labelled failure ≤12 steps"],
                           "share": [float((rho >= .9).any(1).mean()), float((rho >= 1).any(1).mean()), float((st_ == 0).any(1).mean()), float(f["y"].mean())]}).style.format({"share": "{:.1%}"}))
with r:
    st.subheader("Network statistics"); deg = pd.concat([T["lines"].sub_or, T["lines"].sub_ex]).value_counts()
    st.plotly_chart(px.histogram(deg, nbins=12, labels={"value": "substation degree"}, title="Degree distribution"), use_container_width=True)
st.subheader("Model performance (test split, mean ± std over seeds)")
p = ROOT / "reports" / "tables" / "exp1_3_main_comparison.csv"
if p.exists(): st.dataframe(pd.read_csv(p)[["model", "seeds", "pr_auc", "macro_f1", "recall", "precision", "brier", "ece"]], use_container_width=True)
else: st.warning("Run `python scripts/run_experiments.py` to generate the comparison table.")
st.subheader("Prediction statistics (seed 0, test split)")
te = np.flatnonzero(f["split"] == "test"); rows = []
for m, pr in svc.stored.items(): thr = svc.thresholds.get(m, .5); rows.append({"model": m, "mean probability": pr[te].mean(), "predicted positive rate": (pr[te] >= thr).mean(), "true positive rate": f["y"][te].mean()})
st.dataframe(pd.DataFrame(rows).round(4), use_container_width=True)
