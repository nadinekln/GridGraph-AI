import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common
import streamlit as st, numpy as np, pandas as pd
from _common import guard
st.title("🤖 AI Prediction"); svc, _ = guard(); f = svc.f
split = st.selectbox("Split", ["test", "val", "train"]); ids = np.flatnonzero(f["split"] == split)
i = int(ids[st.number_input("Observation # within split", 0, len(ids) - 1, 0)]); st.session_state["obs_index"] = i
st.write(f"Observation id **{int(f['obs_id'][i])}**, episode {int(f['episode_id'][i])}, step {int(f['step'][i])}  |  ground truth: **{'FAILURE within 12 steps' if f['y'][i] else 'no failure within 12 steps'}**")
pr = svc.predict_obs(i); df = pd.DataFrame([{"model": m, "P(failure ≤12 steps)": v["p"], "decision threshold": v["thr"], "predicted": "FAILURE" if v["label"] else "ok", "source": v["source"]} for m, v in pr.items()])
st.dataframe(df.round(4), use_container_width=True); st.bar_chart(df.set_index("model")["P(failure ≤12 steps)"])
st.caption("Probabilities are model outputs, not guarantees. Thresholds maximise F1 on the validation split. Stacked fusion / RF / GAT are stored outputs of the seed-0 training run (test/val/train rows).")
