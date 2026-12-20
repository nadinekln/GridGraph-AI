import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common
import streamlit as st, numpy as np, pandas as pd, plotly.graph_objects as go
from _common import guard, static_tables
st.title("🗺️ Grid Explorer"); svc, _ = guard(); f = svc.f; T = static_tables(); S, Ln = T["substations"], T["lines"]
ep = st.selectbox("Episode", sorted(set(f["episode_id"]))[:300], index=0); idx = np.flatnonzero(f["episode_id"] == ep)
k = st.slider("Observation within episode (time order)", 0, len(idx) - 1, len(idx) // 2); i = idx[k]
rho = f["line"][i, :, 0]; stt = f["line"][i, :, 1]
c = st.columns(4); c[0].metric("Step", int(f["step"][i])); c[1].metric("max rho", f"{rho.max():.2f}"); c[2].metric("lines out", int((stt == 0).sum())); c[3].metric("label (fail ≤12 steps)", int(f["y"][i]))
fig = go.Figure(); xy = S.set_index("sub_id")[["x", "y"]]
for l in Ln.itertuples():
    a, b = xy.loc[l.sub_or], xy.loc[l.sub_ex]; col = "red" if stt[l.line_id] == 0 else ("#d62728" if rho[l.line_id] >= 1 else "orange" if rho[l.line_id] >= .9 else "#bbb")
    fig.add_trace(go.Scatter(x=[a.x, b.x], y=[a.y, b.y], mode="lines", line=dict(color=col, width=1 + 4 * min(rho[l.line_id], 1.5), dash="dot" if stt[l.line_id] == 0 else "solid"), hoverinfo="text", text=f"line {l.line_id} rho={rho[l.line_id]:.2f}", showlegend=False))
fig.add_trace(go.Scatter(x=S.x, y=S.y, mode="markers", marker=dict(size=6, color="#1f77b4"), text=[f"sub {s}" for s in S.sub_id], hoverinfo="text", name="substations"))
fig.update_layout(height=650, yaxis=dict(scaleanchor="x", visible=False), xaxis=dict(visible=False), margin=dict(l=0, r=0, t=10, b=0)); st.plotly_chart(fig, use_container_width=True)
st.caption("Red dotted = disconnected; red = overloaded (rho≥1); orange = near limit (rho≥0.9). Layout coordinates come from the Grid2Op grid_layout.")
sid = st.number_input("Substation id", 0, len(S) - 1, 0); a = Ln[(Ln.sub_or == sid) | (Ln.sub_ex == sid)].copy()
a["rho"] = rho[a.line_id]; a["in_service"] = stt[a.line_id].astype(bool); st.subheader(f"Lines connected to substation {sid}"); st.dataframe(a); 
st.write("Loads here:", T["loads"][T["loads"].sub_id == sid].name.tolist(), " Generators:", T["gens"][T["gens"].sub_id == sid].name.tolist())
