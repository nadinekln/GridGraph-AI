import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common
import streamlit as st, pandas as pd
from _common import ROOT
st.title("📊 Model Evaluation"); T, F = ROOT / "reports" / "tables", ROOT / "reports" / "figures"
if not (T / "exp1_3_main_comparison.csv").exists(): st.error("No results yet. Run `python scripts/run_experiments.py`."); st.stop()
def show(csv, title):
    if (T / csv).exists(): st.subheader(title); st.dataframe(pd.read_csv(T / csv), use_container_width=True)
show("exp1_3_main_comparison.csv", "Experiments 1–3: baselines, GNNs, hybrids (test split, mean ± std over seeds)"); show("exp4_ablation.csv", "Experiment 4: ablation"); show("exp5_unseen_contingency.csv", "Experiment 5a: unseen-contingency generalisation"); show("exp5_noise_robustness.csv", "Experiment 5b: rho sensor noise")
for img, cap in [("pr_roc_calibration.png", "PR / ROC / calibration"), ("confusion_matrices.png", "Confusion matrices"), ("exp4_ablation.png", "Ablation"), ("exp5_noise_robustness.png", "Noise robustness"), ("gnn_training_curves.png", "GNN training curves"), ("performance_latency.png", "Latency / training time"), ("kg_statistics.png", "Knowledge graph statistics")]:
    if (F / img).exists(): st.subheader(cap); st.image(str(F / img))
st.subheader("Data engineering"); import json; p = ROOT / "reports" / "results" / "spark_pipeline_metrics.json"
if p.exists(): m = json.loads(p.read_text()); st.json({k: m[k] for k in ("total_seconds", "ingest_total_rows", "ingest_rows_per_sec", "python_peak_rss_mb") if k in m})
