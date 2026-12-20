#!/usr/bin/env python
"""Aggregate all executed runs into tables and figures (Experiments 1-5). Nothing is invented:
every number is read from reports/results/*.json written by the training scripts."""
import _bootstrap, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve
from gridgraph.utils.config import all_configs, path, get_logger
from gridgraph.evaluation.metrics import aggregate, calibration_curve
log = get_logger("experiments")
KEYS = ["precision", "recall", "f1_pos", "macro_f1", "weighted_f1", "pr_auc", "roc_auc", "brier", "ece", "accuracy"]
ORDER = ["logistic_regression", "random_forest", "xgboost", "xgboost_rawflat", "xgboost_sym", "graphsage", "gat", "ki_graphsage", "stacked_fusion"]
LABEL = {"logistic_regression": "LogReg", "random_forest": "RandomForest", "xgboost": "XGBoost", "xgboost_rawflat": "XGBoost (raw flat)", "xgboost_sym": "XGBoost + symbolic",
         "graphsage": "GraphSAGE", "gat": "GAT", "ki_graphsage": "KI-GraphSAGE (hybrid)", "stacked_fusion": "Stacked fusion (hybrid)"}

def load(res: Path, split: str) -> dict:
    out = {}
    for fn in (f"baselines_{split}.json", f"gnn_{split}.json", f"hybrid_{split}.json"):
        if (res / fn).exists(): out.update(json.loads((res / fn).read_text()))
    return out

def table(runs: dict) -> pd.DataFrame:
    rows = []
    for m in ORDER:
        if m not in runs: continue
        r = runs[m]; a = aggregate([x["test"] for x in r], tuple(KEYS))
        row = {"model": LABEL[m], "seeds": len(r)}
        for k in KEYS: row[k] = f"{a[k+'_mean']:.4f} ± {a[k+'_std']:.4f}"
        row["train_s"] = f"{np.mean([x.get('train_seconds', np.nan) for x in r]):.1f}" if "train_seconds" in r[0] else "n/a (meta-learner on val)"
        row["infer_ms/obs"] = f"{np.mean([x['inference_ms_per_obs'] for x in r]):.3f}" if "inference_ms_per_obs" in r[0] else "n/a"
        row["params"] = r[0].get("n_parameters", "n/a"); rows.append(row)
    return pd.DataFrame(rows)

def main() -> int:
    c = all_configs(); cfg = c["config"]; res, fig, tab = path(cfg, "results"), path(cfg, "figures"), path(cfg, "tables")
    main_r, unseen_r = load(res, "main"), load(res, "unseen")
    if not main_r: log.error("no results found; run the training scripts first"); return 2
    df = table(main_r); df.to_csv(tab / "exp1_3_main_comparison.csv", index=False); (tab / "exp1_3_main_comparison.md").write_text(df.to_markdown(index=False))
    # ---- Exp 4 ablation ---------------------------------------------------------------
    abl = [("A1 numeric only (XGBoost, no topology)", "xgboost"), ("A1' numeric + symbolic, no topology (XGBoost)", "xgboost_sym"),
           ("A2 numeric + topology (GraphSAGE)", "graphsage"), ("A3 numeric + topology + symbolic (KI-GraphSAGE)", "ki_graphsage")]
    rows = []
    for lab, m in abl:
        if m not in main_r: continue
        for split, R_ in (("main", main_r), ("unseen", unseen_r)):
            if m in R_:
                a = aggregate([x["test"] for x in R_[m]], ("pr_auc", "macro_f1", "brier")); rows.append({"level": lab, "split": split, "pr_auc": f"{a['pr_auc_mean']:.4f} ± {a['pr_auc_std']:.4f}", "macro_f1": f"{a['macro_f1_mean']:.4f} ± {a['macro_f1_std']:.4f}", "brier": f"{a['brier_mean']:.4f} ± {a['brier_std']:.4f}", "pr_auc_mean": a["pr_auc_mean"], "pr_auc_std": a["pr_auc_std"]})
    ab = pd.DataFrame(rows); ab.drop(columns=["pr_auc_mean", "pr_auc_std"]).to_csv(tab / "exp4_ablation.csv", index=False); (tab / "exp4_ablation.md").write_text(ab.drop(columns=["pr_auc_mean", "pr_auc_std"]).to_markdown(index=False))
    plt.figure(figsize=(8, 4)); w = .38
    for j, split in enumerate(("main", "unseen")):
        s = ab[ab.split == split]
        if len(s): plt.bar(np.arange(len(s)) + j * w, s.pr_auc_mean, w, yerr=s.pr_auc_std, label=f"{split} split", capsize=3)
    plt.xticks(np.arange(len(ab[ab.split == 'main'])) + w / 2, ["A1", "A1'", "A2", "A3"][:len(ab[ab.split == 'main'])]); plt.ylabel("test PR-AUC (mean ± std over seeds)"); plt.ylim(0.5, 1); plt.legend(); plt.title("Ablation: numeric / + topology / + symbolic"); plt.tight_layout(); plt.savefig(fig / "exp4_ablation.png", dpi=140); plt.close()
    # ---- Exp 5 robustness -------------------------------------------------------------
    rows = []
    for m in ORDER:
        if m not in main_r or "noise" not in main_r[m][0]: continue
        for s in ["0.0"] + list(main_r[m][0]["noise"].keys()):
            vals = [x["test"]["pr_auc"] if s == "0.0" else x["noise"][s]["pr_auc"] for x in main_r[m] if s == "0.0" or "noise" in x]
            f1 = [x["test"]["macro_f1"] if s == "0.0" else x["noise"][s]["macro_f1"] for x in main_r[m] if s == "0.0" or "noise" in x]
            rows.append({"model": LABEL[m], "rho_noise_sigma": float(s), "pr_auc_mean": np.mean(vals), "pr_auc_std": np.std(vals), "macro_f1_mean": np.mean(f1)})
    rb = pd.DataFrame(rows); rb.round(4).to_csv(tab / "exp5_noise_robustness.csv", index=False)
    if len(rb):
        plt.figure(figsize=(7, 4))
        for m, g in rb.groupby("model", sort=False): plt.errorbar(g.rho_noise_sigma, g.pr_auc_mean, g.pr_auc_std, marker="o", label=m, capsize=2)
        plt.xlabel("relative Gaussian noise on line loading rho (σ)"); plt.ylabel("test PR-AUC"); plt.legend(fontsize=7); plt.title("Exp. 5: sensor-noise robustness (trained on clean data)"); plt.tight_layout(); plt.savefig(fig / "exp5_noise_robustness.png", dpi=140); plt.close()
    if unseen_r:
        du = table(unseen_r); du.to_csv(tab / "exp5_unseen_contingency.csv", index=False); (tab / "exp5_unseen_contingency.md").write_text(du.to_markdown(index=False))
    # ---- curves from seed-0 predictions ---------------------------------------------------
    from gridgraph.feature_engineering.features import build_features
    from gridgraph.feature_engineering.views import split_idx
    f = build_features(cfg, c["experiments"]); te = split_idx(f, "main")["test"]; y = f["y"][te]; pd_ = res / "predictions" / "main"
    show = [m for m in ["logistic_regression", "random_forest", "xgboost", "graphsage", "gat", "ki_graphsage", "stacked_fusion"] if (pd_ / f"{m}_seed0.npz").exists()]
    P = {m: np.load(pd_ / f"{m}_seed0.npz")["p"][te] for m in show}
    fg, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for m, p in P.items():
        pr, rc, _ = precision_recall_curve(y, p); ax[0].plot(rc, pr, label=LABEL[m]); fp, tp, _ = roc_curve(y, p); ax[1].plot(fp, tp, label=LABEL[m])
        cf, ac, cn = calibration_curve(y, p, 10); ax[2].plot(cf, ac, marker="o", ms=3, label=LABEL[m])
    ax[0].set(xlabel="recall", ylabel="precision", title="Precision-recall (test, seed 0)"); ax[1].set(xlabel="FPR", ylabel="TPR", title="ROC (test, seed 0)")
    ax[2].plot([0, 1], [0, 1], "k--"); ax[2].set(xlabel="mean predicted probability", ylabel="observed frequency", title="Calibration (reliability) diagram"); ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(fig / "pr_roc_calibration.png", dpi=140); plt.close()
    ms = [m for m in ["xgboost", "graphsage", "ki_graphsage", "stacked_fusion"] if m in main_r]
    fg, ax = plt.subplots(1, len(ms), figsize=(3.4 * len(ms), 3.3))
    for a_, m in zip(np.atleast_1d(ax), ms):
        cm = np.array(main_r[m][0]["test"]["confusion_matrix"]); a_.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm): a_.text(j, i, v, ha="center", va="center")
        a_.set(title=LABEL[m], xticks=[0, 1], yticks=[0, 1], xlabel="predicted", ylabel="true")
    plt.tight_layout(); plt.savefig(fig / "confusion_matrices.png", dpi=140); plt.close()
    plt.figure(figsize=(7, 4))
    for m in ["graphsage", "gat", "ki_graphsage"]:
        if m in main_r:
            cv = main_r[m][0]["curves"]; plt.plot([e["epoch"] for e in cv], [e["val_pr_auc"] for e in cv], label=f"{LABEL[m]} val PR-AUC"); plt.plot([e["epoch"] for e in cv], [e["train_loss"] for e in cv], "--", label=f"{LABEL[m]} train loss")
    plt.xlabel("epoch"); plt.legend(fontsize=7); plt.title("GNN training curves (seed 0)"); plt.tight_layout(); plt.savefig(fig / "gnn_training_curves.png", dpi=140); plt.close()
    lat = [(LABEL[m], np.mean([x["inference_ms_per_obs"] for x in main_r[m]]), np.mean([x["train_seconds"] for x in main_r[m]])) for m in ORDER if m in main_r and "train_seconds" in main_r[m][0]]
    fg, ax = plt.subplots(1, 2, figsize=(11, 4)); ax[0].barh([l[0] for l in lat], [l[1] for l in lat]); ax[0].set(xlabel="inference ms / observation (CPU, 1 thread)"); ax[1].barh([l[0] for l in lat], [l[2] for l in lat]); ax[1].set(xlabel="training seconds"); plt.tight_layout(); plt.savefig(fig / "performance_latency.png", dpi=140); plt.close()
    # ---- infrastructure metrics ----------------------------------------------------------
    infra = {"spark": json.loads((res / "spark_pipeline_metrics.json").read_text()) if (res / "spark_pipeline_metrics.json").exists() else None,
             "knowledge_graph": json.loads((res / "kg_statistics.json").read_text()) if (res / "kg_statistics.json").exists() else None}
    if infra["knowledge_graph"]:
        k = infra["knowledge_graph"]; pd.DataFrame({"class": list(k["class_distribution"]), "count": list(k["class_distribution"].values())}).to_csv(tab / "kg_class_distribution.csv", index=False)
        pd.DataFrame({"predicate": list(k["predicate_distribution"]), "count": list(k["predicate_distribution"].values())}).to_csv(tab / "kg_predicate_distribution.csv", index=False)
        pd.DataFrame([{"query": q, "ms": 1000 * v["seconds"], "rows": v["n_rows"]} for q, v in k["sparql_latency"].items()]).round(2).to_csv(tab / "kg_sparql_latency.csv", index=False)
        fg, ax = plt.subplots(1, 2, figsize=(12, 4)); ax[0].barh(list(k["class_distribution"])[::-1], list(k["class_distribution"].values())[::-1]); ax[0].set_xscale("log"); ax[0].set_title("KG class distribution (instances)")
        ax[1].barh(list(k["sparql_latency"])[::-1], [1000 * v["seconds"] for v in k["sparql_latency"].values()][::-1]); ax[1].set_xlabel("ms"); ax[1].set_title("SPARQL latency"); plt.tight_layout(); plt.savefig(fig / "kg_statistics.png", dpi=140); plt.close()
    (res / "summary.json").write_text(json.dumps({"main_table": df.to_dict("records"), "infra": infra}, indent=1, default=str))
    log.info("tables -> %s ; figures -> %s", tab, fig); print(df[["model", "seeds", "pr_auc", "macro_f1", "brier", "ece"]].to_string(index=False)); print(ab.drop(columns=["pr_auc_mean", "pr_auc_std"]).to_string(index=False)); print(rb.round(4).to_string(index=False))
    if unseen_r: print(du[["model", "seeds", "pr_auc", "macro_f1"]].to_string(index=False))
    return 0
if __name__ == "__main__":
    sys.exit(main())
