#!/usr/bin/env python
"""Hybrid Knowledge-Driven AI (Experiment 3).

Hybrid-A  ki_graphsage / ki_gat : GNN whose inputs are conditioned on Datalog-derived symbolic facts
          (trained by scripts/train_gnn.py).
Hybrid-B  stacked_fusion        : logistic-regression meta-learner, fitted on the VALIDATION split only, over
          [logit(p_xgboost), logit(p_ki_graphsage), standardised log1p(rule-derived global features)].
          The decision threshold is chosen on out-of-fold validation predictions (no test leakage).
Finally adds model predictions (test split) as Prediction nodes (with model provenance) to the RDF graph and re-validates with SHACL.
"""
import _bootstrap, json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from gridgraph.utils.config import all_configs, path, get_logger
log = get_logger("hybrid")
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

def main() -> int:
    ap = __import__("argparse").ArgumentParser(); ap.add_argument("--split", default="main"); ap.add_argument("--no-kg", action="store_true")
    a = ap.parse_args(); c = all_configs(); cfg = c["config"]; res = path(cfg, "results")
    from gridgraph.feature_engineering.features import build_features, topology_from_kg_or_tables
    from gridgraph.feature_engineering.views import split_idx, perturb
    from gridgraph.evaluation.metrics import evaluate, best_threshold
    f = build_features(cfg, c["experiments"]); idx = split_idx(f, a.split); y = f["y"]; topo, _ = topology_from_kg_or_tables(cfg)
    pd_ = res / "predictions" / a.split; runs = []; noise_levels = c["experiments"]["exp5_robustness"]["noise_levels"][1:] if a.split == "main" else []
    mu = sd = None
    for s in c["config"]["seeds"]:
        try:
            px, pk = np.load(pd_ / f"xgboost_seed{s}.npz"), np.load(pd_ / f"ki_graphsage_seed{s}.npz")
        except FileNotFoundError:
            log.warning("missing base predictions for seed %d; skipped", s); continue
        def feats(p_x, p_k, SG): return np.column_stack([logit(p_x), logit(p_k), (np.log1p(SG) - mu) / sd])
        S = np.log1p(f["SG"][idx["train"]]); mu, sd = S.mean(0), S.std(0) + 1e-6
        Z = feats(px["p"], pk["p"], f["SG"]); meta = LogisticRegression(C=c["models"]["hybrid"]["meta_C"], max_iter=2000).fit(Z[idx["val"]], y[idx["val"]])
        oof = cross_val_predict(LogisticRegression(C=c["models"]["hybrid"]["meta_C"], max_iter=2000), Z[idx["val"]], y[idx["val"]], cv=StratifiedKFold(5, shuffle=True, random_state=s), method="predict_proba")[:, 1]
        thr = best_threshold(y[idx["val"]], oof); p = meta.predict_proba(Z)[:, 1]
        r = {"model": "stacked_fusion", "family": "hybrid_neuro_symbolic", "seed": s, "split": a.split, "threshold": thr, "n_parameters": int(meta.coef_.size + 1),
             "val_oof": evaluate(y[idx["val"]], oof, thr), "val": evaluate(y[idx["val"]], p[idx["val"]], thr), "test": evaluate(y[idx["test"]], p[idx["test"]], thr),
             "meta_coefficients": dict(zip(["logit_xgboost", "logit_ki_graphsage"] + list(f["sym_global_names"]), meta.coef_[0].round(4).tolist()))}
        npz = {"p": p}
        for sg in noise_levels:
            if f"noise_{sg}" not in px.files or f"noise_{sg}" not in pk.files: continue
            g = perturb(f, idx["test"], sg, 1234 + s, c["experiments"]["rules"]["near_limit_rho"], c["experiments"]["rules"]["overload_rho"], topo)
            pn = meta.predict_proba(feats(px[f"noise_{sg}"], pk[f"noise_{sg}"], g["SG"]))[:, 1]; npz[f"noise_{sg}"] = pn
            r.setdefault("noise", {})[str(sg)] = evaluate(y[idx["test"]], pn, thr)
        np.savez_compressed(pd_ / f"stacked_fusion_seed{s}.npz", **npz); runs.append(r)
        log.info("stacked_fusion seed=%d test PR-AUC=%.4f macroF1=%.4f", s, r["test"]["pr_auc"], r["test"]["macro_f1"])
    (res / f"hybrid_{a.split}.json").write_text(json.dumps({"stacked_fusion": runs}, indent=1))
    if a.split == "main" and not a.no_kg and runs:
        import pandas as pd
        from rdflib import Graph
        from gridgraph.knowledge_graph.builder import add_predictions
        from gridgraph.knowledge_graph.shacl import validate
        kg = path(cfg, "data_kg"); g = Graph().parse(kg / "gridgraph_kg.ttl", format="turtle")
        rows = []; te = idx["test"]; thr0 = {}
        for m, fam in [("xgboost", "conventional_ml"), ("graphsage", "graph_ml"), ("ki_graphsage", "hybrid_neuro_symbolic"), ("stacked_fusion", "hybrid_neuro_symbolic")]:
            fn = pd_ / f"{m}_seed{c['config']['seeds'][0]}.npz"
            if not fn.exists(): continue
            allr = json.loads((res / ("baselines_main.json" if m == "xgboost" else "hybrid_main.json" if m == "stacked_fusion" else "gnn_main.json")).read_text())[m]
            thr = [r for r in allr if r["seed"] == c["config"]["seeds"][0]][0]["threshold"]; p = np.load(fn)["p"][te]
            rows.append(pd.DataFrame({"obs_id": f["obs_id"][te], "model": m, "family": fam, "probability": p, "label": (p >= thr).astype(int), "threshold": thr}))
        n = add_predictions(g, pd.concat(rows), c["dataset"]["task"]["horizon_steps"]); v = validate(g)
        g.serialize(kg / "gridgraph_kg_with_predictions.ttl", format="turtle")
        (res / "kg_predictions.json").write_text(json.dumps({"n_prediction_nodes": n, "total_triples": len(g), "shacl": v}, indent=1))
        log.info("added %d predictions to KG; SHACL conforms=%s", n, v["conforms"])
    return 0
if __name__ == "__main__":
    sys.exit(main())
