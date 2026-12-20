#!/usr/bin/env python
"""Train + evaluate GNNs (Experiment 2) and knowledge-infused GNNs (hybrid, Experiment 3)."""
import _bootstrap, argparse, json, sys
import numpy as np
from gridgraph.utils.config import all_configs, path, get_logger
log = get_logger("train_gnn")
VARIANTS = {"graphsage": ("graphsage", False), "gat": ("gat", False), "ki_graphsage": ("graphsage", True), "ki_gat": ("gat", True)}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["graphsage", "gat", "ki_graphsage"], choices=list(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--split", choices=["main", "unseen"], default="main")
    ap.add_argument("--noise", action="store_true"); ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args(); c = all_configs(); cfg = c["config"]; seeds = a.seeds if a.seeds is not None else cfg["seeds"]
    if a.epochs: c["models"]["gnn"]["epochs"] = a.epochs
    from gridgraph.feature_engineering.features import build_features, topology_from_kg_or_tables
    from gridgraph.graph_ml.train import run_gnn
    if not (path(cfg, "data_gold") / "obs_labels").exists():
        log.error("gold data missing: run scripts/preprocess_data.py first"); return 2
    f = build_features(cfg, c["experiments"]); topo, _ = topology_from_kg_or_tables(cfg)
    res_dir = path(cfg, "results"); pred_dir = res_dir / "predictions" / a.split; pred_dir.mkdir(parents=True, exist_ok=True)
    noise = c["experiments"]["exp5_robustness"]["noise_levels"][1:] if (a.noise and a.split == "main") else ()
    out_file = res_dir / f"gnn_{a.split}.json"; allres = json.loads(out_file.read_text()) if out_file.exists() else {}
    for m in a.models:
        arch, sym = VARIANTS[m]; runs = []; prev = allres.get(m, [])
        for s in seeds:
            r, p, pn = run_gnn(m, arch, sym, f, c["models"], c["experiments"], s, a.split, path(cfg, "models") if s == seeds[0] and a.split == "main" else None, topo, noise)
            np.savez_compressed(pred_dir / f"{m}_seed{s}.npz", p=p, **{f"noise_{k}": v for k, v in pn.items()})
            runs.append(r); log.info("%-14s seed=%d split=%s test PR-AUC=%.4f macroF1=%.4f epochs=%d train=%.0fs", m, s, a.split, r["test"]["pr_auc"], r["test"]["macro_f1"], r["epochs_run"], r["train_seconds"])
            allres[m] = sorted([q for q in prev if q['seed'] not in {x['seed'] for x in runs}] + runs, key=lambda q: q['seed']); out_file.write_text(json.dumps(allres, indent=1))
    return 0
if __name__ == "__main__":
    sys.exit(main())
