"""Conventional ML baselines (scikit-learn / XGBoost) with identical splits and targets as the GNNs."""
from __future__ import annotations
import time, json, joblib
from pathlib import Path
from typing import Dict, Any
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from gridgraph.feature_engineering.views import tabular, split_idx, perturb, node_transform
from gridgraph.evaluation.metrics import best_threshold, evaluate
from gridgraph.utils.config import set_seed, get_logger

log = get_logger("baselines")

# model name -> (estimator family, feature view)
MODEL_SPECS = {
    "random_forest": ("random_forest", "node"), "xgboost": ("xgboost", "node"), "logistic_regression": ("logistic_regression", "node"),
    "xgboost_rawflat": ("xgboost", "raw"),                 # strongest conventional baseline on raw per-element features
    "xgboost_sym": ("xgboost", "node_sym"),                # ablation: numeric + symbolic rule features, NO topology
}

def make_model(family: str, mcfg: Dict[str, Any], seed: int):
    if family == "random_forest":
        return RandomForestClassifier(random_state=seed, **mcfg["baselines"]["random_forest"])
    if family == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=seed, eval_metric="logloss", verbosity=0, **mcfg["baselines"]["xgboost"])
    if family == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, **mcfg["baselines"]["logistic_regression"]))
    raise KeyError(family)


def _view(f, kind):
    if kind == "node":   # log-transform heavy tails for linear model friendliness (harmless for trees)
        g = dict(f); g["X_node"] = node_transform(f["X_node"]); return tabular(g, "node")[0]
    if kind == "node_sym":
        g = dict(f); g["X_node"] = node_transform(f["X_node"]); return tabular(g, "node_sym")[0]
    return tabular(f, "raw")[0]


def run_baseline(name: str, f: Dict[str, Any], mcfg, ecfg, seed: int, split: str, models_dir: Path | None, topo=None, noise=()) -> Dict[str, Any]:
    family, kind = MODEL_SPECS[name]; set_seed(seed); idx = split_idx(f, split); y = f["y"]
    X = _view(f, kind); model = make_model(family, mcfg, seed)
    t = time.perf_counter(); model.fit(X[idx["train"]], y[idx["train"]]); train_s = time.perf_counter() - t
    p = model.predict_proba(X)[:, 1]
    thr = best_threshold(y[idx["val"]], p[idx["val"]])
    t = time.perf_counter(); model.predict_proba(X[idx["test"]]); inf_s = time.perf_counter() - t
    res = {"model": name, "family": "conventional_ml", "seed": seed, "split": split, "threshold": thr, "train_seconds": train_s,
           "inference_seconds_test": inf_s, "inference_ms_per_obs": 1000 * inf_s / len(idx["test"]),
           "val": evaluate(y[idx["val"]], p[idx["val"]], thr), "test": evaluate(y[idx["test"]], p[idx["test"]], thr)}
    if hasattr(model, "feature_importances_"): res["n_features"] = int(X.shape[1])
    if name in ("random_forest",): res["n_parameters"] = int(sum(e.tree_.node_count for e in model.estimators_))
    elif name.startswith("xgboost"): res["n_parameters"] = int(len(model.get_booster().trees_to_dataframe()))  # total tree nodes
    else: res["n_parameters"] = int(model[-1].coef_.size + 1)
    noise_p = {}
    for s in noise:
        g = perturb(f, idx["test"], s, 1234 + seed, ecfg["rules"]["near_limit_rho"], ecfg["rules"]["overload_rho"], topo)
        pn = model.predict_proba(_view(g, kind))[:, 1]; noise_p[str(s)] = pn
        res.setdefault("noise", {})[str(s)] = evaluate(y[idx["test"]], pn, thr)
    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, models_dir / f"{name}_{split}_seed{seed}.joblib", compress=3)
    return res, p, noise_p
