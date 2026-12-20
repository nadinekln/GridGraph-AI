"""Model-specific views of the feature dictionary (tabular / graph), scaling fitted on TRAIN only."""
from __future__ import annotations
from typing import Dict, Any, Tuple
import numpy as np
from .features import NODE_FEATURES, LOG_FEATURES
from gridgraph.reasoning import rules as R
from gridgraph.reasoning.datalog import Datalog


def split_idx(f: Dict[str, Any], split: str = "main") -> Dict[str, np.ndarray]:
    col = f["split"] if split == "main" else f["split_unseen"]
    return {s: np.flatnonzero(col == s) for s in ("train", "val", "test")}


def _slog(x): return np.sign(x) * np.log1p(np.abs(x))


def node_transform(X: np.ndarray) -> np.ndarray:
    X = X.copy()
    for j, n in enumerate(NODE_FEATURES):
        if n in LOG_FEATURES: X[..., j] = _slog(X[..., j])
    return X


class Scaler:
    """Per-feature standardiser fitted on training rows only."""
    def fit(self, X: np.ndarray): 
        a = X.reshape(-1, X.shape[-1]); self.mu = a.mean(0); self.sd = a.std(0) + 1e-6; return self
    def transform(self, X): return ((X - self.mu) / self.sd).astype(np.float32)


def tabular(f: Dict[str, Any], kind: str) -> Tuple[np.ndarray, list]:
    """kind: node (numeric only, same node features as the GNN + global aggregates) | raw (raw per-line/gen/load flat)
    | node_sym (node + symbolic rule features, no topology)."""
    N = len(f["y"])
    if kind == "raw":
        return f["X_raw"], list(f["raw_names"])
    names = [f"{n}@sub{s}" for s in range(f["X_node"].shape[1]) for n in NODE_FEATURES] + list(f["global_names"])
    X = np.concatenate([f["X_node"].reshape(N, -1), f["G"]], axis=1)
    if kind == "node_sym":
        X = np.concatenate([X, f["SG"]], axis=1); names += list(f["sym_global_names"])
    return X, names


def perturb(f: Dict[str, Any], idx: np.ndarray, sigma: float, seed: int, near: float, over: float, topo: dict) -> Dict[str, Any]:
    """Return a copy of the feature dict restricted to `idx` where line loading `rho` has multiplicative Gaussian
    noise. All rho-derived quantities (node rho_max/rho_mean, global rho features, raw rho block and ALL symbolic
    features) are recomputed consistently; other measurements are untouched."""
    rng = np.random.default_rng(seed)
    g = {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == f["y"].shape[:1] else v) for k, v in f.items()}
    L = g["line"].copy(); rho = L[:, :, 0] * (1 + sigma * rng.standard_normal(L[:, :, 0].shape)); rho = np.clip(rho, 0, None) * (L[:, :, 1] > 0)
    L[:, :, 0] = rho; g["line"] = L
    n_sub = g["X_node"].shape[1]; ei = f["edge_index"]; names = list(f["node_names"])
    rmax = np.zeros((len(idx), n_sub), np.float32); rsum = np.zeros_like(rmax); cnt = np.zeros(n_sub, np.float32)
    for l, (a, b) in enumerate(ei):
        for s in (a, b):
            rmax[:, s] = np.maximum(rmax[:, s], rho[:, l]); rsum[:, s] += rho[:, l]; cnt[s] += 1
    X = g["X_node"].copy(); X[:, :, names.index("rho_max")] = rmax; X[:, :, names.index("rho_mean")] = rsum / np.maximum(cnt, 1); g["X_node"] = X
    G = g["G"].copy(); gn = list(f["global_names"])
    G[:, gn.index("g_rho_max")] = rho.max(1); G[:, gn.index("g_rho_mean")] = rho.mean(1)
    G[:, gn.index("g_n_near_limit")] = (rho >= 0.9).sum(1); G[:, gn.index("g_n_overload")] = (rho >= 1.0).sum(1); g["G"] = G
    Xr = g["X_raw"].copy(); Xr[:, :ei.shape[0]] = rho; g["X_raw"] = Xr
    engine = Datalog(R.RULES, R.line_at_facts({l: (int(a), int(b)) for l, (a, b) in enumerate(ei)}))
    SG = np.zeros_like(g["SG"]); SN = np.zeros_like(g["SN"])
    for i in range(len(idx)):
        facts = R.observation_facts(rho[i], L[i, :, 1], L[i, :, 5], near, over)
        if facts: SG[i], SN[i] = R.features_from_result(engine.run(facts), n_sub, topo)
    g["SG"], g["SN"] = SG, SN
    return g
