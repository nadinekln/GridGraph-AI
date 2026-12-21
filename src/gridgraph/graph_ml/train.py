"""Training / evaluation loop for the GNNs (CPU friendly, manual batching)."""
from __future__ import annotations
import time
from pathlib import Path
from typing import Dict, Any, List
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import average_precision_score
import gridgraph.compat  # noqa: F401
from .models import GridGNN
from gridgraph.feature_engineering.views import split_idx, node_transform, Scaler, perturb
from gridgraph.evaluation.metrics import best_threshold, evaluate
from gridgraph.utils.config import set_seed, get_logger

log = get_logger("gnn")
torch.set_num_threads(1)


class GraphData:
    """Holds standardised tensors + per-observation live edge lists."""
    def __init__(self, f: Dict[str, Any], scaler: Scaler, gscaler: Scaler | None, symbolic: bool):
        X = scaler.transform(node_transform(f["X_node"]))
        if symbolic: X = np.concatenate([X, f["SN"]], axis=-1)
        self.x = torch.from_numpy(X.astype(np.float32)); self.n_sub = X.shape[1]
        self.g = torch.from_numpy(gscaler.transform(np.log1p(f["SG"]))) if symbolic else None
        ei = f["edge_index"]; status = f["line"][:, :, 1]
        self.edges: List[torch.Tensor] = []
        for i in range(len(status)):
            live = ei[status[i] > 0]; e = np.concatenate([live, live[:, ::-1]], axis=0).T
            self.edges.append(torch.from_numpy(np.ascontiguousarray(e)))
        self.y = torch.from_numpy(f["y"].astype(np.float32))

    def batch(self, idx: np.ndarray):
        B = len(idx); x = self.x[idx].reshape(B * self.n_sub, -1)
        ei = torch.cat([self.edges[i] + k * self.n_sub for k, i in enumerate(idx)], dim=1)
        b = torch.arange(B).repeat_interleave(self.n_sub)
        return x, ei, b, B, (self.g[idx] if self.g is not None else None)


@torch.no_grad()
def predict(model: GridGNN, d: GraphData, idx: np.ndarray, bs: int = 256) -> np.ndarray:
    model.eval(); out = []
    for s in range(0, len(idx), bs):
        x, ei, b, B, g = d.batch(idx[s:s + bs]); out.append(torch.sigmoid(model(x, ei, b, B, g)).numpy())
    return np.concatenate(out) if out else np.array([])


def run_gnn(name: str, arch: str, symbolic: bool, f: Dict[str, Any], mcfg: Dict[str, Any], ecfg, seed: int, split: str,
            models_dir: Path | None, topo=None, noise=()) -> tuple:
    gc = mcfg["gnn"]; set_seed(seed); idx = split_idx(f, split); y = f["y"]
    scaler = Scaler().fit(node_transform(f["X_node"][idx["train"]]))
    gscaler = Scaler().fit(np.log1p(f["SG"][idx["train"]])) if symbolic else None
    d = GraphData(f, scaler, gscaler, symbolic)
    in_dim = d.x.shape[-1]; n_g = d.g.shape[-1] if symbolic else 0
    model = GridGNN(in_dim, gc["hidden"], gc["layers"], arch, gc["heads"], gc["dropout"], n_g)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=gc["lr"], weight_decay=gc["weight_decay"]); lossf = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed); tr = idx["train"]; best, best_state, bad = -1.0, None, 0; curves = []
    t0 = time.perf_counter()
    for ep in range(gc["epochs"]):
        model.train(); perm = rng.permutation(tr); tl = 0.0; te = time.perf_counter()
        for s in range(0, len(perm), gc["batch_size"]):
            bi = perm[s:s + gc["batch_size"]]; x, ei, b, B, g = d.batch(bi)
            loss = lossf(model(x, ei, b, B, g), d.y[bi]); opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(bi)
        pv = predict(model, d, idx["val"]); vl = float(nn.functional.binary_cross_entropy(torch.from_numpy(pv).clamp(1e-6, 1 - 1e-6), d.y[idx["val"]]))
        ap = float(average_precision_score(y[idx["val"]], pv))
        curves.append({"epoch": ep + 1, "train_loss": tl / len(tr), "val_loss": vl, "val_pr_auc": ap, "epoch_seconds": time.perf_counter() - te})
        if ap > best: best, bad = ap, 0; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= gc["patience"]: break
    train_s = time.perf_counter() - t0; model.load_state_dict(best_state)
    p = np.zeros(len(y), np.float32); p[:] = predict(model, d, np.arange(len(y)))
    thr = best_threshold(y[idx["val"]], p[idx["val"]])
    t = time.perf_counter(); predict(model, d, idx["test"]); inf_s = time.perf_counter() - t
    res = {"model": name, "family": "graph_ml" if not symbolic else "hybrid_neuro_symbolic", "arch": arch, "symbolic": symbolic, "seed": seed, "split": split,
           "threshold": thr, "train_seconds": train_s, "epochs_run": len(curves), "best_val_pr_auc": best, "n_parameters": n_params,
           "inference_seconds_test": inf_s, "inference_ms_per_obs": 1000 * inf_s / len(idx["test"]), "curves": curves,
           "val": evaluate(y[idx["val"]], p[idx["val"]], thr), "test": evaluate(y[idx["test"]], p[idx["test"]], thr)}
    noise_p = {}
    for s in noise:
        g_ = perturb(f, idx["test"], s, 1234 + seed, ecfg["rules"]["near_limit_rho"], ecfg["rules"]["overload_rho"], topo)
        dn = GraphData(g_, scaler, gscaler, symbolic); pn = predict(model, dn, np.arange(len(idx["test"]))); noise_p[str(s)] = pn
        res.setdefault("noise", {})[str(s)] = evaluate(y[idx["test"]], pn, thr)
    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "arch": arch, "symbolic": symbolic, "in_dim": in_dim, "n_global": n_g, "cfg": gc,
                    "scaler_mu": scaler.mu, "scaler_sd": scaler.sd, "g_mu": None if gscaler is None else gscaler.mu,
                    "g_sd": None if gscaler is None else gscaler.sd, "threshold": thr}, models_dir / f"{name}_{split}_seed{seed}.pt")
    return res, p, noise_p
