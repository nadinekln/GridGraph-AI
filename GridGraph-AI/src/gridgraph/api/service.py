"""Prediction service used by the dashboard / scripts: loads trained artifacts and predicts a single observation."""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import gridgraph.compat  # noqa
import torch
from gridgraph.utils.config import all_configs, path
from gridgraph.feature_engineering.features import build_features, topology_from_kg_or_tables
from gridgraph.feature_engineering.views import node_transform, Scaler, tabular
from gridgraph.graph_ml.models import GridGNN
from gridgraph.graph_ml.train import GraphData, predict as gnn_predict


class ArtifactsMissing(RuntimeError):
    """Raised with a user-facing message when data / models have not been produced yet."""


class PredictionService:
    def __init__(self):
        self.c = all_configs(); self.cfg = self.c["config"]; self.models_dir = path(self.cfg, "models"); self.res = path(self.cfg, "results")
        if not (path(self.cfg, "data_gold") / "obs_labels").exists():
            raise ArtifactsMissing("Gold data not found. Run: python scripts/download_data.py && python scripts/preprocess_data.py")
        self.f = build_features(self.cfg, self.c["experiments"])
        self.topo, _ = topology_from_kg_or_tables(self.cfg); self.seed = self.cfg["seeds"][0]
        self.thr = {}; self.avail: List[str] = []
        self._xgb = self._load_joblib("xgboost"); self._gnn = {m: self._load_gnn(m) for m in ("graphsage", "ki_graphsage")}
        self.stored = {}
        for m in ("random_forest", "xgboost", "graphsage", "gat", "ki_graphsage", "stacked_fusion"):
            fn = self.res / "predictions" / "main" / f"{m}_seed{self.seed}.npz"
            if fn.exists(): self.stored[m] = np.load(fn)["p"]
        self.thresholds = self._thresholds()
        if not (self._xgb or any(self._gnn.values()) or self.stored):
            raise ArtifactsMissing("No trained models found. Run: python scripts/train_baselines.py && python scripts/train_gnn.py")

    def _thresholds(self) -> Dict[str, float]:
        out = {}
        for fn in ("baselines_main.json", "gnn_main.json", "hybrid_main.json"):
            if (self.res / fn).exists():
                for m, runs in json.loads((self.res / fn).read_text()).items():
                    r = [x for x in runs if x["seed"] == self.seed]
                    if r: out[m] = r[0]["threshold"]
        return out

    def _load_joblib(self, name):
        import joblib; p = self.models_dir / f"{name}_main_seed{self.seed}.joblib"
        return joblib.load(p) if p.exists() else None

    def _load_gnn(self, name):
        p = self.models_dir / f"{name}_main_seed{self.seed}.pt"
        if not p.exists(): return None
        ck = torch.load(p, weights_only=False); cfg = ck["cfg"]
        m = GridGNN(ck["in_dim"], cfg["hidden"], cfg["layers"], ck["arch"], cfg["heads"], cfg["dropout"], ck["n_global"]); m.load_state_dict(ck["state_dict"]); m.eval(); return m, ck

    def xgb_features(self, i: int) -> np.ndarray:
        g = {k: (v[i:i + 1] if isinstance(v, np.ndarray) and v.shape[:1] == self.f["y"].shape[:1] else v) for k, v in self.f.items()}
        g["X_node"] = node_transform(g["X_node"]); return tabular(g, "node")[0]

    def predict_obs(self, i: int) -> Dict[str, Dict[str, Any]]:
        """Run every available model LIVE on observation index i (stacked fusion / RF / GAT: stored seed-0 test-run outputs)."""
        out: Dict[str, Dict[str, Any]] = {}
        if self._xgb is not None:
            p = float(self._xgb.predict_proba(self.xgb_features(i))[0, 1]); out["xgboost"] = {"p": p, "thr": self.thresholds.get("xgboost", .5), "source": "live"}
        for name, bundle in self._gnn.items():
            if bundle is None: continue
            m, ck = bundle; sc = Scaler(); sc.mu, sc.sd = ck["scaler_mu"], ck["scaler_sd"]; gs = None
            if ck["symbolic"]: gs = Scaler(); gs.mu, gs.sd = ck["g_mu"], ck["g_sd"]
            g = {k: (v[i:i + 1] if isinstance(v, np.ndarray) and v.shape[:1] == self.f["y"].shape[:1] else v) for k, v in self.f.items()}
            d = GraphData(g, sc, gs, ck["symbolic"]); p = float(gnn_predict(m, d, np.array([0]))[0]); out[name] = {"p": p, "thr": ck["threshold"], "source": "live"}
        for name in ("random_forest", "gat", "stacked_fusion"):
            if name in self.stored: out[name] = {"p": float(self.stored[name][i]), "thr": self.thresholds.get(name, .5), "source": "stored (seed-0 run)"}
        for k in out: out[k]["label"] = int(out[k]["p"] >= out[k]["thr"])
        return out
