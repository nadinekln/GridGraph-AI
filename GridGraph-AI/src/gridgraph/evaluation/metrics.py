"""Classification, probability-quality and calibration metrics."""
from __future__ import annotations
from typing import Dict, Any
import numpy as np
from sklearn import metrics as M


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising positive-class F1 on (validation) data."""
    pr, rc, th = M.precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[np.argmax(f1[:-1])]) if len(th) else 0.5


def calibration_curve(y, p, bins: int = 10):
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    conf = np.array([p[idx == b].mean() if (idx == b).any() else np.nan for b in range(bins)])
    acc = np.array([y[idx == b].mean() if (idx == b).any() else np.nan for b in range(bins)])
    cnt = np.array([(idx == b).sum() for b in range(bins)])
    return conf, acc, cnt


def ece(y, p, bins: int = 10) -> float:
    conf, acc, cnt = calibration_curve(y, p, bins); m = cnt > 0
    return float(np.sum(cnt[m] * np.abs(conf[m] - acc[m])) / cnt.sum())


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float, bins: int = 10) -> Dict[str, Any]:
    """Full metric dict at a fixed decision threshold."""
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=float); yh = (p >= threshold).astype(int)
    out = {"threshold": float(threshold), "n": int(len(y)), "n_pos": int(y.sum()),
           "accuracy": M.accuracy_score(y, yh), "precision": M.precision_score(y, yh, zero_division=0),
           "recall": M.recall_score(y, yh, zero_division=0), "f1_pos": M.f1_score(y, yh, zero_division=0),
           "macro_f1": M.f1_score(y, yh, average="macro", zero_division=0), "weighted_f1": M.f1_score(y, yh, average="weighted", zero_division=0),
           "brier": M.brier_score_loss(y, np.clip(p, 0, 1)), "ece": ece(y, p, bins),
           "confusion_matrix": M.confusion_matrix(y, yh, labels=[0, 1]).tolist()}
    if 0 < y.sum() < len(y):
        out["pr_auc"] = M.average_precision_score(y, p); out["roc_auc"] = M.roc_auc_score(y, p)
    else:
        out["pr_auc"] = out["roc_auc"] = float("nan")
    return out


def aggregate(runs: list, keys=("accuracy", "precision", "recall", "f1_pos", "macro_f1", "weighted_f1", "pr_auc", "roc_auc", "brier", "ece")) -> Dict[str, Any]:
    out = {}
    for k in keys:
        v = np.array([r[k] for r in runs], dtype=float); out[k + "_mean"] = float(np.nanmean(v)); out[k + "_std"] = float(np.nanstd(v))
    out["n_runs"] = len(runs); return out
