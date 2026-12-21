import numpy as np
from gridgraph.evaluation.metrics import evaluate, best_threshold, ece, aggregate

def test_perfect_classifier():
    y = np.array([0, 0, 1, 1]); p = np.array([.1, .2, .8, .9]); r = evaluate(y, p, 0.5)
    assert r["accuracy"] == 1 and r["macro_f1"] == 1 and r["pr_auc"] == 1 and r["roc_auc"] == 1 and r["confusion_matrix"] == [[2, 0], [0, 2]]

def test_known_values():
    y = np.array([0, 0, 0, 1]); p = np.array([.6, .1, .2, .7]); r = evaluate(y, p, .5)
    assert r["confusion_matrix"] == [[2, 1], [0, 1]] and abs(r["precision"] - .5) < 1e-9 and r["recall"] == 1
    assert abs(r["brier"] - np.mean((p - y) ** 2)) < 1e-12

def test_threshold_maximises_f1():
    y = np.array([0, 0, 0, 0, 1, 1]); p = np.array([.05, .1, .2, .3, .45, .9]); t = best_threshold(y, p); assert 0.3 < t <= .45

def test_ece_calibrated_vs_overconfident():
    rng = np.random.default_rng(0); p = rng.uniform(size=20000); y = (rng.uniform(size=20000) < p).astype(int)
    assert ece(y, p) < 0.02 and ece(y, np.clip(p * 0 + .95, 0, 1)) > 0.3

def test_single_class_gives_nan_auc():
    assert np.isnan(evaluate(np.zeros(5), np.linspace(0, 1, 5), .5)["pr_auc"])

def test_aggregate_mean_std():
    runs = [{k: v for k, v in zip(["accuracy", "precision", "recall", "f1_pos", "macro_f1", "weighted_f1", "pr_auc", "roc_auc", "brier", "ece"], [x] * 10)} for x in (0.8, 1.0)]
    a = aggregate(runs); assert abs(a["accuracy_mean"] - .9) < 1e-9 and abs(a["accuracy_std"] - .1) < 1e-9
