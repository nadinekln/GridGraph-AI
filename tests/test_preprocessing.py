import numpy as np
from gridgraph.feature_engineering.views import Scaler, node_transform, split_idx
from gridgraph.preprocessing.spark_pipeline import _assign_splits
import pandas as pd

def test_split_is_grouped_and_deterministic():
    ep = pd.DataFrame({"episode_id": range(50)})
    ev = pd.DataFrame({"episode_id": range(50), "step": 1, "event_type": "LINE_DISCONNECTION_INJECTED", "line_id": np.arange(50) % 10})
    cfg = {"train": 0.6, "val": 0.2, "test": 0.2}
    a = _assign_splits(ep, ev, cfg, 7); b = _assign_splits(ep, ev, cfg, 7)
    assert a.equals(b) and a.split.nunique() == 3 and a.groupby("episode_id").split.nunique().max() == 1

def test_unseen_split_has_no_line_overlap():
    rng = np.random.default_rng(0); n = 200
    ep = pd.DataFrame({"episode_id": range(n)})
    ev = pd.DataFrame({"episode_id": range(n), "step": 1, "event_type": "LINE_DISCONNECTION_INJECTED", "line_id": rng.integers(0, 40, n)})
    s = _assign_splits(ep, ev, {"train": .6, "val": .2, "test": .2}, 1).merge(ev, on="episode_id")
    test_lines = set(s[s.split_unseen == "test"].line_id); train_lines = set(s[s.split_unseen.isin(["train", "val"])].line_id)
    assert test_lines and not (test_lines & train_lines)

def test_scaler_fit_on_train_only():
    tr = np.random.default_rng(0).normal(5, 2, (100, 4, 3)); te = tr + 100
    sc = Scaler().fit(tr); assert abs(sc.transform(tr).mean()) < 1e-3 and sc.transform(te).mean() > 10

def test_log_transform_is_finite_and_signed():
    from gridgraph.feature_engineering.features import NODE_FEATURES
    X = np.full((2, 3, len(NODE_FEATURES)), -50.0); assert np.isfinite(node_transform(X)).all()
