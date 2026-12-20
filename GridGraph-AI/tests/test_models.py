import numpy as np, pytest, torch
import gridgraph.compat  # noqa
from gridgraph.graph_ml.models import GridGNN
from gridgraph.baseline_ml.train import make_model
from gridgraph.utils.config import load_config

@pytest.mark.parametrize("arch", ["graphsage", "gat"])
def test_gnn_forward_backward(arch):
    B, n, F = 4, 6, 5; x = torch.randn(B * n, F); e = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]]); ei = torch.cat([e + k * n for k in range(B)], 1)
    ei = torch.cat([ei, ei.flip(0)], 1); b = torch.arange(B).repeat_interleave(n)
    m = GridGNN(F, 16, 2, arch, 2, 0.1, n_global=3); out = m(x, ei, b, B, torch.randn(B, 3)); assert out.shape == (B,)
    out.sum().backward(); assert all(p.grad is not None for p in m.parameters() if p.requires_grad)

def test_gnn_learns_toy_signal():
    torch.manual_seed(0); B, n = 64, 5; x = torch.randn(B * n, 3); y = (x.view(B, n, 3)[:, :, 0].max(1).values > 1.0).float()
    ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]]); ei = torch.cat([ei + k * n for k in range(B)], 1); ei = torch.cat([ei, ei.flip(0)], 1); b = torch.arange(B).repeat_interleave(n)
    m = GridGNN(3, 16, 2, "graphsage", 2, 0.0); opt = torch.optim.Adam(m.parameters(), 0.02); l0 = None
    for _ in range(60):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x, ei, b, B), y); opt.zero_grad(); loss.backward(); opt.step(); l0 = l0 or loss.item()
    assert loss.item() < 0.7 * l0

@pytest.mark.parametrize("fam", ["random_forest", "xgboost", "logistic_regression"])
def test_baselines_fit_predict_and_reproducible(fam, tmp_path):
    import joblib
    rng = np.random.default_rng(0); X = rng.normal(size=(200, 6)); y = (X[:, 0] > 0.5).astype(int); mc = load_config("models")
    p1 = make_model(fam, mc, 0).fit(X, y).predict_proba(X)[:, 1]; p2 = make_model(fam, mc, 0).fit(X, y).predict_proba(X)[:, 1]
    assert np.allclose(p1, p2) and ((p1 > .5) == y).mean() > 0.9
    m = make_model(fam, mc, 0).fit(X, y); joblib.dump(m, tmp_path / "m.joblib"); assert np.allclose(joblib.load(tmp_path / "m.joblib").predict_proba(X), m.predict_proba(X))
