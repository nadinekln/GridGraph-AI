import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, pytest
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

@pytest.fixture()
def tiny_raw(tmp_path):
    """SYNTHETIC 6-substation ring grid -- used ONLY for unit tests (never for reported results)."""
    n = 6
    pd.DataFrame({"sub_id": range(n), "name": [f"sub_{i}" for i in range(n)], "n_elements": 3, "x": np.arange(n, dtype=float), "y": 0.0}).to_csv(tmp_path / "static_substations.csv", index=False)
    pd.DataFrame({"line_id": range(n), "name": [f"l{i}" for i in range(n)], "sub_or": range(n), "sub_ex": [(i + 1) % n for i in range(n)]}).to_csv(tmp_path / "static_lines.csv", index=False)
    pd.DataFrame({"load_id": [0, 1], "name": ["ld0", "ld1"], "sub_id": [1, 4]}).to_csv(tmp_path / "static_loads.csv", index=False)
    pd.DataFrame({"gen_id": [0], "name": ["g0"], "sub_id": [0], "type": ["thermal"], "pmax": [100.0], "pmin": [0.0]}).to_csv(tmp_path / "static_gens.csv", index=False)
    pd.DataFrame({"storage_id": [0], "name": ["s0"], "sub_id": [2]}).to_csv(tmp_path / "static_storage.csv", index=False)
    return tmp_path

@pytest.fixture()
def tiny_tables(tiny_raw):
    obs = pd.DataFrame({"obs_id": [0, 1, 2], "episode_id": [0, 0, 0], "step": [0, 3, 6], "timestamp": pd.date_range("2050-01-01", periods=3, freq="15min")})
    lo = pd.DataFrame({"obs_id": np.repeat([0, 1, 2], 6), "line_id": np.tile(np.arange(6), 3), "rho": 0.5, "status": 1, "p_or": 1.0, "q_or": 0.0, "v_or": 100.0, "a_or": 1.0, "timestep_overflow": 0})
    return {"observations": obs, "line_obs": lo, "static_lines": pd.read_csv(tiny_raw / "static_lines.csv")}
