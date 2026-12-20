"""Configuration, logging, seeding and timing helpers."""
from __future__ import annotations
import logging, os, random, time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict
import numpy as np
import yaml

ROOT = Path(os.environ.get("GRIDGRAPH_ROOT", Path(__file__).resolve().parents[3]))

def load_config(name: str = "config") -> Dict[str, Any]:
    """Load configs/<name>.yaml (path relative to project root)."""
    with open(ROOT / "configs" / f"{name}.yaml") as fh:
        return yaml.safe_load(fh)

def all_configs() -> Dict[str, Dict[str, Any]]:
    return {n: load_config(n) for n in ("config", "dataset", "models", "experiments")}

def path(cfg: Dict[str, Any], key: str) -> Path:
    """Resolve a path from cfg['paths'][key]; env var GRIDGRAPH_DATA_DIR overrides data root."""
    p = Path(cfg["paths"][key])
    if not p.is_absolute():
        base = Path(os.environ["GRIDGRAPH_DATA_DIR"]).parent if "GRIDGRAPH_DATA_DIR" in os.environ and key.startswith("data") else ROOT
        p = base / p
    p.mkdir(parents=True, exist_ok=True)
    return p

def get_logger(name: str = "gridgraph") -> logging.Logger:
    lg = logging.getLogger(name)
    if not lg.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        lg.addHandler(h); lg.setLevel(logging.INFO)
    return lg

def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    try:
        import torch; torch.manual_seed(seed)
    except ImportError:
        pass

@contextmanager
def timer():
    """Context manager yielding a dict with key 'seconds' filled on exit."""
    t = {}; s = time.perf_counter()
    try:
        yield t
    finally:
        t["seconds"] = time.perf_counter() - s
