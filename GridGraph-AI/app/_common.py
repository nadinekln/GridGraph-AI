"""Shared helpers for the Streamlit pages (cached loading + friendly missing-data errors)."""
import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import streamlit as st
import numpy as np, pandas as pd

@st.cache_resource(show_spinner="Loading data and trained models ...")
def service():
    from gridgraph.api.service import PredictionService
    return PredictionService()

@st.cache_resource(show_spinner="Parsing the RDF knowledge graph (first load takes ~1 min) ...")
def kg():
    from rdflib import Graph
    from gridgraph.utils.config import all_configs, path
    d = path(all_configs()["config"], "data_kg")
    for fn in ("gridgraph_kg_with_predictions.ttl", "gridgraph_kg.ttl"):
        if (d / fn).exists(): return Graph().parse(d / fn, format="turtle")
    raise FileNotFoundError("Knowledge graph not built. Run: python scripts/build_knowledge_graph.py")

def guard(need_kg: bool = False):
    """Return (service, kg|None) or stop the page with an actionable message."""
    try:
        s = service(); g = kg() if need_kg else None; return s, g
    except Exception as e:  # ArtifactsMissing / FileNotFoundError / anything else
        st.error(f"Pipeline outputs are missing or unreadable: {e}")
        st.info("Run the pipeline first (see README): `python scripts/download_data.py`, `scripts/preprocess_data.py`, `scripts/build_knowledge_graph.py`, `scripts/train_baselines.py`, `scripts/train_gnn.py`.")
        st.stop()

def results(name: str):
    p = ROOT / "reports" / "results" / name
    return json.loads(p.read_text()) if p.exists() else None

def static_tables():
    raw = ROOT / "data" / "raw"
    return {n: pd.read_csv(raw / f"static_{n}.csv") for n in ("substations", "lines", "loads", "gens")}
