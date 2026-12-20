"""Build model-ready arrays from the gold/silver Parquet tables.

All arrays are indexed by the observation order of `obs` (sorted by obs_id).
No normalisation is done here (scalers are fitted on the training split only, later).
"""
from __future__ import annotations
import time
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np, pandas as pd
from gridgraph.utils.config import get_logger, path
from gridgraph.reasoning.datalog import Datalog
from gridgraph.reasoning import rules as R

log = get_logger("features")
NODE_FEATURES = ["n_lines_in_service", "n_lines_out", "rho_max", "rho_mean", "flow_p_abs", "flow_q_abs", "flow_a_sum",
                 "n_overflow", "n_lines", "load_p", "load_q", "n_loads", "gen_p", "gen_q", "n_gens", "v_mean"]
LOG_FEATURES = {"flow_p_abs", "flow_q_abs", "flow_a_sum", "load_p", "load_q"}
GLOBAL_FEATURES = ["g_n_lines_out", "g_rho_max", "g_rho_mean", "g_n_near_limit", "g_n_overload", "g_flow_abs", "g_gen_p", "g_load_p"]


def topology_from_kg_or_tables(cfg: Dict[str, Any]) -> Tuple[Dict[int, Tuple[int, int]], str]:
    """Line -> (sub_or, sub_ex). Preferred source is the RDF knowledge graph (SPARQL)."""
    kg = path(cfg, "data_kg") / "static_kg.ttl"
    if kg.exists():
        from rdflib import Graph
        from gridgraph.reasoning.kg_facts import line_substations_from_kg
        return line_substations_from_kg(Graph().parse(kg, format="turtle")), "knowledge_graph(SPARQL)"
    t = pd.read_csv(path(cfg, "data_raw") / "static_lines.csv")
    return {int(r.line_id): (int(r.sub_or), int(r.sub_ex)) for r in t.itertuples()}, "static_lines.csv (KG not built yet)"


def _pivot(df: pd.DataFrame, idcol: str, cols, n_obs: int, n_ent: int) -> np.ndarray:
    df = df.sort_values(["obs_id", idcol])
    assert len(df) == n_obs * n_ent, f"incomplete grid for {idcol}: {len(df)} != {n_obs}*{n_ent}"
    return df[cols].to_numpy(dtype=np.float32).reshape(n_obs, n_ent, len(cols))


def build_features(cfg: Dict[str, Any], ecfg: Dict[str, Any], use_cache: bool = True) -> Dict[str, Any]:
    gold, silver, proc = path(cfg, "data_gold"), path(cfg, "data_silver"), path(cfg, "data_processed")
    cache = proc / "features.npz"
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=True); return {k: z[k] for k in z.files}
    t0 = time.perf_counter()
    obs = pd.read_parquet(gold / "obs_labels").sort_values("obs_id").reset_index(drop=True)
    N = len(obs); ids = obs.obs_id.to_numpy()
    nf = pd.read_parquet(gold / "node_features"); nf = nf[nf.obs_id.isin(ids)]
    n_sub = nf.sub_id.nunique(); X_node = _pivot(nf, "sub_id", NODE_FEATURES, N, n_sub); del nf
    lf = pd.read_parquet(gold / "line_features"); n_line = lf.line_id.nunique()
    lcols = ["rho", "status", "p_or", "q_or", "a_or", "timestep_overflow", "v_or"]
    L = _pivot(lf, "line_id", lcols, N, n_line); del lf
    gf = pd.read_parquet(gold / "global_features").sort_values("obs_id"); G = gf[GLOBAL_FEATURES].to_numpy(np.float32)
    ge = pd.read_parquet(silver / "gen_obs"); ge = ge[ge.obs_id.isin(ids)]; gen_p = _pivot(ge, "gen_id", ["p"], N, ge.gen_id.nunique())[:, :, 0]
    ld = pd.read_parquet(silver / "load_obs"); ld = ld[ld.obs_id.isin(ids)]; load_p = _pivot(ld, "load_id", ["p"], N, ld.load_id.nunique())[:, :, 0]
    X_raw = np.concatenate([L[:, :, 0], L[:, :, 1], L[:, :, 2], L[:, :, 4], gen_p, load_p], axis=1)
    raw_names = [f"{n}_line{i}" for n in ("rho", "status", "p_or", "a_or") for i in range(n_line)] + \
                [f"gen_p_{i}" for i in range(gen_p.shape[1])] + [f"load_p_{i}" for i in range(load_p.shape[1])]
    topo, topo_src = topology_from_kg_or_tables(cfg)
    lines = pd.read_csv(path(cfg, "data_raw") / "static_lines.csv")
    assert {int(r.line_id): (int(r.sub_or), int(r.sub_ex)) for r in lines.itertuples()} == topo, "KG topology differs from static_lines.csv"
    # ---- symbolic reasoning over all observations -----------------------------------
    near, over = ecfg["rules"]["near_limit_rho"], ecfg["rules"]["overload_rho"]
    engine = Datalog(R.RULES, R.line_at_facts(topo))
    SG = np.zeros((N, len(R.SYMBOLIC_GLOBAL_NAMES)), np.float32); SN = np.zeros((N, n_sub, len(R.SYMBOLIC_NODE_NAMES)), np.float32)
    ts = time.perf_counter(); fires = {}
    for i in range(N):
        facts = R.observation_facts(L[i, :, 0], L[i, :, 1], L[i, :, 5], near, over)
        if not facts: continue
        res = engine.run(facts); SG[i], SN[i] = R.features_from_result(res, n_sub, topo)
        for k, v in res.rule_fire_counts.items(): fires[k] = fires.get(k, 0) + v
    sym_seconds = time.perf_counter() - ts
    edge_index = np.array([[topo[l][0], topo[l][1]] for l in range(n_line)], dtype=np.int64)
    out = dict(obs_id=ids, y=obs.y.to_numpy(np.int64), episode_id=obs.episode_id.to_numpy(), step=obs.step.to_numpy(),
               ttf=obs.ttf.fillna(-1).to_numpy(), split=obs.split.to_numpy().astype(str), split_unseen=obs.split_unseen.to_numpy().astype(str),
               X_node=X_node, line=L, line_cols=np.array(lcols), edge_index=edge_index, G=G, X_raw=X_raw, raw_names=np.array(raw_names),
               SG=SG, SN=SN, node_names=np.array(NODE_FEATURES), global_names=np.array(GLOBAL_FEATURES),
               sym_global_names=np.array(R.SYMBOLIC_GLOBAL_NAMES), sym_node_names=np.array(R.SYMBOLIC_NODE_NAMES),
               meta=np.array([f"topology_source={topo_src}", f"symbolic_seconds={sym_seconds:.2f}", f"rule_fire_counts={fires}",
                              f"total_seconds={time.perf_counter()-t0:.1f}"]))
    np.savez_compressed(cache, **out); log.info("features built in %.1fs (symbolic %.1fs, topology from %s)", time.perf_counter() - t0, sym_seconds, topo_src)
    return out
