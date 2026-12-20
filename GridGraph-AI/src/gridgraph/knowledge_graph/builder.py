"""Transform the real gold/silver tables into an RDF knowledge graph.

Scalable observation model: every Observation gets a handful of global summary
triples; per-component `ComponentState` nodes are materialised ONLY for lines that
are disconnected or near their thermal limit (rho >= near_limit_rho). Dense
measurements remain in Parquet (referenced by obsId).
"""
from __future__ import annotations
import time
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd, numpy as np
from rdflib import Graph, Literal, RDF, RDFS, XSD, URIRef
from .ontology import GG, ID, build_ontology
from gridgraph.utils.config import get_logger

log = get_logger("kg")
T0 = pd.Timestamp("2050-02-14 00:00:00")  # chronic start (from the env's start_datetime.info); 5-min steps


def _l(v, dt): return Literal(v, datatype=dt)
def _i(v): return Literal(int(v), datatype=XSD.integer)
def _d(v): return Literal(float(v), datatype=XSD.double)


def build_static(g: Graph, raw: Path) -> None:
    sub = pd.read_csv(raw / "static_substations.csv"); ln = pd.read_csv(raw / "static_lines.csv")
    ld = pd.read_csv(raw / "static_loads.csv"); ge = pd.read_csv(raw / "static_gens.csv"); st = pd.read_csv(raw / "static_storage.csv")
    net = ID["network/l2rpn_wcci_2022"]
    g.add((net, RDF.type, GG.ElectricalNetwork)); g.add((net, GG.name, Literal("Grid2Op l2rpn_wcci_2022")))
    for r in sub.itertuples():
        s = ID[f"sub/{r.sub_id}"]
        g.add((s, RDF.type, GG.Substation)); g.add((s, GG.subId, _i(r.sub_id))); g.add((s, GG.name, Literal(r.name)))
        g.add((s, GG.belongsTo, net))
        if not np.isnan(r.x): g.add((s, GG.x, _d(r.x))); g.add((s, GG.y, _d(r.y)))
    adj = set()
    for r in ln.itertuples():
        l = ID[f"line/{r.line_id}"]
        g.add((l, RDF.type, GG.PowerLine)); g.add((l, GG.lineId, _i(r.line_id))); g.add((l, GG.name, Literal(r.name)))
        g.add((l, GG.belongsTo, net))
        g.add((l, GG.originSubstation, ID[f"sub/{r.sub_or}"])); g.add((l, GG.extremitySubstation, ID[f"sub/{r.sub_ex}"]))
        adj.add((int(r.sub_or), int(r.sub_ex)))
    for a, b in adj:
        g.add((ID[f"sub/{a}"], GG.adjacentTo, ID[f"sub/{b}"]))   # symmetric closure added by OWL-RL
    for r in ld.itertuples():
        x = ID[f"load/{r.load_id}"]; g.add((x, RDF.type, GG.Load)); g.add((x, GG.loadId, _i(r.load_id)))
        g.add((x, GG.name, Literal(r.name))); g.add((x, GG.locatedAt, ID[f"sub/{r.sub_id}"])); g.add((x, GG.belongsTo, net))
    for r in ge.itertuples():
        x = ID[f"gen/{r.gen_id}"]; g.add((x, RDF.type, GG.Generator)); g.add((x, GG.genId, _i(r.gen_id)))
        g.add((x, GG.name, Literal(r.name))); g.add((x, GG.locatedAt, ID[f"sub/{r.sub_id}"])); g.add((x, GG.belongsTo, net))
        g.add((x, GG.generatorType, Literal(str(r.type)))); g.add((x, GG.pMax, _d(r.pmax))); g.add((x, GG.pMin, _d(r.pmin)))
    for r in st.itertuples():
        x = ID[f"storage/{r.storage_id}"]; g.add((x, RDF.type, GG.StorageUnit)); g.add((x, GG.storageId, _i(r.storage_id)))
        g.add((x, GG.name, Literal(r.name))); g.add((x, GG.locatedAt, ID[f"sub/{r.sub_id}"])); g.add((x, GG.belongsTo, net))


def build_operational(g: Graph, raw: Path, gold: Path, near_limit_rho: float) -> Dict[str, int]:
    lab = pd.read_parquet(gold / "obs_labels"); gf = pd.read_parquet(gold / "global_features")
    o = lab.merge(gf, on="obs_id")
    ep = pd.read_csv(raw / "episodes.csv"); ev = pd.read_csv(raw / "events.csv")
    for r in ep.itertuples():
        e = ID[f"episode/{r.episode_id}"]; g.add((e, RDF.type, GG.Episode)); g.add((e, GG.episodeId, _i(r.episode_id)))
    # events
    ev = ev.sort_values(["episode_id", "step"]).reset_index(drop=True); ev["k"] = ev.groupby("episode_id").cumcount()
    ev_by_ep: Dict[int, list] = {}
    for r in ev.itertuples():
        x = ID[f"event/{r.episode_id}_{r.k}"]
        cls = GG.LineDisconnectionEvent if r.event_type == "LINE_DISCONNECTION_INJECTED" else GG.GridCollapseEvent
        g.add((x, RDF.type, cls)); g.add((x, GG.eventType, Literal(r.event_type))); g.add((x, GG.step, _i(r.step)))
        g.add((x, GG.observedAt, _l((T0 + pd.Timedelta(minutes=5 * int(r.step))).isoformat(), XSD.dateTime)))
        g.add((x, GG.inEpisode, ID[f"episode/{r.episode_id}"]))
        if r.line_id >= 0: g.add((x, GG.affectsComponent, ID[f"line/{r.line_id}"]))
        ev_by_ep.setdefault(r.episode_id, []).append((x, int(r.step), r.event_type))
    # observations
    for r in o.itertuples():
        x = ID[f"obs/{r.obs_id}"]
        g.add((x, RDF.type, GG.Observation)); g.add((x, GG.obsId, _i(r.obs_id))); g.add((x, GG.step, _i(r.step)))
        g.add((x, GG.observedAt, _l(pd.Timestamp(r.timestamp).isoformat(), XSD.dateTime)))
        g.add((x, GG.inEpisode, ID[f"episode/{r.episode_id}"])); g.add((x, GG.splitName, Literal(r.split)))
        g.add((x, GG.maxRho, _d(r.g_rho_max))); g.add((x, GG.meanRho, _d(r.g_rho_mean))); g.add((x, GG.nLinesOut, _i(r.g_n_lines_out)))
        g.add((x, GG.nNearLimit, _i(r.g_n_near_limit))); g.add((x, GG.nOverload, _i(r.g_n_overload)))
        g.add((x, GG.totalLoadP, _d(r.g_load_p))); g.add((x, GG.totalGenP, _d(r.g_gen_p)))
        for (ex, estep, et) in ev_by_ep.get(r.episode_id, []):
            if et == "LINE_DISCONNECTION_INJECTED" and estep <= r.step:
                g.add((x, GG.followsEvent, ex))
    # sparse component states
    import pyarrow.dataset as ds
    tbl = ds.dataset(str(gold / "line_features")).to_table(columns=["obs_id", "line_id", "rho", "status", "p_or", "timestep_overflow"]).to_pandas()
    tbl = tbl[(tbl.rho >= near_limit_rho) | (tbl.status == 0)]
    n_states = 0
    for r in tbl.itertuples():
        s = ID[f"state/{r.obs_id}_{r.line_id}"]
        kind = "DISCONNECTED" if r.status == 0 else ("OVERLOAD" if r.rho >= 1.0 else "NEAR_LIMIT")
        g.add((s, RDF.type, GG.ComponentState)); g.add((s, GG.aboutComponent, ID[f"line/{r.line_id}"]))
        g.add((s, GG.rho, _d(r.rho))); g.add((s, GG.status, _i(r.status))); g.add((s, GG.flowP, _d(r.p_or)))
        g.add((s, GG.timestepOverflow, _i(r.timestep_overflow))); g.add((s, GG.stateKind, Literal(kind)))
        g.add((ID[f"obs/{r.obs_id}"], GG.hasMeasurement, s)); n_states += 1
    return {"observations": len(o), "component_states": n_states, "events": len(ev), "episodes": len(ep)}


def add_predictions(g: Graph, preds: pd.DataFrame, horizon: int) -> int:
    """preds columns: obs_id, model, family, probability, label, threshold."""
    n = 0
    for m, fam in preds[["model", "family"]].drop_duplicates().itertuples(index=False):
        x = ID[f"model/{m}"]; g.add((x, RDF.type, GG.PredictiveModel)); g.add((x, GG.modelName, Literal(m))); g.add((x, GG.modelFamily, Literal(fam)))
    for r in preds.itertuples():
        p = ID[f"pred/{r.model}/{r.obs_id}"]
        g.add((p, RDF.type, GG.Prediction)); g.add((p, GG.probability, _d(r.probability))); g.add((p, GG.predictedLabel, _i(r.label)))
        g.add((p, GG.horizonSteps, _i(horizon))); g.add((p, GG.decisionThreshold, _d(r.threshold)))
        g.add((p, GG.generatedByModel, ID[f"model/{r.model}"])); g.add((ID[f"obs/{r.obs_id}"], GG.hasPrediction, p)); n += 1
    return n


def static_subgraph(g: Graph) -> Graph:
    """Ontology + topology (+ OWL-RL closure) without observations/states/events/episodes/predictions."""
    out = Graph()
    for pfx, ns in g.namespaces(): out.bind(pfx, ns)
    skip = ("/obs/", "/state/", "/event/", "/episode/", "/pred/", "/model/")
    for t in g:
        if not any(k in str(t[0]) for k in skip) and not any(k in str(t[2]) for k in skip): out.add(t)
    return out


def build_graph(raw: Path, gold: Path, near_limit_rho: float = 0.9, reason: bool = True) -> tuple[Graph, Dict[str, Any]]:
    stats: Dict[str, Any] = {}
    t = time.perf_counter(); g = build_ontology(); n_onto = len(g)
    build_static(g, raw); stats["static_triples"] = len(g) - n_onto
    stats["operational"] = build_operational(g, raw, gold, near_limit_rho)
    stats["construction_seconds"] = time.perf_counter() - t; stats["ontology_triples"] = n_onto
    if reason:
        import owlrl
        t = time.perf_counter(); before = len(g)
        # materialise OWL-RL entailments on the static part only (cheap, deterministic)
        static = Graph()
        for tr in g:
            if "/obs/" not in str(tr[0]) and "/state/" not in str(tr[0]) and "/event/" not in str(tr[0]) and "/episode/" not in str(tr[0]):
                static.add(tr)
        owlrl.DeductiveClosure(owlrl.OWLRL_Semantics, axiomatic_triples=False, datatype_axioms=False).expand(static)
        for tr in static: g.add(tr)
        stats["owlrl_inferred_triples"] = len(g) - before; stats["owlrl_seconds"] = time.perf_counter() - t
    stats["total_triples"] = len(g)
    log.info("KG built: %s", stats); return g, stats
