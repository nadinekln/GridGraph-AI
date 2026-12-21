#!/usr/bin/env python
"""Build the RDF knowledge graph, validate with SHACL, run the example SPARQL queries."""
import _bootstrap, json, sys, time
from gridgraph.utils.config import all_configs, path, get_logger
log = get_logger("build_kg")

def main() -> int:
    c = all_configs(); cfg = c["config"]; raw, gold, kgd, res = (path(cfg, k) for k in ("data_raw", "data_gold", "data_kg", "results"))
    if not (gold / "obs_labels").exists():
        log.error("gold data missing: run scripts/download_data.py then scripts/preprocess_data.py"); return 2
    from gridgraph.knowledge_graph.builder import build_graph
    from gridgraph.knowledge_graph.shacl import validate
    from gridgraph.knowledge_graph import queries as Q
    from gridgraph.knowledge_graph.ontology import build_ontology
    g, stats = build_graph(raw, gold, c["experiments"]["rules"]["near_limit_rho"])
    t = time.perf_counter(); g.serialize(kgd / "gridgraph_kg.ttl", format="turtle"); stats["serialize_seconds"] = time.perf_counter() - t
    build_ontology().serialize(kgd / "ontology.ttl", format="turtle")
    from gridgraph.knowledge_graph.builder import static_subgraph
    sg = static_subgraph(g); sg.serialize(kgd / "static_kg.ttl", format="turtle"); stats["static_kg_triples"] = len(sg)
    v = validate(g, res / "shacl_report.txt"); stats["shacl"] = v
    from rdflib import RDF
    cls, rel = {}, {}
    for s, p, o in g:
        rel[str(p).split("#")[-1].split("/")[-1]] = rel.get(str(p).split("#")[-1].split("/")[-1], 0) + 1
        if p == RDF.type and str(o).startswith(str(__import__("gridgraph.knowledge_graph.ontology", fromlist=["GG"]).GG)):
            k = str(o).split("#")[-1]; cls[k] = cls.get(k, 0) + 1
    stats["class_distribution"] = dict(sorted(cls.items(), key=lambda x: -x[1]))
    stats["predicate_distribution"] = dict(sorted(rel.items(), key=lambda x: -x[1])[:25]); stats["n_entities"] = sum(cls.values())
    lat = {}
    for name in Q.QUERIES:
        r = Q.run(g, name); lat[name] = {"seconds": r["seconds"], "n_rows": len(r["rows"])}
    stats["sparql_latency"] = lat
    (res / "kg_statistics.json").write_text(json.dumps(stats, indent=2, default=str))
    log.info("triples=%d conforms=%s violations=%d build=%.1fs", stats["total_triples"], v["conforms"], v["n_violations"], stats["construction_seconds"])
    return 0 if v["conforms"] else 1
if __name__ == "__main__":
    sys.exit(main())
