"""Library of executable SPARQL queries over the GridGraph knowledge graph."""
from __future__ import annotations
import time
from typing import Dict, Any, List
from rdflib import Graph

PREFIX = """PREFIX gg: <https://gridgraph.example.org/ontology#>
PREFIX id: <https://gridgraph.example.org/id/>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""
# name -> (description, parameters, query-body)
QUERIES: Dict[str, Dict[str, Any]] = {
    "components_at_substation": {
        "desc": "All components connected to a substation (lines at either end, loads, generators, storage).",
        "params": {"sub": 7},
        "q": """SELECT ?kind ?component ?name WHERE {
  { ?component gg:originSubstation <https://gridgraph.example.org/id/sub/{sub}> } UNION { ?component gg:extremitySubstation <https://gridgraph.example.org/id/sub/{sub}> }
  UNION { ?component gg:locatedAt <https://gridgraph.example.org/id/sub/{sub}> }
  ?component a ?kind ; gg:name ?name .
  FILTER(?kind IN (gg:PowerLine, gg:Load, gg:Generator, gg:StorageUnit)) } ORDER BY ?kind ?name"""},
    "neighbour_substations": {
        "desc": "Substations adjacent to a given substation (joined by a power line).",
        "params": {"sub": 7},
        "q": """SELECT DISTINCT ?neighbour ?subId WHERE { <https://gridgraph.example.org/id/sub/{sub}> gg:adjacentTo ?neighbour . ?neighbour gg:subId ?subId } ORDER BY ?subId"""},
    "observation_component_states": {
        "desc": "Non-nominal component states recorded for one observation.",
        "params": {"obs": 0},
        "q": """SELECT ?line ?kind ?rho ?status WHERE { <https://gridgraph.example.org/id/obs/{obs}> gg:hasMeasurement ?s . ?s gg:aboutComponent ?line ;
  gg:stateKind ?kind ; gg:rho ?rho ; gg:status ?status } ORDER BY DESC(?rho)"""},
    "observations_for_component": {
        "desc": "Observations in which a given line was disconnected / near limit / overloaded.",
        "params": {"line": 10, "limit": 20},
        "q": """SELECT ?obs ?kind ?rho ?t WHERE { ?s gg:aboutComponent <https://gridgraph.example.org/id/line/{line}> ; gg:stateKind ?kind ; gg:rho ?rho .
  ?obs gg:hasMeasurement ?s ; gg:observedAt ?t } ORDER BY DESC(?rho) LIMIT {limit}"""},
    "abnormal_components": {
        "desc": "Components involved in abnormal states (OVERLOAD or DISCONNECTED) in a given observation, with their substations.",
        "params": {"obs": 0},
        "q": """SELECT ?line ?kind ?subO ?subE WHERE { <https://gridgraph.example.org/id/obs/{obs}> gg:hasMeasurement ?s . ?s gg:aboutComponent ?line ; gg:stateKind ?kind .
  FILTER(?kind IN ("OVERLOAD","DISCONNECTED")) ?line gg:originSubstation ?subO ; gg:extremitySubstation ?subE }"""},
    "events_for_component": {
        "desc": "Operational events that affect a line, with episode and time.",
        "params": {"line": 10, "limit": 20},
        "q": """SELECT ?event ?type ?episode ?t WHERE { ?event gg:affectsComponent <https://gridgraph.example.org/id/line/{line}> ; gg:eventType ?type ;
  gg:inEpisode ?episode ; gg:observedAt ?t } ORDER BY ?t LIMIT {limit}"""},
    "observation_events": {
        "desc": "Injected events that precede (or coincide with) an observation within its episode.",
        "params": {"obs": 0},
        "q": """SELECT ?event ?line ?step WHERE { <https://gridgraph.example.org/id/obs/{obs}> gg:followsEvent ?event . ?event gg:affectsComponent ?line ; gg:step ?step }"""},
    "prediction_with_evidence": {
        "desc": "Predictions for an observation together with supporting graph evidence (component states, preceding events).",
        "params": {"obs": 0},
        "q": """SELECT ?model ?prob ?label ?evidenceLine ?evidenceKind ?evidenceRho WHERE {
  <https://gridgraph.example.org/id/obs/{obs}> gg:hasPrediction ?p . ?p gg:generatedByModel ?m ; gg:probability ?prob ; gg:predictedLabel ?label . ?m gg:modelName ?model .
  OPTIONAL { <https://gridgraph.example.org/id/obs/{obs}> gg:hasMeasurement ?s . ?s gg:aboutComponent ?evidenceLine ; gg:stateKind ?evidenceKind ; gg:rho ?evidenceRho } }
  ORDER BY ?model DESC(?evidenceRho)"""},
    "most_frequently_stressed_lines": {
        "desc": "Lines most often in OVERLOAD state across all observations.",
        "params": {"limit": 10},
        "q": """SELECT ?line (COUNT(?s) AS ?n) WHERE { ?s gg:stateKind "OVERLOAD" ; gg:aboutComponent ?line } GROUP BY ?line ORDER BY DESC(?n) LIMIT {limit}"""},
    "co_stressed_line_pairs_at_substation": {
        "desc": "Pairs of near-limit/overloaded lines sharing a substation within one observation (topological co-occurrence, not causality).",
        "params": {"obs": 0},
        "q": """SELECT ?l1 ?l2 ?sub WHERE { <https://gridgraph.example.org/id/obs/{obs}> gg:hasMeasurement ?s1, ?s2 . ?s1 gg:aboutComponent ?l1 ; gg:stateKind ?k1 . ?s2 gg:aboutComponent ?l2 ; gg:stateKind ?k2 .
  FILTER(?k1 != "DISCONNECTED" && ?k2 != "DISCONNECTED" && STR(?l1) < STR(?l2))
  { ?l1 gg:originSubstation ?sub } UNION { ?l1 gg:extremitySubstation ?sub }
  { ?l2 gg:originSubstation ?sub } UNION { ?l2 gg:extremitySubstation ?sub } }"""},
}

def render(name: str, **params) -> str:
    spec = QUERIES[name]; p = {**spec["params"], **params}; q = spec["q"]
    for k, v in p.items():
        q = q.replace("{" + k + "}", str(v))
    return PREFIX + q

def run(g: Graph, name: str, **params) -> Dict[str, Any]:
    q = render(name, **params); t = time.perf_counter()
    res = g.query(q); rows = [[str(c) if c is not None else None for c in r] for r in res]
    return {"name": name, "vars": [str(v) for v in res.vars], "rows": rows, "seconds": time.perf_counter() - t, "query": q}

def run_raw(g: Graph, query: str) -> Dict[str, Any]:
    t = time.perf_counter(); res = g.query(query if "PREFIX" in query else PREFIX + query)
    return {"vars": [str(v) for v in res.vars], "rows": [[str(c) if c is not None else None for c in r] for r in res], "seconds": time.perf_counter() - t}
