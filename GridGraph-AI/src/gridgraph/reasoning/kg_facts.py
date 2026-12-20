"""Extract Datalog facts from the RDF knowledge graph through SPARQL (the KG supplies
the topology used by the rules, and the per-observation component states for explanations)."""
from __future__ import annotations
from typing import Dict, List, Tuple
from rdflib import Graph
from gridgraph.knowledge_graph.queries import PREFIX
from .datalog import Fact

def _id(uri) -> int: return int(str(uri).rsplit("/", 1)[-1].split("_")[-1])

def line_substations_from_kg(g: Graph) -> Dict[int, Tuple[int, int]]:
    q = PREFIX + "SELECT ?l ?a ?b WHERE { ?l a gg:PowerLine ; gg:originSubstation ?a ; gg:extremitySubstation ?b }"
    return {_id(l): (_id(a), _id(b)) for l, a, b in g.query(q)}

def observation_facts_from_kg(g: Graph, obs_id: int, overflow_allowed: int = 2) -> List[Fact]:
    """Dynamic facts reconstructed ONLY from ComponentState nodes of the KG (sparse model)."""
    q = PREFIX + f"""SELECT ?l ?kind ?ov WHERE {{ <https://gridgraph.example.org/id/obs/{obs_id}> gg:hasMeasurement ?s .
        ?s gg:aboutComponent ?l ; gg:stateKind ?kind ; gg:timestepOverflow ?ov }}"""
    f: List[Fact] = []
    for l, kind, ov in g.query(q):
        l = _id(l); kind = str(kind)
        if kind == "DISCONNECTED": f.append(("out_of_service", l)); continue
        f.append(("near_limit", l))
        if kind == "OVERLOAD":
            f.append(("overload", l))
            if int(ov) >= overflow_allowed: f.append(("at_overflow_limit", l))
    return f
