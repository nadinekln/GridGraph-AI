import pytest
from rdflib import Graph, Literal, RDF, XSD
from gridgraph.knowledge_graph.builder import build_static, static_subgraph, add_predictions
from gridgraph.knowledge_graph.ontology import build_ontology, GG, ID
from gridgraph.knowledge_graph.shacl import validate
from gridgraph.knowledge_graph import queries as Q
import pandas as pd

@pytest.fixture()
def kg(tiny_raw):
    g = build_ontology(); build_static(g, tiny_raw); return g

def test_ontology_classes_and_roundtrip(kg, tmp_path):
    assert (GG.PowerLine, RDF.type, __import__("rdflib").OWL.Class) in kg
    p = tmp_path / "k.ttl"; kg.serialize(p, format="turtle"); g2 = Graph().parse(p, format="turtle"); assert len(g2) == len(kg)

def test_static_graph_counts(kg):
    assert len(list(kg.subjects(RDF.type, GG.Substation))) == 6 and len(list(kg.subjects(RDF.type, GG.PowerLine))) == 6

def test_shacl_conforms(kg):
    assert validate(kg)["conforms"]

def test_shacl_detects_malformed(kg):
    kg.add((ID["line/99"], RDF.type, GG.PowerLine)); kg.add((ID["line/99"], GG.lineId, Literal("abc")))
    v = validate(kg); assert not v["conforms"] and v["n_violations"] >= 3

def test_shacl_prediction_probability_range(kg):
    add_predictions(kg, pd.DataFrame({"obs_id": [1], "model": ["m"], "family": ["f"], "probability": [1.7], "label": [1], "threshold": [.5]}), 12)
    kg.add((ID["obs/1"], RDF.type, GG.Observation)); assert not validate(kg)["conforms"]

def test_sparql_components_and_neighbours(kg):
    r = Q.run(kg, "components_at_substation", sub=1); names = {x[2] for x in r["rows"]}
    assert {"l0", "l1", "ld0"} <= names
    nb = Q.run(kg, "neighbour_substations", sub=0); assert len(nb["rows"]) >= 1

def test_owlrl_symmetry():
    import owlrl
    g = build_ontology(); g.add((ID["sub/0"], GG.adjacentTo, ID["sub/1"]))
    owlrl.DeductiveClosure(owlrl.OWLRL_Semantics).expand(g); assert (ID["sub/1"], GG.adjacentTo, ID["sub/0"]) in g
