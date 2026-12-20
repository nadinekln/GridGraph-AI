import numpy as np
from rdflib import Literal, RDF, XSD
from gridgraph.reasoning.datalog import Datalog, Rule
from gridgraph.reasoning import rules as R
from gridgraph.reasoning.kg_facts import line_substations_from_kg, observation_facts_from_kg
from gridgraph.knowledge_graph.builder import build_static
from gridgraph.knowledge_graph.ontology import build_ontology, GG, ID

TOPO = {0: (0, 1), 1: (1, 2), 2: (2, 3), 3: (3, 0)}

def test_datalog_transitive_closure_and_trace():
    rules = [Rule("b", ("path", "X", "Y"), (("e", "X", "Y"),)), Rule("r", ("path", "X", "Z"), (("path", "X", "Y"), ("e", "Y", "Z"), ("!=", "X", "Z")))]
    res = Datalog(rules).run([("e", 1, 2), ("e", 2, 3), ("e", 3, 4)])
    assert (("path", 1, 4)) in res.derived["path"] and res.trace[("path", 1, 4)][0] == "r"

def test_overload_and_trip_risk():
    eng = Datalog(R.RULES, R.line_at_facts(TOPO))
    res = eng.run([("near_limit", 1), ("overload", 1), ("at_overflow_limit", 1)])
    assert ("trip_risk", 1) in res.derived["trip_risk"] and {("overload_at_sub", 1, 1), ("overload_at_sub", 2, 1)} <= res.derived["overload_at_sub"]

def test_co_stress_cluster_and_exposure():
    eng = Datalog(R.RULES, R.line_at_facts(TOPO))
    res = eng.run([("near_limit", 0), ("near_limit", 1), ("near_limit", 2), ("out_of_service", 3)])
    assert ("co_stressed", 0, 1) in res.derived["co_stressed"]
    assert ("stress_cluster", 0, 2) in res.derived["stress_cluster"]       # transitive via 1
    assert ("exposed_stress", 0, 3) in res.derived["exposed_stress"] and ("exposed_stress", 2, 3) in res.derived["exposed_stress"]
    g, nd = R.features_from_result(res, 4, TOPO); assert g[3] == 3 and nd[:, 4].sum() >= 3

def test_no_facts_no_conclusions():
    res = Datalog(R.RULES, R.line_at_facts(TOPO)).run([]); assert not res.derived

def test_observation_facts_thresholds():
    rho = np.array([0.5, 0.95, 1.2, 0.0]); st = np.array([1, 1, 1, 0]); ov = np.array([0, 0, 2, 0])
    f = set(R.observation_facts(rho, st, ov, 0.9, 1.0))
    assert f == {("out_of_service", 3), ("near_limit", 1), ("near_limit", 2), ("overload", 2), ("at_overflow_limit", 2)}

def test_kg_facts_match_array_facts(tiny_raw):
    g = build_ontology(); build_static(g, tiny_raw)
    topo = line_substations_from_kg(g); assert topo[0] == (0, 1) and len(topo) == 6
    for l, (kind, rho, ov, st) in {2: ("OVERLOAD", 1.1, 2, 1), 4: ("DISCONNECTED", 0.0, 0, 0), 5: ("NEAR_LIMIT", .93, 0, 1)}.items():
        s = ID[f"state/7_{l}"]; g.add((s, RDF.type, GG.ComponentState)); g.add((s, GG.aboutComponent, ID[f"line/{l}"]))
        g.add((s, GG.stateKind, Literal(kind))); g.add((s, GG.timestepOverflow, Literal(ov, datatype=XSD.integer))); g.add((ID["obs/7"], GG.hasMeasurement, s))
    rho = np.array([.1, .1, 1.1, .1, 0, .93]); st = np.array([1, 1, 1, 1, 0, 1]); ov = np.array([0, 0, 2, 0, 0, 0])
    assert set(observation_facts_from_kg(g, 7)) == set(R.observation_facts(rho, st, ov, 0.9, 1.0))
