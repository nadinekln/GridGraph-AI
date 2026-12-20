"""SHACL shapes + validation (pySHACL)."""
from __future__ import annotations
from pathlib import Path
from typing import Dict, Any
from rdflib import Graph

SHAPES_TTL = """
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix gg: <https://gridgraph.example.org/ontology#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix ex: <https://gridgraph.example.org/shapes#> .

ex:SubstationShape a sh:NodeShape ; sh:targetClass gg:Substation ;
  sh:property [ sh:path gg:subId ; sh:datatype xsd:integer ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path gg:name ; sh:datatype xsd:string ; sh:minCount 1 ] ;
  sh:property [ sh:path gg:belongsTo ; sh:class gg:ElectricalNetwork ; sh:minCount 1 ] .

ex:PowerLineShape a sh:NodeShape ; sh:targetClass gg:PowerLine ;
  sh:property [ sh:path gg:lineId ; sh:datatype xsd:integer ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path gg:originSubstation ; sh:class gg:Substation ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path gg:extremitySubstation ; sh:class gg:Substation ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path gg:belongsTo ; sh:class gg:ElectricalNetwork ; sh:minCount 1 ] .

ex:LoadShape a sh:NodeShape ; sh:targetClass gg:Load ;
  sh:property [ sh:path gg:loadId ; sh:datatype xsd:integer ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path gg:locatedAt ; sh:class gg:Substation ; sh:minCount 1 ; sh:maxCount 1 ] .

ex:GeneratorShape a sh:NodeShape ; sh:targetClass gg:Generator ;
  sh:property [ sh:path gg:genId ; sh:datatype xsd:integer ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path gg:locatedAt ; sh:class gg:Substation ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path gg:pMax ; sh:datatype xsd:double ; sh:minCount 1 ] ;
  sh:property [ sh:path gg:pMin ; sh:datatype xsd:double ; sh:minCount 1 ] .

ex:StorageShape a sh:NodeShape ; sh:targetClass gg:StorageUnit ;
  sh:property [ sh:path gg:locatedAt ; sh:class gg:Substation ; sh:minCount 1 ; sh:maxCount 1 ] .

ex:ObservationShape a sh:NodeShape ; sh:targetClass gg:Observation ;
  sh:property [ sh:path gg:obsId ; sh:datatype xsd:integer ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path gg:observedAt ; sh:datatype xsd:dateTime ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path gg:inEpisode ; sh:class gg:Episode ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path gg:maxRho ; sh:datatype xsd:double ; sh:minInclusive 0 ; sh:maxCount 1 ] ;
  sh:property [ sh:path gg:nLinesOut ; sh:datatype xsd:integer ; sh:minInclusive 0 ] ;
  sh:property [ sh:path gg:hasMeasurement ; sh:class gg:ComponentState ] ;
  sh:property [ sh:path gg:hasPrediction ; sh:class gg:Prediction ] .

ex:ComponentStateShape a sh:NodeShape ; sh:targetClass gg:ComponentState ;
  sh:property [ sh:path gg:aboutComponent ; sh:class gg:PowerLine ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path gg:rho ; sh:datatype xsd:double ; sh:minInclusive 0 ; sh:minCount 1 ] ;
  sh:property [ sh:path gg:status ; sh:datatype xsd:integer ; sh:in ( 0 1 ) ; sh:minCount 1 ] ;
  sh:property [ sh:path gg:stateKind ; sh:in ( "DISCONNECTED" "OVERLOAD" "NEAR_LIMIT" ) ; sh:minCount 1 ] .

ex:EventShape a sh:NodeShape ; sh:targetClass gg:OperationalEvent ;
  sh:property [ sh:path gg:observedAt ; sh:datatype xsd:dateTime ; sh:minCount 1 ] ;
  sh:property [ sh:path gg:inEpisode ; sh:class gg:Episode ; sh:minCount 1 ] ;
  sh:property [ sh:path gg:affectsComponent ; sh:class gg:PowerLine ] .

ex:LineDisconnectionShape a sh:NodeShape ; sh:targetClass gg:LineDisconnectionEvent ;
  sh:property [ sh:path gg:affectsComponent ; sh:minCount 1 ] .

ex:PredictionShape a sh:NodeShape ; sh:targetClass gg:Prediction ;
  sh:property [ sh:path gg:probability ; sh:datatype xsd:double ; sh:minInclusive 0 ; sh:maxInclusive 1 ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path gg:predictedLabel ; sh:in ( 0 1 ) ; sh:minCount 1 ] ;
  sh:property [ sh:path gg:generatedByModel ; sh:class gg:PredictiveModel ; sh:minCount 1 ; sh:maxCount 1 ] .
"""

def shapes_graph() -> Graph:
    return Graph().parse(data=SHAPES_TTL, format="turtle")

def validate(data: Graph, report_path: Path | None = None) -> Dict[str, Any]:
    """Validate `data` against the shapes. Returns summary dict (conforms, n_violations, by shape/path)."""
    import pyshacl, time
    from rdflib.namespace import SH
    t = time.perf_counter()
    conforms, rg, text = pyshacl.validate(data, shacl_graph=shapes_graph(), inference=None, advanced=False, abort_on_first=False)
    by: Dict[str, int] = {}
    for r in rg.subjects(SH.resultSeverity, None):
        src = str(rg.value(r, SH.sourceShape)); path = str(rg.value(r, SH.resultPath) or "")
        k = f"{src.split('#')[-1]}:{path.split('#')[-1]}"; by[k] = by.get(k, 0) + 1
    out = {"conforms": bool(conforms), "n_violations": sum(by.values()), "violations_by_shape_path": by,
           "seconds": time.perf_counter() - t}
    if report_path:
        Path(report_path).write_text(text)
    return out
