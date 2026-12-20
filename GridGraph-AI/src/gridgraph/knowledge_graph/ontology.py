"""OWL ontology for GridGraph AI (built with RDFLib).

Namespaces use the reserved placeholder host `gridgraph.example.org`; replace if you
publish the ontology under a persistent URI.
"""
from rdflib import Graph, Namespace, URIRef, Literal, RDF, RDFS, OWL, XSD
from rdflib.namespace import DCTERMS

GG = Namespace("https://gridgraph.example.org/ontology#")
ID = Namespace("https://gridgraph.example.org/id/")

CLASSES = {  # name: (parent, comment)
    "ElectricalNetwork": (None, "The whole power grid (here: Grid2Op l2rpn_wcci_2022)."),
    "ElectricalComponent": (None, "Any physical element of the grid."),
    "Substation": ("ElectricalComponent", "Busbar node of the grid; vertex of the topology graph."),
    "PowerLine": ("ElectricalComponent", "Transmission line / transformer branch between two substations."),
    "Generator": ("ElectricalComponent", "Production unit connected to a substation."),
    "Load": ("ElectricalComponent", "Consumption point connected to a substation."),
    "StorageUnit": ("ElectricalComponent", "Storage unit connected to a substation."),
    "Episode": (None, "One simulated run of the do-nothing agent on the replayed chronic."),
    "Observation": (None, "Snapshot of the grid state at one time step. Dense per-component measurements stay in Parquet; "
                          "only global summaries and non-nominal component states are materialised in the graph."),
    "Measurement": (None, "Abstract measurement attached to an observation."),
    "ComponentState": ("Measurement", "Sparse state record for a component in a given observation "
                       "(created only for disconnected or near-limit lines)."),
    "OperationalEvent": (None, "Event that happened during an episode."),
    "LineDisconnectionEvent": ("OperationalEvent", "Injected line disconnection (contingency)."),
    "GridCollapseEvent": ("OperationalEvent", "Grid2Op game over (blackout / divergence)."),
    "PredictiveModel": (None, "A trained model that produced predictions."),
    "Prediction": (None, "Model output for an observation (probability of game over within the horizon)."),
}
OBJ_PROPS = {  # name: (domain, range, comment, extra)
    "connectsTo": ("ElectricalComponent", "ElectricalComponent", "Physical connection between components.", ["Symmetric"]),
    "originSubstation": ("PowerLine", "Substation", "Origin end of a line.", []),
    "extremitySubstation": ("PowerLine", "Substation", "Extremity end of a line.", []),
    "adjacentTo": ("Substation", "Substation", "Two substations joined by at least one power line.", ["Symmetric"]),
    "belongsTo": ("ElectricalComponent", "ElectricalNetwork", "Membership in the network.", []),
    "locatedAt": ("ElectricalComponent", "Substation", "Equipment is connected at this substation.", []),
    "inEpisode": (None, "Episode", "Observation / event belongs to an episode.", []),
    "hasMeasurement": ("Observation", "Measurement", "Observation -> sparse component state.", []),
    "aboutComponent": ("ComponentState", "ElectricalComponent", "Component the state refers to.", []),
    "affectsComponent": ("OperationalEvent", "ElectricalComponent", "Component affected by an event (not a causal claim).", []),
    "followsEvent": ("Observation", "OperationalEvent", "Observation recorded at or after the event within the same episode (temporal order only).", []),
    "associatedWith": (None, None, "Generic association used for provenance links.", ["Symmetric"]),
    "hasPrediction": ("Observation", "Prediction", "Prediction produced for the observation.", []),
    "generatedByModel": ("Prediction", "PredictiveModel", "Provenance: producing model.", []),
}
DATA_PROPS = {
    "subId": "integer", "lineId": "integer", "loadId": "integer", "genId": "integer", "storageId": "integer",
    "name": "string", "obsId": "integer", "episodeId": "integer", "step": "integer",
    "observedAt": "dateTime", "maxRho": "double", "meanRho": "double", "nLinesOut": "integer", "nNearLimit": "integer",
    "nOverload": "integer", "totalLoadP": "double", "totalGenP": "double",
    "rho": "double", "status": "integer", "flowP": "double", "timestepOverflow": "integer", "stateKind": "string",
    "pMax": "double", "pMin": "double", "generatorType": "string", "x": "double", "y": "double",
    "probability": "double", "predictedLabel": "integer", "horizonSteps": "integer", "decisionThreshold": "double",
    "modelName": "string", "modelFamily": "string", "label": "integer", "timeToFailureSteps": "integer",
    "splitName": "string", "eventType": "string",
}


def build_ontology() -> Graph:
    g = Graph(); g.bind("gg", GG); g.bind("id", ID); g.bind("owl", OWL); g.bind("dcterms", DCTERMS)
    onto = URIRef(str(GG).rstrip("#"))
    g.add((onto, RDF.type, OWL.Ontology))
    g.add((onto, DCTERMS.title, Literal("GridGraph AI ontology")))
    g.add((onto, RDFS.comment, Literal("Ontology for electrical-grid topology, operational observations, events and model predictions.")))
    for c, (parent, doc) in CLASSES.items():
        g.add((GG[c], RDF.type, OWL.Class)); g.add((GG[c], RDFS.comment, Literal(doc)))
        if parent: g.add((GG[c], RDFS.subClassOf, GG[parent]))
    for a, b in [("Substation", "PowerLine"), ("Substation", "Load"), ("Substation", "Generator"), ("PowerLine", "Load"),
                 ("Generator", "Load"), ("Prediction", "Observation")]:
        g.add((GG[a], OWL.disjointWith, GG[b]))
    for p, (dom, rng, doc, extra) in OBJ_PROPS.items():
        g.add((GG[p], RDF.type, OWL.ObjectProperty)); g.add((GG[p], RDFS.comment, Literal(doc)))
        if dom: g.add((GG[p], RDFS.domain, GG[dom]))
        if rng: g.add((GG[p], RDFS.range, GG[rng]))
        if "Symmetric" in extra: g.add((GG[p], RDF.type, OWL.SymmetricProperty))
    g.add((GG.originSubstation, RDFS.subPropertyOf, GG.connectsTo)); g.add((GG.extremitySubstation, RDFS.subPropertyOf, GG.connectsTo))
    g.add((GG.locatedAt, RDFS.subPropertyOf, GG.connectsTo))
    g.add((GG.hasPrediction, OWL.inverseOf, GG.predictionOf))
    g.add((GG.predictionOf, RDF.type, OWL.ObjectProperty))
    for p, t in DATA_PROPS.items():
        g.add((GG[p], RDF.type, OWL.DatatypeProperty)); g.add((GG[p], RDFS.range, getattr(XSD, t)))
    return g
