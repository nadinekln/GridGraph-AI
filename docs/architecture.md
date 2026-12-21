# Architecture
```mermaid
flowchart TB
  subgraph Ingestion
    S[ingestion/simulate.py] --> RAW[(data/raw)]
    L[ingestion/loaders.py + schema.py]
  end
  subgraph DataEngineering[Spark medallion]
    RAW --> B[bronze] --> SV[silver + quality report + quarantine] --> G[gold]
  end
  subgraph Semantic
    G --> KB[knowledge_graph/builder.py] --> KG[(RDF graph)]
    KG --> SH[shacl.py] & Q[queries.py]
  end
  subgraph Reasoning
    KG -->|SPARQL topology| DL[reasoning/datalog.py + rules.py]
  end
  subgraph Learning
    G --> FE[feature_engineering] --> BL[baseline_ml] & GM[graph_ml] --> HY[run_hybrid_model.py]
    DL --> FE
  end
  HY --> KG
  KG --> XP[explainability/explain.py] --> UI[app/ Streamlit]
  GM & BL --> UI
  G -.optional.-> ST[streaming: producer -> Kafka|files -> Spark Structured Streaming]
```
Module map: `ingestion` (simulation, schemas, loaders) · `data_quality` (pandas checks) · `preprocessing` (Spark) · `feature_engineering` (arrays, views, noise perturbation) · `knowledge_graph` · `reasoning` · `baseline_ml` · `graph_ml` · `hybrid_ai` (reserved; fusion lives in `scripts/run_hybrid_model.py`) · `evaluation` · `explainability` · `api` (prediction service) · `streaming` · `utils`.

Design decisions: (1) dense measurements stay columnar, the KG holds topology, events, summaries, sparse abnormal states and predictions with provenance; (2) all splits are episode-grouped; scalers are fitted on training rows only; (3) every script writes JSON results so tables and plots are pure aggregation; (4) scripts need no installation (`_bootstrap.py`).
