# GridGraph AI — Knowledge-Driven Anomaly Detection and Incident Analysis in Electrical Networks

## 1. Overview
GridGraph AI combines (i) a PySpark medallion data pipeline, (ii) an RDF/OWL knowledge graph with SHACL validation and SPARQL, (iii) graph neural networks and conventional ML, and (iv) a Datalog rule engine whose conclusions are fed back into learning and used for explanations — behind a Streamlit dashboard.

## 2. Research motivation and question
Grid operators must anticipate collapse from observations that are structured by topology. **Research question:** *can integrating structured domain knowledge, grid topology and graph-based learning improve anomaly detection and failure prediction compared with conventional ML?*

**Short, honest answer from the executed experiments:** in this setting, *not for in-distribution detection* (tree models are at least as good as every graph/hybrid model), with *limited evidence* that symbolic features help XGBoost on unseen contingencies, and a measurable robustness difference under sensor noise. Details and caveats in §12 and `docs/limitations.md`.

## 3. Contributions
1. A reproducible Grid2Op → Spark (bronze/silver/gold) → Parquet pipeline with data-quality gates and episode-grouped splits (no row-level leakage).
2. An OWL ontology + RDF graph (346,520 triples) using a *sparse observation model* (dense measurements stay in Parquet; only non-nominal component states are materialised), validated by SHACL.
3. A small Datalog engine (with recursion and derivation traces) and 7 grid-stress rules whose topology facts are retrieved from the KG via SPARQL.
4. Three ways of combining learned and symbolic knowledge, evaluated against ablations: knowledge-infused GNN, stacked fusion, XGBoost + rule features.
5. A layered explanation interface keeping SHAP attribution, SPARQL graph context and symbolic proofs separate.

## 4. Architecture
```mermaid
flowchart LR
  G2O[Grid2Op env l2rpn_wcci_2022] -->|simulate| RAW[raw CSV/Parquet]
  RAW --> BR[Bronze] --> SI[Silver: validated] --> GO[Gold: labels, node/edge/global features]
  GO --> KGB[KG builder] --> KG[(RDF/OWL graph + SHACL)]
  KG -->|SPARQL: topology, states| DL[Datalog rules]
  GO --> FE[feature arrays]
  DL --> FE
  FE --> ML[RF / XGBoost / LogReg]
  FE --> GNN[GraphSAGE / GAT / KI-GNN]
  ML --> FUS[Stacked fusion]
  GNN --> FUS
  ML & GNN & FUS --> PRED[Predictions] --> KG
  KG --> EXP[Explanations: SHAP + SPARQL + Datalog trace]
  PRED --> APP[Streamlit dashboard]
  EXP --> APP
```
More in `docs/architecture.md`.

## 5. Technology stack
Python 3.12 · Grid2Op 1.13 + LightSim2Grid · PySpark 4.3 (local[1]) · Parquet/PyArrow · RDFLib 7.6, OWL-RL, pySHACL · PyTorch 2.16 (CPU) + PyTorch Geometric 2.8 · scikit-learn 1.9, XGBoost 3.4, SHAP · Streamlit/Plotly · Kafka (optional, untested here) · pytest.

## 6. Data
* **Used:** Grid2Op `l2rpn_wcci_2022` (test variant shipped in the wheel). 118 substations, 186 lines, 91 loads, 62 generators, 7 storage units. 300 episodes → 10,421 observations (every 3rd step) of a *do-nothing* agent after injecting N-1…N-3 line disconnections (or none, p=0.15).
* **Task (defined here):** graph-level binary classification — *does Grid2Op game over occur within the next 12 steps (60 min)?* 9.7 % positives. Splits are grouped by episode (60/20/20).
* **Not used:** Zenodo 10.5281/zenodo.13948340 (unreachable from sandbox), UCI ElectricityLoadDiagrams and Open Power System Data (no scientifically justified experiment on this grid). Do not cite results here as results on the Zenodo dataset.
* Grid2Op: MPL-2.0 (RTE). Check the Zenodo record's licence before using it.

## 7. Knowledge graph
Namespace `https://gridgraph.example.org/ontology#` (reserved placeholder host). Classes: ElectricalNetwork, ElectricalComponent ⊃ Substation / PowerLine / Generator / Load / StorageUnit, Episode, Observation, Measurement ⊃ ComponentState, OperationalEvent ⊃ LineDisconnectionEvent / GridCollapseEvent, PredictiveModel, Prediction. Properties include connectsTo, originSubstation / extremitySubstation, adjacentTo (symmetric), belongsTo, locatedAt, hasMeasurement, aboutComponent, affectsComponent, followsEvent, associatedWith, hasPrediction, generatedByModel, observedAt and numeric/string attributes. `MaintenanceEvent` is not modelled because the data contain no maintenance information. See `docs/ontology.md`.

| class | instances |
|---|---|
| ComponentState | 22,536 |
| Observation | 10,421 |
| ElectricalComponent | 464 |
| LineDisconnectionEvent | 446 |
| Episode | 300 |
| GridCollapseEvent | 300 |
| PowerLine | 186 |
| Substation | 118 |
| Load | 91 |
| Generator | 62 |
| StorageUnit | 7 |
| ElectricalNetwork | 1 |

Total **346,520** triples (408,580 with 8,864 prediction nodes); build 9.4 s; Turtle serialisation 16.1 s; SHACL: conforms = True (0 violations, 15.0 s). SPARQL latency (rdflib, in-memory):

| query                                |    ms |   rows |
|:-------------------------------------|------:|-------:|
| components_at_substation             | 50.73 |      4 |
| neighbour_substations                |  7.08 |      3 |
| observation_component_states         | 10.93 |      1 |
| observations_for_component           | 10.63 |      1 |
| abnormal_components                  | 13.14 |      0 |
| events_for_component                 |  7.69 |      3 |
| observation_events                   |  3.44 |      3 |
| prediction_with_evidence             | 14.42 |      0 |
| most_frequently_stressed_lines       | 41.57 |     10 |
| co_stressed_line_pairs_at_substation | 40.82 |      0 |

## 8. Graph ML methodology
Nodes = substations (16 features aggregated from line / load / generator measurements by Spark joins); edges = **in-service** power lines (disconnected lines are removed, so the topology changes per observation). Because the label is system-level, GNNs perform **graph classification** (mean ‖ max pooling), not an invented node-level labelling. 3 residual message-passing layers, hidden 32, 25 epochs max, early stopping on validation PR-AUC.

## 9. Neuro-symbolic approach
Rules (`src/gridgraph/reasoning/rules.py`) are positive Datalog: overload at substation, trip risk (Grid2Op overflow-disconnection mechanics: soft threshold 1.0, 2 allowed steps), co-stressed lines sharing a substation, transitive stress clusters, outage-adjacent stress, stressed/exposed substations. `near_limit = 0.9` is a **heuristic, not expert-validated**; adjacency does **not** imply causality. Integration mechanisms:
* **KI-GNN** — rule-derived node indicators (5 per substation) are extra node inputs and rule-derived global counts are concatenated at the readout.
* **Stacked fusion** — logistic regression fitted on the *validation* split over [logit p_XGBoost, logit p_KI-GNN, 7 rule counts], threshold from out-of-fold validation predictions.
* **XGBoost + symbolic** — rule counts appended to the numeric features (ablation, no topology).

## 10. Experiments
Seeds 0,1,2 (GAT: 0,1). Thresholds maximise positive-class F1 on validation. Test sets: 2,216 observations (202 positives) in the main split.

## 11. Installation
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # CPU torch from PyPI works; Java (JRE ≥ 17) is required by PySpark
pip install -e .                     # optional; scripts also work without it
```

## 12. Run everything (≈ 40 min on 1 CPU)
```bash
python scripts/download_data.py            # simulate raw data from the Grid2Op env (~2.5 min); `--source zenodo` for the Zenodo files
python scripts/validate_data.py
python scripts/preprocess_data.py          # Spark bronze/silver/gold (~2 min)
python scripts/build_knowledge_graph.py    # RDF + SHACL + SPARQL stats (~1 min)
python scripts/train_baselines.py --noise
python scripts/train_baselines.py --split unseen --models xgboost xgboost_sym random_forest
python scripts/train_gnn.py --models graphsage gat ki_graphsage --noise   # ~25 min
python scripts/train_gnn.py --split unseen --models graphsage ki_graphsage
python scripts/run_hybrid_model.py         # stacked fusion + predictions into the KG
python scripts/run_experiments.py          # tables + figures
python scripts/run_streaming_demo.py       # optional streaming extension (--source files|kafka)
python scripts/launch_dashboard.py         # http://localhost:8501
python -m pytest -q                        # tests
```
`--mode full` (1,000 episodes) exists in `download_data.py` but was **not run**. Dataset path overrides: `GRIDGRAPH_DATA_DIR`, `configs/*.yaml`.

## 13. Results (all produced by the commands above)
### Experiments 1–3 — main split (test, mean ± std over seeds)
| model                   |   seeds | pr_auc          | macro_f1        | precision       | recall          | brier           | ece             |
|:------------------------|--------:|:----------------|:----------------|:----------------|:----------------|:----------------|:----------------|
| LogReg                  |       3 | 0.7326 ± 0.0000 | 0.8738 ± 0.0000 | 0.8412 ± 0.0000 | 0.7079 ± 0.0000 | 0.0316 ± 0.0000 | 0.0301 ± 0.0000 |
| RandomForest            |       3 | 0.9436 ± 0.0007 | 0.9721 ± 0.0046 | 0.9946 ± 0.0001 | 0.9076 ± 0.0153 | 0.0093 ± 0.0001 | 0.0170 ± 0.0004 |
| XGBoost                 |       3 | 0.9400 ± 0.0010 | 0.9746 ± 0.0012 | 0.9946 ± 0.0000 | 0.9158 ± 0.0040 | 0.0079 ± 0.0000 | 0.0066 ± 0.0001 |
| XGBoost (raw flat)      |       3 | 0.9384 ± 0.0012 | 0.9721 ± 0.0007 | 0.9946 ± 0.0000 | 0.9076 ± 0.0023 | 0.0086 ± 0.0000 | 0.0076 ± 0.0004 |
| XGBoost + symbolic      |       3 | 0.9402 ± 0.0010 | 0.9760 ± 0.0000 | 0.9947 ± 0.0000 | 0.9208 ± 0.0000 | 0.0079 ± 0.0000 | 0.0065 ± 0.0001 |
| GraphSAGE               |       3 | 0.9352 ± 0.0048 | 0.9547 ± 0.0053 | 0.9614 ± 0.0272 | 0.8779 ± 0.0153 | 0.0130 ± 0.0006 | 0.0177 ± 0.0037 |
| GAT                     |       2 | 0.9230 ± 0.0027 | 0.9443 ± 0.0010 | 0.9098 ± 0.0214 | 0.8886 ± 0.0173 | 0.0161 ± 0.0000 | 0.0303 ± 0.0027 |
| KI-GraphSAGE (hybrid)   |       3 | 0.9293 ± 0.0033 | 0.9527 ± 0.0035 | 0.9586 ± 0.0125 | 0.8729 ± 0.0153 | 0.0141 ± 0.0011 | 0.0252 ± 0.0087 |
| Stacked fusion (hybrid) |       3 | 0.9365 ± 0.0016 | 0.9738 ± 0.0017 | 0.9859 ± 0.0065 | 0.9208 ± 0.0000 | 0.0084 ± 0.0001 | 0.0027 ± 0.0003 |

### Experiment 4 — ablation (numeric → + topology → + symbolic)
| level                                           | split   | pr_auc          | macro_f1        | brier           |
|:------------------------------------------------|:--------|:----------------|:----------------|:----------------|
| A1 numeric only (XGBoost, no topology)          | main    | 0.9400 ± 0.0010 | 0.9746 ± 0.0012 | 0.0079 ± 0.0000 |
| A1 numeric only (XGBoost, no topology)          | unseen  | 0.7876 ± 0.0009 | 0.8742 ± 0.0041 | 0.0397 ± 0.0004 |
| A1' numeric + symbolic, no topology (XGBoost)   | main    | 0.9402 ± 0.0010 | 0.9760 ± 0.0000 | 0.0079 ± 0.0000 |
| A1' numeric + symbolic, no topology (XGBoost)   | unseen  | 0.8028 ± 0.0032 | 0.8859 ± 0.0022 | 0.0376 ± 0.0010 |
| A2 numeric + topology (GraphSAGE)               | main    | 0.9352 ± 0.0048 | 0.9547 ± 0.0053 | 0.0130 ± 0.0006 |
| A2 numeric + topology (GraphSAGE)               | unseen  | 0.7370 ± 0.0182 | 0.8497 ± 0.0098 | 0.0485 ± 0.0026 |
| A3 numeric + topology + symbolic (KI-GraphSAGE) | main    | 0.9293 ± 0.0033 | 0.9527 ± 0.0035 | 0.0141 ± 0.0011 |
| A3 numeric + topology + symbolic (KI-GraphSAGE) | unseen  | 0.7308 ± 0.0163 | 0.8175 ± 0.0135 | 0.0587 ± 0.0087 |

### Experiment 5a — unseen-contingency split (test lines never seen in training)
| model                 |   seeds | pr_auc          | macro_f1        | precision       | recall          | brier           |
|:----------------------|--------:|:----------------|:----------------|:----------------|:----------------|:----------------|
| RandomForest          |       3 | 0.7569 ± 0.0041 | 0.8514 ± 0.0061 | 0.9437 ± 0.0347 | 0.5975 ± 0.0311 | 0.0479 ± 0.0008 |
| XGBoost               |       3 | 0.7876 ± 0.0009 | 0.8742 ± 0.0041 | 0.9144 ± 0.0094 | 0.6698 ± 0.0154 | 0.0397 ± 0.0004 |
| XGBoost + symbolic    |       3 | 0.8028 ± 0.0032 | 0.8859 ± 0.0022 | 0.9336 ± 0.0292 | 0.6918 ± 0.0118 | 0.0376 ± 0.0010 |
| GraphSAGE             |       3 | 0.7370 ± 0.0182 | 0.8497 ± 0.0098 | 0.9445 ± 0.0152 | 0.5912 ± 0.0178 | 0.0485 ± 0.0026 |
| KI-GraphSAGE (hybrid) |       3 | 0.7308 ± 0.0163 | 0.8175 ± 0.0135 | 0.7479 ± 0.0511 | 0.6132 ± 0.0204 | 0.0587 ± 0.0087 |

### Experiment 5b — test-time noise on line loading rho (PR-AUC, models trained on clean data)
| model                   |    0.0 |   0.02 |   0.05 |
|:------------------------|-------:|-------:|-------:|
| GAT                     | 0.923  | 0.9218 | 0.9135 |
| GraphSAGE               | 0.9352 | 0.9345 | 0.9293 |
| KI-GraphSAGE (hybrid)   | 0.9293 | 0.9019 | 0.8709 |
| LogReg                  | 0.7326 | 0.7293 | 0.6216 |
| RandomForest            | 0.9436 | 0.9368 | 0.9266 |
| Stacked fusion (hybrid) | 0.9365 | 0.935  | 0.9037 |
| XGBoost                 | 0.94   | 0.9393 | 0.8995 |
| XGBoost (raw flat)      | 0.9384 | 0.938  | 0.9363 |
| XGBoost + symbolic      | 0.9402 | 0.9391 | 0.9178 |

### Cost
| model                   | train_s                   |   infer_ms/obs |   params |
|:------------------------|:--------------------------|---------------:|---------:|
| LogReg                  | 2.7                       |          0.01  |     1897 |
| RandomForest            | 7.2                       |          0.03  |     9178 |
| XGBoost                 | 22.4                      |          0.011 |     7368 |
| XGBoost (raw flat)      | 15.1                      |          0.01  |     7362 |
| XGBoost + symbolic      | 21.7                      |          0.01  |     7482 |
| GraphSAGE               | 103.5                     |          0.226 |     9089 |
| GAT                     | 89.0                      |          0.407 |     6209 |
| KI-GraphSAGE (hybrid)   | 89.9                      |          0.158 |     9473 |
| Stacked fusion (hybrid) | n/a (meta-learner on val) |        nan     |       10 |
(XGBoost "params" = total tree nodes, seed 0 only.)

Data engineering: Spark pipeline 108 s total, 3,617,597 rows ingested at ≈114,707 rows/s (bronze stage), driver-Python peak RSS 126 MB (JVM memory not measured). Streaming demo (file source): 3,000 events in 14.7 s (204 ev/s), 1 malformed record routed to the dead-letter sink.

Figures: `reports/figures/` (PR/ROC/calibration, confusion matrices, ablation, noise robustness, GNN training curves, latency, KG statistics).

### What the numbers say
* **Main split:** RandomForest, XGBoost and XGBoost+symbolic are essentially tied on PR-AUC (≈0.940–0.944); GraphSAGE (0.935 ± 0.005) is within roughly 1–2 standard deviations of them on PR-AUC (0.935 vs 0.940–0.944) but clearly lower on macro-F1 and Brier. KI-GNN and GAT are slightly lower. Topology and rules gave **no in-distribution gain** here.
* **Calibration:** stacked fusion has the lowest ECE (0.003); XGBoost and XGBoost+symbolic have the lowest Brier (0.0079).
* **Unseen contingencies:** all models drop sharply (PR-AUC 0.73–0.80). XGBoost+symbolic (0.803) beats XGBoost (0.788) by ≈0.015, consistent across 3 seeds but measured on **one** held-out line set (31 test episodes) — treat as suggestive, not established. GNNs were weaker (0.73–0.74).
* **Noise:** at σ=0.05 threshold-based features are brittle (XGBoost 0.940→0.900, KI-GNN 0.929→0.871), whereas GraphSAGE (0.935→0.929) and raw-feature XGBoost (0.938→0.936) degrade little.
* GNNs received limited tuning (25 epochs, one configuration); their deficit may partly reflect that.

## 14. Tests
`python -m pytest -q` → **43 passed** (≈40 s) in the development sandbox: ingestion/schema checks, splits and leakage guards, KG construction/serialisation/SPARQL/SHACL (incl. negative cases), Datalog and rules (incl. KG-vs-array fact equivalence), GNN/baseline training and reproducibility, metrics, streaming (Spark windows) and dashboard pages (Streamlit AppTest). Unit tests use a tiny **synthetic** grid only; reported results never do.

## 17. References (verified, general)
* Grid2Op: https://github.com/Grid2op/grid2op · documentation https://grid2op.readthedocs.io
* L2RPN WCCI 2022 Zenodo record: https://doi.org/10.5281/zenodo.13948340 (not used for results here)
* RDFLib, pySHACL, OWL-RL, PyTorch Geometric (Fey & Lenssen, 2019, *Fast Graph Representation Learning with PyTorch Geometric*), GraphSAGE (Hamilton et al., NeurIPS 2017), GAT (Veličković et al., ICLR 2018), XGBoost (Chen & Guestrin, KDD 2016), SHAP (Lundberg & Lee, NeurIPS 2017).
