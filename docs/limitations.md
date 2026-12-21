# Limitations and assumptions
1. **Not the Zenodo dataset.** Data are simulated from the Grid2Op WCCI-2022 environment (test variant, one chronic). Conclusions do not transfer automatically to the Zenodo data or to real grids.
2. **Task design is ours.** Labels (game over within 12 steps under a do-nothing agent) and perturbations (random N-1…N-3) are project-defined; the do-nothing agent collapses even without perturbation, so part of the signal is the chronic's load/generation trajectory; episodes share that chronic and are strongly correlated.
3. **Rules are heuristic.** Thresholds (0.9) and patterns are not expert-validated; graph adjacency is not causality. Two thresholds come from documented Grid2Op mechanics.
4. **Statistics.** 2–3 seeds; one unseen-contingency split (31 test episodes, 106 positive observations); no significance tests. Differences of ~0.01 PR-AUC should not be over-interpreted.
5. **Tuning.** One hyper-parameter configuration per model; GNNs trained ≤25 epochs on CPU.
6. **Interpretability.** SHAP covers XGBoost only; GNN attribution not implemented.
7. **Engineering.** Spark ran in local[1]; JVM memory not measured; Kafka path, Docker files and full mode were not executed; RDF is held in memory (rdflib), first dashboard load parses ~30 MB Turtle.
8. **Environment quirk.** `gridgraph/compat.py` patches `torch.jit.script` because the PyTorch build used here lacked it, which PyG needs at import.
