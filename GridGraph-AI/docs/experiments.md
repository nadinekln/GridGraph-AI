# Experiments (all executed unless stated)
| # | Experiment | Command | Status |
|---|---|---|---|
| 1 | Conventional ML (RF, XGBoost, LogReg, XGBoost raw-flat) | train_baselines.py | done, 3 seeds |
| 2 | GNN: GraphSAGE (3 seeds), GAT (2 seeds) | train_gnn.py | done |
| 3 | Hybrid: KI-GraphSAGE (3), stacked fusion (3), XGBoost+symbolic (3) | train_gnn.py, run_hybrid_model.py | done |
| 4 | Ablation numeric → +topology → +symbolic | run_experiments.py | done (main + unseen splits) |
| 5 | Robustness: unseen contingencies; rho noise | --split unseen, --noise | done (GAT/RF/stacked fusion not on unseen split) |
| – | KI-GAT; hybrid on unseen split; `--mode full`; Kafka source; Docker | – | **not evaluated** |

## Main table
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

## Ablation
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

## Unseen contingencies
| model                 |   seeds | pr_auc          | macro_f1        | precision       | recall          | brier           |
|:----------------------|--------:|:----------------|:----------------|:----------------|:----------------|:----------------|
| RandomForest          |       3 | 0.7569 ± 0.0041 | 0.8514 ± 0.0061 | 0.9437 ± 0.0347 | 0.5975 ± 0.0311 | 0.0479 ± 0.0008 |
| XGBoost               |       3 | 0.7876 ± 0.0009 | 0.8742 ± 0.0041 | 0.9144 ± 0.0094 | 0.6698 ± 0.0154 | 0.0397 ± 0.0004 |
| XGBoost + symbolic    |       3 | 0.8028 ± 0.0032 | 0.8859 ± 0.0022 | 0.9336 ± 0.0292 | 0.6918 ± 0.0118 | 0.0376 ± 0.0010 |
| GraphSAGE             |       3 | 0.7370 ± 0.0182 | 0.8497 ± 0.0098 | 0.9445 ± 0.0152 | 0.5912 ± 0.0178 | 0.0485 ± 0.0026 |
| KI-GraphSAGE (hybrid) |       3 | 0.7308 ± 0.0163 | 0.8175 ± 0.0135 | 0.7479 ± 0.0511 | 0.6132 ± 0.0204 | 0.0587 ± 0.0087 |
