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