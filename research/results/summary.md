# Synthetic Estimator Check: Planted Contributions vs. Learned Weights

Runs: `35` across `7` regimes (`leak_type_in_name=False`, `semantic_backend='tfidf'`).
Ridge/NNLS rank active dimensions above inactive ones (`~0.000`), though learned weights are not proportional to planted logit strengths when feature shapes differ (see `balanced_4dim`).

| Regime | M0 | M1 | M2 | M3 | M4 | M5 | Planted (g/c/l/cu) | Learned M4 (g/c/l/cu) | Var(Place\|Type) |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| `null_signal` | 0.018 | 0.027 | 0.024 | 0.021 | -0.021 | -0.008 | `0.00/0.00/0.00/0.00` | `0.000/0.001/0.000/0.000` | 0.152 |
| `cat_only_unconfounded` | 0.005 | 0.322 | -0.002 | 0.145 | 0.217 | 0.242 | `0.00/1.00/0.00/0.00` | `-0.001/0.076/-0.003/-0.001` | 0.038 |
| `cat_only_geo_confounded` | 0.092 | 0.309 | -0.000 | 0.143 | 0.224 | 0.233 | `0.00/1.00/0.00/0.00` | `0.010/0.075/0.001/0.007` | 0.042 |
| `cat_only_high_place` | -0.010 | 0.184 | 0.005 | 0.085 | 0.136 | 0.139 | `0.00/1.00/0.00/0.00` | `0.000/0.039/-0.002/0.003` | 0.297 |
| `balanced_4dim` | 0.147 | 0.093 | 0.009 | 0.247 | 0.249 | 0.249 | `0.23/0.31/0.23/0.23` | `0.037/0.023/0.028/0.007` | 0.457 |
| `geo_plus_lang` | 0.324 | 0.021 | 0.009 | 0.389 | 0.443 | 0.431 | `0.59/0.03/0.38/0.00` | `0.095/0.003/0.053/-0.002` | 0.612 |
| `cult_plus_cat` | -0.024 | 0.098 | 0.019 | 0.074 | 0.153 | 0.158 | `0.00/0.39/0.00/0.61` | `-0.001/0.024/-0.003/0.028` | 0.349 |
