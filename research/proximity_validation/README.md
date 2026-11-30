# Multi-Dimensional Place Proximity Validation

Core prototype modules on branch `research/proximity-validation` of `madhavzanwar/DREAMS`:

1. `baseline.py` — Reproduces current `dreams_app.core.extra` behavior on 12 sample places and shows type-level signature pooling.
2. `generate.py` — Deterministic synthetic benchmark planting independent `geo`, `category`/`group`, `language`, `cultural_tags`, `place`, and `user` effects with **non-leaky place names** (`leak_type_in_name=False`).
3. `distances.py` — Pure `[0, 1]` similarity functions (`geographic_proximity`, Wu-Palmer `category_tree_similarity`, `semantic_name_similarity` with `all-MiniLM-L6-v2` / 2-doc char-3-gram TF-IDF fallback, `linguistic_proximity`, `cultural_proximity`, `composite_similarity`).
4. `evaluate.py` — Leave-place-out CV (`M0`–`M5`), place-level permutation tests, bootstrap CIs, ablations, and nested variance decomposition.
5. `run_experiments.py` — Multi-regime weight-recovery and spatial-confounding sanity sweep (`research/results/experiments.csv`, `summary.md`).
6. `real_data_check.py` — Independent evaluation on Sewwandi, T. (2023). *Tourist Reviews of Sri Lankan Destinations Dataset* (v1). Zenodo. https://doi.org/10.5281/zenodo.10073091 (CC BY 4.0) (`16,156` reviews across `76` destinations; writes `research/results/real_data_summary.md`, caching CSV outside git in temp dir).

## How to Run

```bash
python research/proximity_validation/baseline.py
python research/proximity_validation/run_experiments.py
python research/proximity_validation/real_data_check.py
pytest tests/research_proximity/ -v
```
