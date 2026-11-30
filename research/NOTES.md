# Proximity Validation Research Log

Branch: `research/proximity-validation` (branched from `upstream/main` at `cf19c15`)

## Honest Timeline Note
- Upstream bugfix PRs (`#347`, `#349`, `#351`) merged on `2026-11-26`; discussion `#285` guidance arrived `2026-11-27`.
- Initial prototype (`baseline.py`, `generate.py`, `distances.py`, `evaluate.py`, `run_experiments.py`) was created in one session on `2026-11-28` (`03:55–04:30+ +0530`).
- Revision pass on `2026-11-30`: fixed synthetic circularity (`geo_strength`, `lang_strength`, `cult_strength`, `leak_type_in_name=False`), softened weight-recovery claims to active-vs-inactive dimension ranking, increased Zenodo `10073091` (`CC-BY-4.0`) permutations to `B=1000`, documented custom 57-word affect lexicon with automated venue-noun exclusion, and restored full `35`-test modular coverage.

## Verified Findings Summary
- **Baseline gap ([PROXIMITY_MAP.md](PROXIMITY_MAP.md), `baseline.py`):** `PlaceVisit` and `PlaceEmotionSignature` pool by `place_type` only (`anc_church_recovery` Hope `0.867` vs `sea_church_grief` Hope `0.200` collapse into one `church` vector); `CATEGORY_RELATIONSHIPS` holds only 3 pairs; `composite_proximity` weights are fixed.
- **Synthetic sanity check (`experiments.csv`, `summary.md`):** Across 7 non-leaky regimes (`35` runs), LPO Ridge/NNLS stay near null under `null_signal` (`M4=-0.021`, `M5=-0.008`) and rank active dimensions above inactive ones (`~0.000`), though `balanced_4dim` yields a ~5× coefficient gap (`0.037` geo vs `0.007` cult) rather than proportional weights.
- **External public proxy (`Zenodo 10073091`, `CC-BY-4.0`, `real_data_summary.md`):** On `16,156` tourist reviews across `76` destinations (`B=1000` permutations), signals are small and mixed (`0.06`–`0.12`): local geography (`0.077`, `p<0.01`) edges category (`0.060`, `p<0.01`) on star ratings while category (`0.116`, `p<0.01`) leads on custom affect words; `93.6%` of rating variance is unexplained within-place residual (`4.8%` `place|type`, `1.6%` `type`). Not evidence about clinical recovery CHIME data.
