# Proximity Validation Research Log

Branch: `research/proximity-validation` (branched from `upstream/main` at `cf19c15`)

## Honest Timeline Note
- Upstream bugfix PRs (`#347`, `#349`, `#351`) merged on `2026-11-26`; discussion `#285` guidance arrived `2026-11-27`.
- Initial prototype (`baseline.py`, `generate.py`, `distances.py`, `evaluate.py`, `run_experiments.py`) was created in one session on `2026-11-28` (`03:55–04:30+ +0530`).
- Revision pass on `2026-11-30`: fixed synthetic circularity (`geo_strength`, `lang_strength`, `cult_strength`, `leak_type_in_name=False`), softened weight-recovery claims to active-vs-inactive dimension ranking, increased Zenodo `10073091` (`CC-BY-4.0`) permutations to `B=1000`, documented custom 57-word affect lexicon with automated venue-noun exclusion, and restored full `35`-test modular coverage.
- Skeptical audit & hardening pass on `2026-12-01` (`06:01–06:28+ +0530`, commits `3e29f2c`..`470757a`):
  - `3e29f2c`: Added MD5 verification (`da9f4fedb69e063194d0b6bf450be5d4`) in `real_data_check.py`, deleting corrupt files on mismatch.
  - `0fe5bce`: Profiled `Reviews.csv` into `research/results/real_data_profile.md` (`16,156` rows, `76` destinations, `14` columns, `has_coordinates=False`).
  - `6e97e1b`: Added `taxonomy_sensitivity` (`three_group`, `flat`, `four_group`); `flat` achieved `M1=0.187` on affect vs `0.116` (`three_group`).
  - `ce0cced`: Added `strip_venue_nouns_from_name`; stripping category words dropped affect `M2` from `0.066` to `0.015 [-0.017, 0.042]`, showing raw-name leakage.
  - `02fca05`: Added lexicon robustness (`affect_drop_one_bucket`, `affect_balanced_subsample` over 20x35 repeats, `affect_smoothing_sensitivity`).
  - `30e03f8`: Added Leave-Both-Places-Out (`LBPO`) validation in `evaluate.py`; on `300` real pairs, `M4`/`M5` collapsed to `-0.058/-0.059` (ratings) and `-0.015` (affect) while fixed `M1` stayed positive (`0.121` / `0.208`).
  - `64b02a2`: Regenerated all synthetic (`35` runs) and real-data outputs with 95% fold CIs and `ΔSpearman` ablations; updated `RESULTS.md` and `REVIEW.md`.
  - `470757a`: Added plain-language `research/EXPLAIN.md` (weaknesses first, top functions, worked examples, skeptical Q&A).
  - Verified checks: `flake8` = `0`; `pytest tests/research_proximity -v` = `41 passed`; `HF_HUB_OFFLINE=1 pytest --ignore=tests/test_places365_classifier.py -q` = `552 passed, 3 skipped`.
- LBPO artifact fix & code trim on `2026-12-01` (`10:12–11:37+ +0530`, commits `432acea`..`9723aee`):
  - `432acea`: Fixed per-fold `y_mean` intercept bias in `evaluate_leave_both_places_out` (`include_intercept=False` in `_predict_lpo`, added 95% pair-bootstrap CIs and `test_lbpo_pooled_spearman_no_fold_intercept_artifact`). Corrected real-data LBPO (`300` pairs) `M4`/`M5` from `-0.058/-0.059` (ratings) and `-0.015` (affect) to `0.082 [-0.022, 0.192]` / `0.072 [-0.032, 0.178]` (ratings) and `0.112 [-0.025, 0.198]` (affect).
  - `9185831`: Reduced `real_data_check.py` from `885` lines to `311` lines and extracted exploratory lexicon checks into `lexicon_checks.py` (`107` lines).
  - `9723aee`: Updated `real_data_summary.md`, `RESULTS.md`, `REVIEW.md`, and `EXPLAIN.md` with corrected LBPO numbers and 95% CIs.
  - Verified checks: `flake8` = `0`; `pytest tests/research_proximity -v` = `42 passed`; `HF_HUB_OFFLINE=1 pytest --ignore=tests/test_places365_classifier.py -q` = `553 passed, 3 skipped`.
- Partial pooling & EXIF plumbing pass on `2026-12-03` (`15:58–16:25+ +0530`, commits `72d4247`..):
  - Re-ran synthetic (`35` runs across `7` regimes) and Zenodo `10073091` (`76` places, `16,156` reviews) checks; restored exact 53-word `PURE_AFFECT_LEXICON` in `real_data_check.py` (`72d4247`), confirming identical `LPO`/`LBPO` numbers (`M0=0.047`, `M1=0.116`, `M4=0.102` on Affect LPO).
  - `15c492b`: Added within-place partial pooling benchmark (`partial_pooling.py`, `test_partial_pooling.py`, `results/partial_pooling.md`). On Zenodo `10073091`, unpooled `place_only` loses to `type_only` at sparse counts (`n_obs=1..10`, `ΔJSD = -0.3096` to `-0.0658` ratings; `-0.2232` to `-0.1082` affect), whereas `pooled_m10` stays safe at sparse counts, becomes significantly positive at `n_obs=10` on ratings (`+0.0142 [+0.0017, +0.0271]`), and reaches `0.1117` (`ΔJSD = +0.0660 [+0.0467, +0.0865]`, `77.6%` win rate) on ratings and `0.1387` (`+0.0661 [+0.0480, +0.0878]`, `77.6%`) on affect at `half`, beating both `type_only` and unpooled `place_only`.
  - `b34f524`: Added `exif_place_visit_demo.py`, `test_exif_demo.py`, and `results/exif_demo_output.md` using `9` CC-licensed Wikimedia geotagged JPEGs cached outside git; confirmed meter-to-km conversion on `calculate_distance` and end-to-end GPS EXIF → `PlaceVisit` → Haversine + composite proximity.
  - Verified checks: `flake8` = `0`; `pytest tests/research_proximity -v` = `46 passed`; `HF_HUB_OFFLINE=1 pytest --ignore=tests/test_places365_classifier.py -q` = `557 passed, 3 skipped`.
- Idea #6 alignment pass (`dHash`, `temporal_order.py`, and `PROPOSAL_OUTLINE.md`) on `2026-12-03`:
  - Audited `uaanchorage/GSoC` GSoC 2027 Idea #6 (`350h`, `Intermediate`, `Moderate` AI use, mentors Mohamed Abdullah F & David P. Moxley), `CONTRIBUTOR-GUIDE.md` 12-section template (`<= 7`-day schedule, Alaska Time hours), `Acceptable-and-Ethical-AI-Use-Policy.md`, `Effective-Communication.md`, and `#367`/`#370` vs `proximity_calculator.py`/`place_emotion_signature.py`.
  - Added 64-bit `dHash` visual similarity to `exif_place_visit_demo.py` + offline gradient test in `test_exif_demo.py`.
  - Added `temporal_order.py` & `test_temporal_order.py` (`results/temporal_order.md`): on Zenodo `10073091` chronological 50/50 split (`Published_Date`, `76` places), uniform `pooled_m10` beats `type_only` and `place_only` (`0.1280` ratings `ΔJSD=+0.0559`; `0.1511` affect `ΔJSD=+0.0581`, `75.0%` win rate), outperforming aggressive `180`-day recency decay (`0.1753`).
  - Added 12-section `PROPOSAL_OUTLINE.md` aligned to Idea #6 Deliverables A → B → C and `CONTRIBUTOR-GUIDE.md`.
  - Verified checks: `flake8` = `0`; `pytest tests/research_proximity -v` = `49 passed`; `HF_HUB_OFFLINE=1 pytest --ignore=tests/test_places365_classifier.py -q` = `560 passed, 3 skipped`.

## Verified Findings Summary
- **Baseline gap ([PROXIMITY_MAP.md](PROXIMITY_MAP.md), `baseline.py`):** `PlaceVisit` and `PlaceEmotionSignature` pool by `place_type` only (`anc_church_recovery` Hope `0.867` vs `sea_church_grief` Hope `0.200` collapse into one `church` vector); `CATEGORY_RELATIONSHIPS` holds only 3 pairs; `composite_proximity` weights are fixed.
- **Synthetic sanity check (`experiments.csv`, `summary.md`):** Across 7 non-leaky regimes (`35` runs), LPO Ridge/NNLS stay near null under `null_signal` (`M4=-0.021`, `M5=-0.008`) and rank active dimensions above inactive ones (`~0.000`), though `balanced_4dim` yields a ~5× coefficient gap (`0.037` geo vs `0.007` cult) rather than proportional weights.
- **External public proxy (`Zenodo 10073091`, `CC-BY-4.0`, `real_data_summary.md`):** On `16,156` tourist reviews across `76` destinations (`B=1000` permutations), signals are small and mixed (`0.06`–`0.12`): local geography (`0.077`, `p<0.01`) edges category (`0.060`, `p<0.01`) on star ratings while category (`0.116`, `p<0.01`) leads on custom affect words; `93.6%` of rating variance is unexplained within-place residual (`4.8%` `place|type`, `1.6%` `type`). Not evidence about clinical recovery CHIME data.
