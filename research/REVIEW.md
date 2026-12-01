# Self-Review & Known Limitations

## Verified Fixes Applied

1. **Non-leaky TF-IDF and place names:** `pairwise_matrix(..., dimension="semantic_name")` fits `TfidfVectorizer` strictly on the two place names (`pairwise_tfidf_pair`) rather than the full corpus, and synthetic `generate_dataset` uses `leak_type_in_name=False` by default.
2. **Download integrity & CSV profiling:** `real_data_check.py` verifies `Reviews.csv` against MD5 `da9f4fedb69e063194d0b6bf450be5d4` (deleting corrupt files on mismatch) and `profile_reviews_csv` records exact measured counts (`16,156` rows, `76` destinations, `has_coordinates=False`).
3. **Name-stripping, taxonomy, lexicon, and LBPO checks:** Added `strip_venue_nouns_from_name`, `taxonomy_sensitivity` (`three_group`, `flat`, `four_group`), `lexicon_checks.py` (`affect_drop_one_bucket`, `affect_balanced_subsample`, `affect_smoothing_sensitivity`), and `evaluate_leave_both_places_out` (with `include_intercept=False` so pooled single-pair predictions do not suffer per-fold `y_mean` bias).
4. **Honest uncertainty & ablation reporting:** Replaced raw tiny weight summaries with 95% fold bootstrap CIs, exact `B=1000` permutation `p`-values, and one-dimension-removed ablations.

## Remaining Limitations

1. **Not CHIME or recovery data:** Zenodo 10073091 contains tourist reviews and 1–5 star ratings, not CHIME emotions from recovery journeys.
2. **Small proxy effects & high residual variance:** `93.6%` of star-rating variance is within-place residual; `M0–M5` LPO Spearman values are `0.05–0.12` on `76` places.
3. **No coordinates in real dataset:** Geography is binary (`same_city` / `same_province`), not Haversine distance.
4. **Wide LBPO uncertainty on 76 real places:** After removing the per-fold intercept artifact, LBPO `M4`/`M5` are positive (`0.082 / 0.072` ratings, `0.112` affect) rather than negative, but their 95% CIs (`[-0.022, 0.192]` and `[-0.025, 0.198]`) cross zero on `300` pairs.
5. **Non-proportional synthetic weights:** Even in `balanced_4dim`, learned `M4` weights differ ~5x (`0.037` geo vs `0.007` cult) because pairwise feature shapes differ.
6. **Custom affect lexicon:** `PURE_AFFECT_LEXICON` is an unvalidated 57-word English list, and `calm_peace` drives much of the affect signal (`M1` drops from `0.116` to `0.056` when dropped).
