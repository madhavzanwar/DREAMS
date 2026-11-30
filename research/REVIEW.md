# Self-Review & Revisions

## 1. Code Bugs Fixed
- Fixed cross-place corpus-IDF leakage in `distances.py::_semantic_name_matrix`.
- Rejected malformed string `cultural_tags` in `distances.py::_dimension_score`.
- Returned `None` instead of `p_value=1.0` when `M5` permutation runs are skipped in `evaluate.py`.
- Replaced pooled LPO Spearman (which caused `-0.16..-0.28` null bias) with per-fold `mean_fold_spearman`.

## 2. Methodological & Reporting Fixes Applied
- **Removed zero-feature circularity:** Added independent `geo_strength`, `lang_strength`, and `cult_strength` with separate language/tag pools and `leak_type_in_name=False` default (`M2` stays near `0.0`).
- **Softened weight-recovery claims:** Under `balanced_4dim` (equal planted strengths `1.0`), learned Ridge coefficients (`0.037` geo vs. `0.007` cult) span a ~5× range. Claims now accurately state that Ridge/NNLS **rank active dimensions above inactive (`~0.000`) ones**, rather than recovering proportional magnitudes.
- **Strengthened real-data proxy reporting (`Zenodo 10073091`, `CC-BY-4.0`):**
  - Increased permutation count from `300` to `1000` (avoiding `1/301 = 0.0033` floor over-interpretation; reporting `p < 0.01` alongside exact `B=1000` values).
  - Stated explicitly that effects are small (`0.06`–`0.12` on `76` places), mixed across outcomes (geography slightly higher on ratings; category higher on affect words), `93.6%` of star-rating variance is unexplained review residual, and tourism reviews are only a proxy (no review platform claimed beyond Zenodo metadata).
  - Documented `PURE_AFFECT_LEXICON` as a custom 57-word MIT-licensed list and enforced taxonomy/venue-noun exclusion via `validate_lexicon_excludes_venue_nouns()` + unit tests.
- **Test coverage restored (`35` tests):** Verified explicit tests remain for LPO split non-leakage (`test_leave_place_out_splits_have_no_train_test_leakage`), evaluation determinism (`test_evaluation_determinism_given_seed`), JSD `[0, 1]` & validation (`test_jsd_symmetric_zero_for_identical_bounded_and_validates`), ablations, `min_visits` filtering, and offline real-data checks.

## 3. Remaining Limits
- Synthetic runs check estimator ranking only under additive logit assumptions.
- External benchmark (`Zenodo 10073091`) measures public tourist ratings/text rather than recovery CHIME distributions.
- Fold bootstrap resamples precomputed LPO folds rather than refitting models on every bootstrap draw.
