# Plain-Language Guide to `research/proximity_validation`

## 1. Likely Weaknesses First

1. **The real dataset is a tourist proxy, not CHIME recovery data:** Zenodo 10073091 contains `16,156` tourist reviews and 1–5 star ratings across `76` Sri Lankan destinations, not CHIME emotions in recovery narratives.
2. **Real-data effect sizes are small and mixed:** Leave-One-Place-Out (`LPO`) Spearman correlations are `0.05–0.12`, and `93.6%` of star-rating variance is within-place residual noise.
3. **Wide LBPO uncertainty on 76 real places:** Under Leave-Both-Places-Out (`300` pairs, ranked without per-fold intercept `y_mean`), `M4` and `M5` remain positive (`0.082 / 0.072` ratings, `0.112` affect), but their 95% CIs (`[-0.022, 0.192]` and `[-0.025, 0.198]`) cross zero, whereas fixed `M1` (`0.121 [0.017, 0.227]` ratings, `0.229 [0.121, 0.313]` affect) stays strictly above zero.
4. **No coordinates in the real dataset:** `Reviews.csv` has `has_coordinates=False`, so real-data `geo` uses binary `same_city` / `same_province` flags rather than Haversine distance.
5. **Custom affect lexicon sensitivity:** `PURE_AFFECT_LEXICON` is an unvalidated 57-word English keyword list; dropping `calm_peace` drops affect `M1` from `0.116` to `0.056`, and balanced subsampling (`35` reviews/place) lowers `M1` from `0.116` to `0.074`.
6. **Non-proportional synthetic weights:** In `balanced_4dim`, even with roughly equal planted variance (`0.23/0.31/0.23/0.23`), Ridge assigns `0.037` to `geo` vs `0.007` to `cult` (~5x gap) because pairwise feature shapes differ.

---

## 2. `generate.py`

**Purpose:** `generate.py` creates synthetic places and visits with known ground-truth CHIME emotion distributions so we can test whether our evaluator recovers active dimensions without leaking place types into place names. It lets us toggle confounding (like clustering types into cities) and turn individual dimensions on or off.

### Top 3 Functions Step-by-Step

1. **`build_taxonomy_nodes()`**:
   1. Defines 4 top-level groups (`nature`, `faith`, `culture`, `social`) under `"root"`.
   2. Attaches 3 leaf types per group (12 place types total, depth 2).
   3. Returns a lookup dictionary of `TaxonomyNode` objects with `parent`, `depth`, and `children`.
2. **`generate_dataset(config, seed)`**:
   1. Calls `_build_places` to assign each place coordinates, city, language, cultural tags, and a non-leaky synthetic name (unless `leak_type_in_name=True`).
   2. Draws a 5D CHIME logit vector per place by summing weighted effects from group, category, place noise, geography, language, and culture.
   3. For each visit, draws a user effect and visit noise, adds them to the place logits, and applies `_softmax` to get a 5D CHIME probability vector summing to `1.0`.
3. **`export_to_place_visits(dataset)`**:
   1. Converts `SyntheticVisit` objects into plain dictionaries matching the app's `place_visits` schema.
   2. Keeps visit order and CHIME keys aligned so downstream app helpers can consume them directly.

### Worked Tiny Example

Suppose `category_strength=1.0`, `place_strength=0.0`, `noise_sd=0.0`, and a place has CHIME logits `[1.0, 0.0, 0.0, 0.0, 0.0]`. Passing `[1.0, 0, 0, 0, 0]` into `_softmax` computes `e^1 / (e^1 + 4*e^0) = 2.718 / 6.718 ≈ 0.405` for the first CHIME dimension and `1 / 6.718 ≈ 0.149` for the other four, summing to `1.000`.

### Skeptical Mentor Questions

1. *Why trust a synthetic test if you planted the answer?* We only use it as a sanity check (verifying `null_signal` gives `~0` and active dimensions rank above `0`), not as proof of real-world behavior.
2. *Does `leak_type_in_name=False` really stop name leakage?* Yes: `M2` (`semantic_name`) stays between `-0.002` and `0.019` across all 7 synthetic regimes.
3. *Why didn't `balanced_4dim` recover equal weights?* Because `geo` is continuous while `cult` is discrete tag overlap, so standardized regression coefficients scale differently (~`0.037` vs `0.007`).

---

## 3. `distances.py`

**Purpose:** `distances.py` turns metadata about two places (coordinates, category, name, language, cultural tags) into similarity scores in `[0, 1]`. It implements both the repo's fixed composite formula (`M3`) and individual feature matrices for `M0–M5`.

### Top 3 Functions Step-by-Step

1. **`geographic_proximity(a, b, scale_km=50.0)`**:
   1. Extracts `(lat, lon)` from each place and computes great-circle distance in km via the Haversine formula.
   2. Applies `exp(-distance_km / scale_km)` so identical coordinates give `1.0` and `50 km` apart gives `e^-1 ≈ 0.368`.
2. **`category_tree_similarity(a, b, taxonomy)`**:
   1. Looks up both place types in the taxonomy tree and walks up `_ancestors` to find the Lowest Common Ancestor (`LCA`).
   2. Computes Wu-Palmer similarity: `2 * depth(LCA) / (depth(a) + depth(b))`.
3. **`pairwise_matrix(places, dimension, ...)`**:
   1. Builds an `N x N` symmetric matrix with `1.0` on the diagonal.
   2. For `semantic_name` with TF-IDF, fits `TfidfVectorizer` strictly on each pair `(name_i, name_j)` via `_tfidf_pairwise_2doc_matrix` so no corpus IDF statistics leak across held-out folds.

### Worked Tiny Example

Compare `"Temple"` (under `faith`, depth 2) and `"Shrine"` (also under `faith`, depth 2). Their `LCA` is `"faith"` at depth `1`, so Wu-Palmer similarity is `(2 * 1) / (2 + 2) = 0.50`. Compare `"Temple"` and `"Beach"` (under `nature`): their `LCA` is `"root"` at depth `0`, giving `0.00`.

### Skeptical Mentor Questions

1. *Why fit TF-IDF on 2 strings at a time instead of the whole dataset?* Fitting on all `N` names would leak test-place vocabulary frequencies into training pairs; pairwise fitting eliminates that leakage.
2. *What if a place is missing language or coordinates?* `composite_similarity` skips missing dimensions and renormalizes the remaining weights to sum to `1.0`.
3. *Why did `cult` need validation?* Passing a plain string instead of a sequence of tags previously iterated over characters; `_extract_tags` now rejects strings with a `TypeError`.

---

## 4. `evaluate.py`

**Purpose:** `evaluate.py` measures how well pairwise proximity predicts pairwise emotional distance (`Jensen-Shannon distance` between place emotion profiles) without leaking held-out places into training. It supports Leave-One-Place-Out (`LPO`), Leave-Both-Places-Out (`LBPO`), place-permutation `p`-values, bootstrap CIs, and one-dimension-removed ablations.

### Top 3 Functions Step-by-Step

1. **`iter_leave_place_out_splits(pair_i, pair_j, n_places)`**:
   1. Loops over each place `p_idx` in `0..n_places-1`.
   2. Puts all pairs touching `p_idx` in `test_mask`, and puts all remaining pairs (neither endpoint is `p_idx`) in `train_mask`.
2. **`evaluate_matrices(jsd_mat, features, ...)`**:
   1. Standardizes features inside each training fold (`_prepare_folds`) and fits Ridge (`M4`) and NNLS (`M5`) against `-JSD`.
   2. Computes mean fold Spearman, `n_bootstrap` place-level CIs, `n_permutations` place-label shuffles for `p`-values, and leave-one-feature-out ablations (`delta_spearman`).
3. **`evaluate_leave_both_places_out(jsd_mat, features, max_pairs=300, seed=42)`**:
   1. Samples up to `max_pairs` pairs; for each pair `(i, j)`, excludes every pair touching `i` OR `j` from training.
   2. Evaluates `M0–M2`, `M4`, and `M5` across those strictly unseen-endpoint test pairs.

### Worked Tiny Example

Suppose Place A has CHIME profile `[0.5, 0.2, 0.1, 0.1, 0.1]` and Place B has `[0.1, 0.5, 0.2, 0.1, 0.1]`. `emotional_distance` computes base-2 `jensenshannon(A, B) ≈ 0.365` (bounded in `[0, 1]`), so the regression target similarity is `-0.365`.

### Skeptical Mentor Questions

1. *Why isn't `LPO` enough?* In `LPO`, if test pair `(A, B)` is evaluated in fold `A`, place `B` still appears in training pairs `(B, C)`, `(B, D)`, etc. `LBPO` removes both `A` and `B`, and ranking `x_te_s @ coef` without the per-fold `y_mean` intercept prevents a negative pooling artifact across single-pair folds.
2. *Why permute place indices instead of pair values?* Pairwise distances share endpoints and are not independent; permuting the `N x N` JSD matrix rows/columns preserves that graph dependence under the null.
3. *Why report `delta_spearman` ablations instead of raw Ridge weights?* Raw weights depend on feature variance and scale; `delta_spearman` directly measures how much held-out prediction drops when a dimension is removed.

---

## 5. `real_data_check.py`

**Purpose:** `real_data_check.py` tests our proximity pipeline on an external public dataset (Zenodo 10073091: Sri Lankan tourist reviews) as an out-of-domain proxy check. It verifies file integrity, profiles the CSV, strips leaky venue nouns from names, and tests sensitivity to taxonomies, lexicon buckets, review-count imbalance, and `LBPO`.

### Top 3 Functions Step-by-Step

1. **`load_reviews_csv()` & `verify_file_md5()`**:
   1. Downloads or reads cached `Reviews.csv` and verifies its MD5 equals `da9f4fedb69e063194d0b6bf450be5d4`.
   2. Deletes the file and raises `ValueError` on any mismatch.
2. **`_place_rating_and_affect_profiles(rows, ...)`**:
   1. Aggregates 1–5 star histograms and 5-bucket `PURE_AFFECT_LEXICON` counts per destination (`>= 10` reviews, `76` places).
   2. Normalizes each into a probability distribution (with `+0.5` default Laplace smoothing on affect counts).
3. **`evaluate_real_reviews(rows)` & `taxonomy_sensitivity(rows)`**:
   1. Runs `LPO` (`B=1000` permutations) on star-rating JSD and affect JSD, plus `three_group`/`flat`/`four_group` taxonomy sensitivity and `strip_names=True` venue-noun stripping.
   2. Exploratory lexicon sensitivity helpers (`affect_drop_one_bucket`, `affect_balanced_subsample`, `affect_smoothing_sensitivity`) live in `lexicon_checks.py`.

### Worked Tiny Example

For `"Mirissa Beach"`, `strip_venue_nouns_from_name` removes `"Beach"` and returns `"Mirissa"`. Across all `76` destinations, doing this drops `M2` (`semantic_name`) affect Spearman from `0.066 [0.022, 0.101]` to `0.015 [-0.017, 0.042]`, proving the raw-name signal was category-word leakage.

### Skeptical Mentor Questions

1. *Does this prove proximity predicts CHIME recovery emotions?* No. It only shows weak (`0.05–0.12`) out-of-sample correlation on tourist star ratings and a custom keyword list.
2. *Why did `flat` taxonomy beat `three_group` on affect (`0.187` vs `0.116`)?* Exact `Location_Type` matching (`Beaches` vs `Waterfalls` = `0.0`) avoids grouping types whose review tone differs.
3. *Why keep `real_data_check.py` if the effect is small?* Because honest checks (like venue-noun stripping killing `M2` and wide `LBPO` CIs crossing zero for `M4`/`M5`) prevent overclaiming before touching real recovery data.
