# Proximity Validation Results

## 1. Synthetic Estimator Check (`35` runs, `7` regimes)

Source: [research/results/summary.md](results/summary.md) and [research/results/experiments.csv](results/experiments.csv), generated with `leak_type_in_name=False` and `semantic_backend="tfidf"`.

- **Active vs. inactive dimension ranking:** Across all `6` non-null regimes, Ridge (`M4`) and NNLS (`M5`) assign higher weights to planted active dimensions than to inactive dimensions (`~0.000`). In `null_signal`, both stay near zero (`M4 = -0.021`, `M5 = -0.008`), confirming permutation calibration.
- **Non-proportional weight recovery:** In `balanced_4dim`, planted variance shares are roughly balanced (`0.23/0.31/0.23/0.23`), yet learned `M4` weights are `0.037` (geo), `0.023` (cat), `0.028` (ling), and `0.007` (cult) — a ~5x gap between `geo` and `cult` due to differing pairwise feature distributions and scaling. Therefore, `M4`/`M5` rank active dimensions above null ones rather than recovering planted strengths proportionally.
- **High place-level heterogeneity (`cat_only_high_place`):** Increasing within-type place variance (`Var(Place|Type) = 0.297` vs `0.038`) lowers category-only `M1` from `0.322` to `0.184` and `M4` from `0.217` to `0.136`.
- **Non-leaky names:** With `leak_type_in_name=False`, `M2` (`semantic_name`) stays near zero across all regimes (`-0.002` to `0.019`).

## 2. External Public Dataset Check (Zenodo 10073091, CC BY 4.0)

Citation: Sewwandi, T. (2023). Tourist Reviews of Sri Lankan Destinations Dataset (v1). Zenodo. https://doi.org/10.5281/zenodo.10073091 (CC BY 4.0).

Source: [research/results/real_data_profile.md](results/real_data_profile.md) and [research/results/real_data_summary.md](results/real_data_summary.md).

- **Measured dataset profile (`Reviews.csv`, MD5 `da9f4fedb69e063194d0b6bf450be5d4`):** `16,156` rows across `76` distinct destinations and `14` columns. No coordinate or distance columns are present (`has_coordinates=False`), so `geo` uses binary `same_city`/`same_province` flags and is not comparable to synthetic Haversine distance.
- **Proxy caveat:** These are tourist star ratings and review text, not CHIME emotions in recovery narratives.
- **Variance decomposition (star ratings):** `type_share = 0.0160` (`1.6%`), `place_within_type_share = 0.0484` (`4.8%`), and `residual = 0.9356` (`93.6%` unexplained within-place review variation).
- **LPO CV (`B=1000` place permutations) & one-dimension-removed ablations:**
  - **Star ratings (1–5 JSD):** `M0` (`0.077`, `p = 0.0030`, 95% CI `[0.037, 0.123]`) slightly exceeds `M1` (`0.060`, `p = 0.0070`, `[0.024, 0.098]`); `M2` is null (`-0.001`, `p = 0.5145`); `M4` reaches `0.089` (`p = 0.0010`, `[0.055, 0.126]`) and `M5` reaches `0.096` (`p = 0.0010`, `[0.052, 0.134]`). Dropping `geo` hurts `M4` most (`-0.041`), followed by `category_tree` (`-0.014`), while dropping `semantic_name` slightly improves `M4` (`+0.006`).
  - **Custom affect lexicon (JSD, 57 words in `PURE_AFFECT_LEXICON`, disjoint from venue nouns):** `M1` (`0.116`, `p = 0.0010`, `[0.068, 0.161]`) exceeds `M0` (`0.047`, `p = 0.0120`, `[0.016, 0.078]`); `M4` and `M5` both reach `0.102` (`p = 0.0010`, `[0.057, 0.145]`). Dropping `category_tree` hurts `M4` (`-0.014`), dropping `geo` is `-0.001`, and dropping `semantic_name` helps (`+0.011`).

## 3. Sensitivity & Skeptical Checks on the Real Dataset

- **Venue-noun leakage in `Location_Name`:** Stripping category words (`Beach`, `Temple`, `Falls`, etc.) drops affect `M2` from `0.066` (`[0.022, 0.101]`) to `0.015` (`[-0.017, 0.042]`, CI crosses zero), showing raw `semantic_name` signal came mostly from venue-type words in place names.
- **Taxonomy sensitivity:** Grouping `Location_Type` into `three_group` or `four_group` does not uniformly beat `flat` exact-type matching (`flat` affect `M1 = 0.187` vs `three_group = 0.116` and `four_group = 0.106`; `four_group` ratings `M1 = 0.095` vs `flat = 0.069`).
- **Lexicon robustness (exploratory):**
  - *Drop-one-bucket:* Removing `calm_peace` drops affect `M1` from `0.116` to `0.056` (`M4` `0.102` to `0.087`), showing sensitivity to that bucket.
  - *Balanced subsampling (`20` repeats, `35` reviews/place):* Affect `M1` averages `0.074` (`SD = 0.020`, `0.043–0.102`) and `M4` averages `0.063` (`SD = 0.020`, `0.031–0.096`), lower than full-sample estimates due to review-count imbalance.
  - *Smoothing (`alpha` in `{0.1, 0.5, 1.0}`):* Nearly invariant (`M1 = 0.116`, `M4 = 0.102–0.103`).
- **Leave-Both-Places-Out (LBPO, `300` pairs, without per-fold intercept):**
  - *Artifact fix:* Earlier LBPO numbers (`M4/M5` `-0.058/-0.059` on ratings, `-0.015` on affect) came from pooling single-pair predictions that included each fold's training mean `y_mean`, which moves inversely with the held-out pair's target. Ranking `x_te_s @ coef` without `y_mean` removes that bias.
  - *Real dataset (`76` places):* Corrected LBPO `M4`/`M5` are positive (`0.082 [-0.022, 0.192]` and `0.072 [-0.032, 0.178]` on ratings; `0.112 [-0.025, 0.198]` on affect), though their 95% CIs cross zero while fixed `M1` (`0.121 [0.017, 0.227]` ratings, `0.229 [0.121, 0.313]` affect) and `M0` (`0.124 [0.010, 0.231]` ratings) stay strictly above zero.
  - *Synthetic (`seed=0`, `300` pairs):* `null_signal` stays near zero (`M4 = -0.023 [-0.106, 0.099]`, `M5 = -0.067 [-0.172, 0.056]`), `cat_only_unconfounded` gives `M4 = 0.209 [0.093, 0.314]` (`M1 = 0.362 [0.242, 0.447]`), and `balanced_4dim` gives `M4 = 0.257 [0.156, 0.372]` and `M5 = 0.195 [0.095, 0.308]`.

## 4. Partial Pooling: `place_id` vs. `place_type`

Source: [research/results/partial_pooling.md](results/partial_pooling.md) (`10` within-place 50/50 visit splits; `type_only` uses leave-one-place-out full observed training visits).

- **Synthetic sanity check (`59` eligible places):**
  - When `place_strength = 0.0` (places within a type share one true CHIME distribution), `type_only` stays best (`0.0518` JSD across all `n_obs`), and neither `place_only` (`0.0638` at `half`) nor partial pooling beats it falsely.
  - When `place_strength = 0.4`, unpooled `place_only` loses to `type_only` at `n_obs = 1` (`ΔJSD = -0.0323 [-0.0454, -0.0175]`), whereas `pooled_m2` beats `type_only` at `n_obs = 1` (`+0.0287 [+0.0226, +0.0352]`) through `half` (`+0.0803 [+0.0692, +0.0923]`, `96.6%` win rate).
  - When `place_strength = 1.0`, `place_only` at `half` drops JSD from `0.3170` (`type_only`) to `0.0587` (`ΔJSD = +0.2583`, `100.0%` win rate).
- **Zenodo `10073091` proxy (`76` places, `16,156` reviews):**
  - *Ratings (`1–5` JSD, `type_only = 0.1776`):* Unpooled `place_only` performs worse than `type_only` at low history sizes (`n_obs = 1` `ΔJSD = -0.3096 [-0.3323, -0.2782]` to `n_obs = 10` `-0.0658 [-0.0868, -0.0433]`). Partial pooling (`pooled_m10`) never underperforms `type_only` at `n_obs = 1..5`, becomes significantly better by `n_obs = 10` (`0.1634` JSD, `ΔJSD = +0.0142 [+0.0017, +0.0271]`), and at `half` reaches `0.1117` (`ΔJSD = +0.0660 [+0.0467, +0.0865]`, `77.6%` win rate), beating both `type_only` (`0.1776`) and unpooled `place_only` (`0.1163`).
  - *Affect (`5-bucket` JSD, `type_only = 0.2048`):* Unpooled `place_only` again loses at `n_obs = 1..10` (`-0.2232` to `-0.1082`). `pooled_m10` stays comparable to `type_only` at `n_obs = 1..10` (`+0.0006` to `+0.0097`) and reaches `0.1387` at `half` (`ΔJSD = +0.0661 [+0.0480, +0.0878]`, `77.6%` win rate), beating both `type_only` (`0.2048`) and `place_only` (`0.1467`).
  - **Takeaway:** Place-specific profiles carry real signal beyond `place_type` once enough visits accumulate (`~10+` to `half`), but unpooled `place_id` fails at low counts (`1–5`). Partial pooling captures the place-specific gain without overfitting sparse places.

## 5. EXIF-to-PlaceVisit Technical Plumbing Check

Source: [research/results/exif_demo_output.md](results/exif_demo_output.md) and [research/proximity_validation/exif_place_visit_demo.py](proximity_validation/exif_place_visit_demo.py). Strictly a technical coordinate/proximity check (not scientific evidence).

- Read real camera EXIF `GPSLatitude`, `GPSLongitude`, and `DateTimeOriginal` from `9` CC-licensed Wikimedia Commons JPEGs cached outside git (`CC0`, `CC BY 2.0`, `CC BY-SA 2.0`, `CC BY-SA 3.0`) spanning London, San Francisco, Seattle, and Kandy into `9` `PlaceVisit` records, and computed `64`-bit `dHash` Hamming similarity.
- Verified unit consistency in `dreams_app.location_proximity.calculate_distance` (returns **meters**, divided by `1000.0` before `normalize_geographic_distance`) and tested `dHash` visual proximity:
  - Two photos at Elizabeth Tower (`elizabeth_tower_2011.jpg`, `elizabeth_tower_2022.jpg`): `0.015 km` (`15 m`), Geo Prox `1.000`, `dHash Sim = 0.391`, Composite Prox `1.000` (`big_ben_2025.jpg` vs `2011`: `0.044 km`, `dHash Sim = 0.594`), showing low-level `dHash` alone misses cross-year viewpoint changes and benefits from GPS + CLIP fusion.
  - Two Seattle Park photos sharing exact coordinate (`seattle_park_flag.jpg`, `seattle_park_horse.jpg`, `0.000 km`): Geo Prox `1.000`, `dHash Sim = 0.547`.
  - Nearby distinct categories in Kandy (`kandy_buddha_station.jpg` `temple` vs `kandy_market.jpg` `cafe`): `0.315 km`, Geo Prox `0.998`, `dHash Sim = 0.438`, Category Prox `0.0`, Composite Prox `0.428`.
  - Cross-continent (`kandy_market.jpg` vs `san_francisco_waterfront.jpeg`): `14,459.828 km`, Geo Prox `0.000`.

## 6. Time-and-Ordering Experiment (Chronological Split)

Source: [research/results/temporal_order.md](results/temporal_order.md) and [research/proximity_validation/temporal_order.py](proximity_validation/temporal_order.py).

- **Elapsed-time vs. visit-index slope:** Unit-tested on bursty vs spaced visit cadences (`test_index_vs_elapsed_days_slope_distinguishes_bursty_cadence`), showing visit-index OLS slope misstates temporal rates compared to `days_since_start`.
- **Chronological past→future split on Zenodo `10073091` (`76` places, earliest 50% of `Published_Date` predicting latest 50%):**
  - *Ratings (`1–5` JSD, `type_only = 0.1839`):* `place_only = 0.1354` (`+0.0485`), **`pooled_m10 = 0.1280`** (`ΔJSD = +0.0559 [+0.0371, +0.0761]`, `69.7%` win rate), beating `place_recency` (`0.1456`) and `pooled_m10_recency` (`0.1362`).
  - *Affect (`5-bucket` JSD, `type_only = 0.2092`):* `place_only = 0.1594` (`+0.0499`), **`pooled_m10 = 0.1511`** (`ΔJSD = +0.0581 [+0.0379, +0.0781]`, `75.0%` win rate), while aggressive `180`-day recency decay hurt (`0.1753`), demonstrating that recency weighting should be empirically tested rather than assumed.
