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
