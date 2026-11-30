# Proximity Validation Results

## 1. Synthetic Estimator Check (Non-Leaky Generator)

Using [generate.py](proximity_validation/generate.py) (`leak_type_in_name=False`, independent `geo`, `category`/`group`, `language`, `cultural_tags`, `place`, and `user` effects), 35 sweep runs (`7` regimes × `5` seeds) test whether leave-place-out Ridge (`M4`) and NNLS (`M5`) **rank active dimensions above inactive ones** ([summary.md](results/summary.md)):

- **Null baseline (`null_signal`):** all models stay near zero (`M4 = -0.021`, `M5 = -0.008`, learned weights ~`0.000`).
- **Non-leaky names:** `M2 (semantic_name)` stays near zero (`-0.002` to `0.019`) when category words are omitted from names.
- **Ranking active vs. inactive dimensions (not proportional recovery):**
  - Sparse regimes rank the planted dimensions above inactive ones (`~0.000`): `cat_only_unconfounded` (`w_cat=0.076`), `geo_plus_lang` (`w_geo=0.095, w_ling=0.053` vs `w_cat=0.003, w_cult=-0.002`), and `cult_plus_cat` (`w_cult=0.028, w_cat=0.024` vs `w_geo=-0.001, w_ling=-0.003`).
  - However, under `balanced_4dim` (equal planted strengths `1.0`, planted share `0.23/0.31/0.23/0.23`), learned Ridge coefficients (`0.037/0.023/0.028/0.007`) show a roughly **5× gap** between `geo` (`0.037`) and `cult` (`0.007`). Ridge/NNLS rank active dimensions above noise rather than recovering proportional magnitudes across heterogeneous feature shapes (Jaccard tags, tree depths, Haversine decay).

Synthetic runs only check estimator behavior under generator assumptions and say nothing about real human emotions.

---

## 2. External Public Dataset Check (`Zenodo 10073091`, `CC-BY-4.0`)

To test outside our own generator, [real_data_check.py](proximity_validation/real_data_check.py) evaluates **16,156 public destination reviews** across **76 destinations** (`11` `Location_Type` values, `36` cities; citation: Sewwandi, T. (2023). *Tourist Reviews of Sri Lankan Destinations Dataset* (v1). Zenodo. https://doi.org/10.5281/zenodo.10073091 (CC BY 4.0), no specific platform named in the record) using strict leave-place-out CV and `B = 1000` place-level permutations ([real_data_summary.md](results/real_data_summary.md)):

- **Small, mixed effects (`n = 76` places, Spearman `0.05`–`0.12`):**
  - On **1–5 star ratings (`-JSD`)**, coarse geography (`same_city/province`, `M0 = 0.077`, `p = 0.0030` / `< 0.01`) slightly exceeds `category_tree` (`M1 = 0.060`, `p = 0.0070` / `< 0.01`), `semantic_name` is null (`M2 = -0.001`, `p = 0.5145`), and NNLS (`M5 = 0.096`, `p < 0.01`, weights `geo=0.012, cat=0.006, sem=0.0`) improves slightly over single features.
  - On the **custom affect lexicon (`-JSD`)**, the pattern flips: `category_tree` leads (`M1 = 0.116`, `p < 0.01`), `semantic_name` reaches `0.066` (`p < 0.01`, likely reflecting real destination names containing `"Beach"` or `"Temple"`), while geography is weaker (`M0 = 0.047`, `p = 0.0120`).
- **Rating variance decomposition:** `type_share = 0.0160` (`1.6%`), `place_within_type_share = 0.0484` (`4.8%`), and **`93.6%` (`residual_share = 0.9356`) is unexplained within-place review variation**. While `place_within_type` is ~3× `type_share`, both are small fractions of total review variance.

### Proxy & Lexicon Limits
- **Tourist reviews as a proxy:** Public destination star ratings and review keywords are an external proxy benchmark only—not evidence about `CHIME` emotions in personal recovery narratives.
- **Affect lexicon (`PURE_AFFECT_LEXICON`):** A custom 57-word English keyword list (5 buckets with `+0.5` smoothing) written inside `real_data_check.py` under this repository's MIT license (not a validated psychometric instrument like NRC EmoLex). Unit tests enforce (`validate_lexicon_excludes_venue_nouns`) that none of the 57 words overlap the taxonomy category labels or common venue nouns (`temple`, `beach`, `museum`, `park`, etc.).
