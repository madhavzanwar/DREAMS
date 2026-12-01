# External Public Dataset Check (Zenodo 10073091, CC-BY-4.0)

Citation: Sewwandi, T. (2023). Tourist Reviews of Sri Lankan Destinations Dataset (v1). Zenodo. https://doi.org/10.5281/zenodo.10073091 (CC BY 4.0).
Sample: `76` destinations (`2850` pairs, `16156` reviews). Note: this is a tourist rating/text proxy, not CHIME emotions from recovery narratives.

Star-rating variance decomposition: `type_share=0.0160` (`1.6%`), `place_within_type_share=0.0484` (`4.8%`), `residual=0.9356` (`93.6%` unexplained within-place review variation).
Affect lexicon: custom 57-word English keyword list (`PURE_AFFECT_LEXICON`, 5 buckets with +0.5 smoothing, repository MIT license), verified disjoint from all taxonomy and venue nouns.

## Leave-Place-Out CV & Place-Permutation Results (`B=1000`)

| Target (proxy) | Model | Fold Spearman | Permutation p | 95% Fold CI |
|---|---|---:|---:|---|
| Star ratings (1-5 JSD) | `M0` | 0.077 | p < 0.01 (0.0030) | [0.037, 0.123] |
| Star ratings (1-5 JSD) | `M1` | 0.060 | p < 0.01 (0.0070) | [0.024, 0.098] |
| Star ratings (1-5 JSD) | `M2` | -0.001 | 0.514 (0.5145) | [-0.029, 0.029] |
| Star ratings (1-5 JSD) | `M4` | 0.089 | p < 0.01 (0.0010) | [0.055, 0.126] |
| Star ratings (1-5 JSD) | `M5` | 0.096 | p < 0.01 (0.0010) | [0.052, 0.134] |
| Star ratings (1-5 JSD) ablations (`M4`) | `ΔSpearman` | -geo: -0.041, -category_tree: -0.014, -semantic_name: +0.006 | — | — |
| Custom affect lexicon (JSD) | `M0` | 0.047 | 0.012 (0.0120) | [0.016, 0.078] |
| Custom affect lexicon (JSD) | `M1` | 0.116 | p < 0.01 (0.0010) | [0.068, 0.161] |
| Custom affect lexicon (JSD) | `M2` | 0.066 | p < 0.01 (0.0010) | [0.022, 0.101] |
| Custom affect lexicon (JSD) | `M4` | 0.102 | p < 0.01 (0.0010) | [0.057, 0.145] |
| Custom affect lexicon (JSD) | `M5` | 0.102 | p < 0.01 (0.0010) | [0.057, 0.145] |
| Custom affect lexicon (JSD) ablations (`M4`) | `ΔSpearman` | -geo: -0.001, -category_tree: -0.014, -semantic_name: +0.011 | — | — |

## Taxonomy Sensitivity (`M1` and `M4` LPO Spearman)

| Taxonomy | Target | M1 (95% CI) | M4 (95% CI) |
|---|---|---|---:|
| `three_group` | Ratings | 0.060 [0.032, 0.099] | 0.089 [0.057, 0.136] |
| `three_group` | Affect | 0.116 [0.074, 0.150] | 0.102 [0.059, 0.132] |
| `flat` | Ratings | 0.069 [0.044, 0.102] | 0.091 [0.057, 0.136] |
| `flat` | Affect | 0.187 [0.142, 0.223] | 0.125 [0.085, 0.154] |
| `four_group` | Ratings | 0.095 [0.059, 0.132] | 0.101 [0.066, 0.144] |
| `four_group` | Affect | 0.106 [0.065, 0.139] | 0.091 [0.052, 0.118] |

## Raw vs. Stripped Place Names (`M2` and `M4`)

| Condition | Target | M2 (95% CI) | M4 (95% CI) |
|---|---|---|---:|
| Raw names | Ratings | -0.001 [-0.029, 0.029] | 0.089 [0.055, 0.126] |
| Raw names | Affect | 0.066 [0.022, 0.101] | 0.102 [0.057, 0.145] |
| Stripped venue nouns | Ratings | -0.007 [-0.033, 0.022] | 0.099 [0.062, 0.134] |
| Stripped venue nouns | Affect | 0.015 [-0.017, 0.042] | 0.107 [0.061, 0.152] |

## Lexicon Robustness (Exploratory, Affect JSD)

### Drop-One-Bucket

| Dropped bucket | M1 Spearman | M4 Spearman |
|---|---:|---:|
| `calm_peace` | 0.056 | 0.087 |
| `joy_delight` | 0.116 | 0.098 |
| `awe_inspiration` | 0.092 | 0.074 |
| `warmth_belonging` | 0.121 | 0.105 |
| `discomfort_distress` | 0.135 | 0.117 |

### Balanced Subsampling (`n_repeats=20`, `subsample_n=35`)

| Model | Mean Spearman | SD | Min | Max |
|---|---:|---:|---:|---:|
| `M0` | 0.025 | 0.016 | 0.001 | 0.063 |
| `M1` | 0.074 | 0.020 | 0.043 | 0.102 |
| `M2` | 0.044 | 0.015 | 0.011 | 0.079 |
| `M4` | 0.063 | 0.020 | 0.031 | 0.096 |
| `M5` | 0.063 | 0.020 | 0.031 | 0.096 |

### Smoothing Sensitivity

| Alpha | M1 Spearman | M4 Spearman |
|---:|---:|---:|
| 0.1 | 0.116 | 0.103 |
| 0.5 | 0.116 | 0.102 |
| 1.0 | 0.116 | 0.102 |

## Leave-One-Place-Out vs. Leave-Both-Places-Out (`max_pairs=300`)

| Target | Model | LPO Fold Spearman | LBPO Pair Spearman (95% CI) |
|---|---|---:|---|
| Ratings | `M0` | 0.077 | 0.124 [0.010, 0.231] |
| Ratings | `M1` | 0.060 | 0.121 [0.017, 0.227] |
| Ratings | `M2` | -0.001 | 0.031 [-0.083, 0.147] |
| Ratings | `M4` | 0.089 | 0.082 [-0.022, 0.192] |
| Ratings | `M5` | 0.096 | 0.072 [-0.032, 0.178] |
| Affect | `M0` | 0.047 | 0.007 [-0.119, 0.110] |
| Affect | `M1` | 0.116 | 0.229 [0.121, 0.313] |
| Affect | `M2` | 0.066 | 0.070 [-0.056, 0.166] |
| Affect | `M4` | 0.102 | 0.112 [-0.025, 0.198] |
| Affect | `M5` | 0.102 | 0.112 [-0.025, 0.198] |
