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
| Star ratings (1-5 JSD) weights | `M4/M5` | geo=0.012, cat=0.008, sem=-0.004 | — | NNLS: {'geo': 0.012, 'category_tree': 0.006, 'semantic_name': 0.0} |
| Custom affect lexicon (JSD) | `M0` | 0.047 | 0.012 (0.0120) | [0.016, 0.078] |
| Custom affect lexicon (JSD) | `M1` | 0.116 | p < 0.01 (0.0010) | [0.068, 0.161] |
| Custom affect lexicon (JSD) | `M2` | 0.066 | p < 0.01 (0.0010) | [0.022, 0.101] |
| Custom affect lexicon (JSD) | `M4` | 0.102 | p < 0.01 (0.0010) | [0.057, 0.145] |
| Custom affect lexicon (JSD) | `M5` | 0.102 | p < 0.01 (0.0010) | [0.057, 0.145] |
| Custom affect lexicon (JSD) weights | `M4/M5` | geo=0.007, cat=0.010, sem=0.008 | — | NNLS: {'geo': 0.007, 'category_tree': 0.01, 'semantic_name': 0.008} |
