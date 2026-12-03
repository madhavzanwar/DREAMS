# Time-and-Ordering Experiment (Chronological Split, Zenodo 10073091)

Earliest 50% of reviews by `Published_Date` predict latest 50% of reviews at the same destination.
Places: `76`, recency half-life `180` days.

## Ratings (1-5 JSD)

| Model | Future JSD | ΔJSD vs `type_only` (95% CI) | Win rate |
|---|---:|---|---:|
| `type_only` | 0.1839 | +0.0000 [+0.0000, +0.0000] | 50.0% |
| `place_only` | 0.1354 | +0.0485 [+0.0278, +0.0705] | 65.8% |
| `place_recency` | 0.1456 | +0.0383 [+0.0154, +0.0630] | 59.2% |
| `pooled_m10` | 0.1280 | +0.0559 [+0.0371, +0.0761] | 69.7% |
| `pooled_m10_recency` | 0.1362 | +0.0478 [+0.0255, +0.0700] | 65.8% |

## Affect (5-bucket JSD)

| Model | Future JSD | ΔJSD vs `type_only` (95% CI) | Win rate |
|---|---:|---|---:|
| `type_only` | 0.2092 | +0.0000 [+0.0000, +0.0000] | 50.0% |
| `place_only` | 0.1594 | +0.0499 [+0.0264, +0.0711] | 69.7% |
| `place_recency` | 0.1897 | +0.0196 [-0.0080, +0.0462] | 57.9% |
| `pooled_m10` | 0.1511 | +0.0581 [+0.0379, +0.0781] | 75.0% |
| `pooled_m10_recency` | 0.1753 | +0.0339 [+0.0101, +0.0577] | 61.8% |
