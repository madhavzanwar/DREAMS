"""Sweep script evaluating synthetic weight recovery and confounding across regimes."""

import csv
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from research.proximity_validation.evaluate import evaluate_dataset  # noqa: E402
from research.proximity_validation.generate import (  # noqa: E402
    GeneratorConfig,
    generate_dataset,
)

DEFAULT_CSV_PATH = _REPO_ROOT / "research" / "results" / "experiments.csv"
DEFAULT_SUMMARY_PATH = _REPO_ROOT / "research" / "results" / "summary.md"

REGIMES: Tuple[Tuple[str, Dict[str, float]], ...] = (
    (
        "null_signal",
        {
            "geo_category_correlation": 0.0,
            "geo_strength": 0.0,
            "category_strength": 0.0,
            "group_strength": 0.0,
            "lang_strength": 0.0,
            "cult_strength": 0.0,
            "place_strength": 0.0,
        },
    ),
    (
        "cat_only_unconfounded",
        {
            "geo_category_correlation": 0.0,
            "geo_strength": 0.0,
            "category_strength": 1.0,
            "group_strength": 0.8,
            "lang_strength": 0.0,
            "cult_strength": 0.0,
            "place_strength": 0.0,
        },
    ),
    (
        "cat_only_geo_confounded",
        {
            "geo_category_correlation": 1.0,
            "geo_strength": 0.0,
            "category_strength": 1.0,
            "group_strength": 0.8,
            "lang_strength": 0.0,
            "cult_strength": 0.0,
            "place_strength": 0.0,
        },
    ),
    (
        "cat_only_high_place",
        {
            "geo_category_correlation": 0.0,
            "geo_strength": 0.0,
            "category_strength": 1.0,
            "group_strength": 0.8,
            "lang_strength": 0.0,
            "cult_strength": 0.0,
            "place_strength": 1.0,
        },
    ),
    (
        "balanced_4dim",
        {
            "geo_category_correlation": 0.0,
            "geo_strength": 1.0,
            "category_strength": 1.0,
            "group_strength": 0.6,
            "lang_strength": 1.0,
            "cult_strength": 1.0,
            "place_strength": 0.4,
        },
    ),
    (
        "geo_plus_lang",
        {
            "geo_category_correlation": 0.0,
            "geo_strength": 1.5,
            "category_strength": 0.3,
            "group_strength": 0.2,
            "lang_strength": 1.2,
            "cult_strength": 0.0,
            "place_strength": 0.3,
        },
    ),
    (
        "cult_plus_cat",
        {
            "geo_category_correlation": 0.0,
            "geo_strength": 0.0,
            "category_strength": 1.0,
            "group_strength": 0.5,
            "lang_strength": 0.0,
            "cult_strength": 1.4,
            "place_strength": 0.3,
        },
    ),
)

CSV_COLUMNS = (
    "regime",
    "seed",
    "n_eligible_places",
    "n_pairs",
    "p_geo_share",
    "p_cat_share",
    "p_ling_share",
    "p_cult_share",
    "m0_spearman",
    "m1_spearman",
    "m2_spearman",
    "m3_spearman",
    "m4_spearman",
    "m4_r2",
    "m4_p_value",
    "m5_spearman",
    "w_m4_geo",
    "w_m4_category_tree",
    "w_m4_semantic_name",
    "w_m4_ling",
    "w_m4_cult",
    "var_group_share",
    "var_type_within_group_share",
    "var_place_within_type_share",
    "var_residual_share",
)


def _planted_dim_shares(cfg: GeneratorConfig) -> Tuple[float, float, float, float]:
    sq = np.array(
        [
            cfg.geo_strength**2,
            cfg.category_strength**2 + cfg.group_strength**2,
            cfg.lang_strength**2,
            cfg.cult_strength**2,
        ],
        dtype=float,
    )
    tot = float(np.sum(sq))
    if tot <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)
    return tuple(float(x / tot) for x in sq)


def run_sweep(
    regimes: Sequence[Tuple[str, Dict[str, float]]] = REGIMES,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    n_permutations: int = 200,
    n_bootstrap: int = 100,
    min_visits: int = 5,
    base_kwargs: Optional[Dict[str, object]] = None,
) -> List[Dict[str, object]]:
    """Run LPO evaluation across multi-dimension planted regimes and seeds."""
    extra = dict(base_kwargs or {})
    rows: List[Dict[str, object]] = []
    for name, params in regimes:
        for seed in seeds:
            cfg = GeneratorConfig(**params, **extra)
            p_geo, p_cat, p_ling, p_cult = _planted_dim_shares(cfg)
            ds = generate_dataset(cfg, seed=int(seed))
            res = evaluate_dataset(
                ds,
                min_visits=min_visits,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                semantic_backend="tfidf",
                seed=int(seed),
                permutation_include_m5=False,
            )
            rows.append(
                {
                    "regime": name,
                    "seed": seed,
                    "n_eligible_places": res.n_eligible_places,
                    "n_pairs": res.n_pairs,
                    "p_geo_share": round(p_geo, 4),
                    "p_cat_share": round(p_cat, 4),
                    "p_ling_share": round(p_ling, 4),
                    "p_cult_share": round(p_cult, 4),
                    "m0_spearman": round(res.models["M0"].spearman, 4),
                    "m1_spearman": round(res.models["M1"].spearman, 4),
                    "m2_spearman": round(res.models["M2"].spearman, 4),
                    "m3_spearman": round(res.models["M3"].spearman, 4),
                    "m4_spearman": round(res.models["M4"].spearman, 4),
                    "m4_r2": round(res.models["M4"].r2 or 0.0, 4),
                    "m4_p_value": round(res.models["M4"].p_value or 1.0, 4),
                    "m5_spearman": round(res.models["M5"].spearman, 4),
                    "w_m4_geo": round(res.m4_weights["geo"], 4),
                    "w_m4_category_tree": round(res.m4_weights["category_tree"], 4),
                    "w_m4_semantic_name": round(res.m4_weights["semantic_name"], 4),
                    "w_m4_ling": round(res.m4_weights["ling"], 4),
                    "w_m4_cult": round(res.m4_weights["cult"], 4),
                    "var_group_share": round(res.variance.group_share, 4),
                    "var_type_within_group_share": round(
                        res.variance.type_within_group_share, 4
                    ),
                    "var_place_within_type_share": round(
                        res.variance.place_within_type_share, 4
                    ),
                    "var_residual_share": round(res.variance.residual_share, 4),
                }
            )
    return rows


def write_experiments_csv(rows: Sequence[Dict[str, object]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _mean(grp: Sequence[Dict[str, object]], key: str) -> float:
    return float(np.mean([float(r[key]) for r in grp]))


def format_summary_markdown(rows: Sequence[Dict[str, object]]) -> str:
    """Format multi-regime synthetic sanity-check summary markdown."""
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["regime"]), []).append(row)

    lines = [
        "# Synthetic Estimator Check: Planted Contributions vs. Learned Weights",
        "",
        f"Runs: `{len(rows)}` across `{len(grouped)}` regimes (`leak_type_in_name=False`, `semantic_backend='tfidf'`).",
        (
            "Ridge/NNLS rank active dimensions above inactive ones (`~0.000`), though learned weights "
            "are not proportional to planted logit strengths when feature shapes differ (see `balanced_4dim`)."
        ),
        "",
        (
            "| Regime | M0 | M1 | M2 | M3 | M4 | M5 | "
            "Planted (g/c/l/cu) | Learned M4 (g/c/l/cu) | Var(Place\\|Type) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for regime, grp in grouped.items():
        planted = (
            f"{_mean(grp, 'p_geo_share'):.2f}/{_mean(grp, 'p_cat_share'):.2f}/"
            f"{_mean(grp, 'p_ling_share'):.2f}/{_mean(grp, 'p_cult_share'):.2f}"
        )
        learned = (
            f"{_mean(grp, 'w_m4_geo'):.3f}/{_mean(grp, 'w_m4_category_tree'):.3f}/"
            f"{_mean(grp, 'w_m4_ling'):.3f}/{_mean(grp, 'w_m4_cult'):.3f}"
        )
        lines.append(
            f"| `{regime}` | {_mean(grp, 'm0_spearman'):.3f} | {_mean(grp, 'm1_spearman'):.3f} | "
            f"{_mean(grp, 'm2_spearman'):.3f} | {_mean(grp, 'm3_spearman'):.3f} | {_mean(grp, 'm4_spearman'):.3f} | "
            f"{_mean(grp, 'm5_spearman'):.3f} | `{planted}` | `{learned}` | "
            f"{_mean(grp, 'var_place_within_type_share'):.3f} |"
        )
    return "\n".join(lines) + "\n"


def run_and_save(
    csv_path: Path = DEFAULT_CSV_PATH, summary_path: Path = DEFAULT_SUMMARY_PATH
) -> List[Dict[str, object]]:
    rows = run_sweep()
    write_experiments_csv(rows, csv_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        format_summary_markdown(rows), encoding="utf-8", newline="\n"
    )
    return rows


if __name__ == "__main__":
    out = run_and_save()
    print(f"Completed {len(out)} runs -> {DEFAULT_CSV_PATH}")
