"""Exploratory lexicon robustness checks for Zenodo 10073091 affect profiles."""

from typing import Dict, Sequence

import numpy as np

from research.proximity_validation.evaluate import compute_jsd_matrix, evaluate_matrices
from research.proximity_validation.real_data_check import (
    PURE_AFFECT_LEXICON,
    _build_place_features,
    _place_rating_and_affect_profiles,
    build_real_taxonomy,
)

FEAT_NAMES = ("geo", "category_tree", "semantic_name")


def affect_drop_one_bucket(
    rows: Sequence[Dict[str, str]],
    min_reviews: int = 10,
    n_permutations: int = 200,
    n_bootstrap: int = 100,
    seed: int = 42,
    taxonomy: str = "three_group",
) -> Dict[str, object]:
    """Drop each affect bucket in turn and re-evaluate affect JSD."""
    tax_nodes = build_real_taxonomy(taxonomy)
    out: Dict[str, object] = {}
    for bucket in PURE_AFFECT_LEXICON:
        reduced = {k: v for k, v in PURE_AFFECT_LEXICON.items() if k != bucket}
        places, _, a_vecs, _ = _place_rating_and_affect_profiles(rows, min_reviews=min_reviews, lexicon=reduced)
        out[bucket] = evaluate_matrices(
            compute_jsd_matrix(a_vecs),
            _build_place_features(places, tax_nodes),
            feature_names=FEAT_NAMES,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    return out


def affect_balanced_subsample(
    rows: Sequence[Dict[str, str]],
    seed: int = 42,
    n_repeats: int = 20,
    min_reviews: int = 10,
    taxonomy: str = "three_group",
) -> Dict[str, object]:
    """Subsample each eligible place to the minimum eligible review count across repeats."""
    tax_nodes = build_real_taxonomy(taxonomy)
    base_places, _, _, _ = _place_rating_and_affect_profiles(rows, min_reviews=min_reviews)
    if len(base_places) < 4:
        raise ValueError(f"Need at least 4 places with >= {min_reviews} reviews")
    target_n = min(int(p["n_reviews"]) for p in base_places)
    features = _build_place_features(base_places, tax_nodes)
    scores: Dict[str, list] = {m: [] for m in ("M0", "M1", "M2", "M4", "M5")}
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + rep)
        _, _, a_vecs, _ = _place_rating_and_affect_profiles(
            rows, min_reviews=min_reviews, rng=rng, subsample_n=target_n
        )
        models, _, _, _ = evaluate_matrices(
            compute_jsd_matrix(a_vecs),
            features,
            feature_names=FEAT_NAMES,
            n_permutations=0,
            n_bootstrap=5,
            seed=seed + rep,
        )
        for m in scores:
            scores[m].append(models[m].spearman)
    summary = {
        m: {
            "mean": float(np.mean(v)),
            "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "min": float(np.min(v)),
            "max": float(np.max(v)),
        }
        for m, v in scores.items()
    }
    return {"subsample_n": target_n, "n_repeats": n_repeats, "models": summary}


def affect_smoothing_sensitivity(
    rows: Sequence[Dict[str, str]],
    alphas: Sequence[float] = (0.1, 0.5, 1.0),
    min_reviews: int = 10,
    n_permutations: int = 200,
    n_bootstrap: int = 100,
    seed: int = 42,
    taxonomy: str = "three_group",
) -> Dict[float, object]:
    """Check sensitivity of affect JSD to Laplace smoothing alpha."""
    tax_nodes = build_real_taxonomy(taxonomy)
    out: Dict[float, object] = {}
    for alpha in alphas:
        places, _, a_vecs, _ = _place_rating_and_affect_profiles(rows, min_reviews=min_reviews, smoothing=float(alpha))
        out[float(alpha)] = evaluate_matrices(
            compute_jsd_matrix(a_vecs),
            _build_place_features(places, tax_nodes),
            feature_names=FEAT_NAMES,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    return out
