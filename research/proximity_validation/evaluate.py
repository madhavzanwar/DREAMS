"""Leave-place-out evaluation, weight learning, and nested variance decomposition."""

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import nnls
from scipy.spatial.distance import jensenshannon
from scipy.stats import rankdata

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dreams_app.core.extra.place_emotion_signature import (  # noqa: E402
    CHIME_DIMENSIONS,
    PlaceEmotionSignature,
    build_place_signature,
)
from research.proximity_validation.distances import (  # noqa: E402
    REPO_DEFAULT_WEIGHTS,
    pairwise_dimension_matrices,
    pairwise_matrix,
)
from research.proximity_validation.generate import (  # noqa: E402
    PlaceRecord,
    SyntheticDataset,
    SyntheticVisit,
)

MODEL_FEATURES: Tuple[str, ...] = (
    "geo",
    "category_tree",
    "semantic_name",
    "ling",
    "cult",
)


@dataclass(frozen=True)
class ModelMetrics:
    name: str
    spearman: float
    r2: Optional[float]
    ci_low: float
    ci_high: float
    p_value: Optional[float]
    null_mean: Optional[float]
    null_sd: Optional[float]


@dataclass(frozen=True)
class AblationResult:
    dropped_dimension: str
    spearman: float
    r2: float
    delta_spearman: float
    delta_r2: float


@dataclass(frozen=True)
class VarianceDecompositionResult:
    n_visits: int
    n_places: int
    n_types: int
    n_groups: int
    group_share: float
    type_within_group_share: float
    type_total_share: float
    place_within_type_share: float
    residual_share: float
    planted_group_share: float
    planted_category_share: float
    planted_place_share: float
    planted_residual_share: float


@dataclass(frozen=True)
class EvaluationResult:
    n_eligible_places: int
    n_pairs: int
    models: Dict[str, ModelMetrics]
    m4_weights: Dict[str, float]
    m5_weights: Dict[str, float]
    ablations: Dict[str, AblationResult]
    variance: VarianceDecompositionResult


def build_eligible_place_profiles(
    places: Sequence[PlaceRecord],
    visits: Sequence[SyntheticVisit],
    min_visits: int = 5,
) -> Tuple[List[PlaceRecord], Dict[str, PlaceEmotionSignature], np.ndarray]:
    """Build per-place CHIME mean signatures for places with >= min_visits visits."""
    by_place: Dict[str, List[Dict[str, float]]] = {}
    for visit in visits:
        by_place.setdefault(visit.place_id, []).append(visit.chime)
    eligible, sigs, vecs = [], {}, []
    for place in sorted(places, key=lambda p: p.id):
        pvisits = by_place.get(place.id, [])
        if len(pvisits) >= min_visits:
            sig = build_place_signature(place.id, pvisits)
            eligible.append(place)
            sigs[place.id] = sig
            vecs.append([sig.chime_vector[d] for d in CHIME_DIMENSIONS])
    return (
        eligible,
        sigs,
        (
            np.asarray(vecs, dtype=float)
            if vecs
            else np.zeros((0, len(CHIME_DIMENSIONS)))
        ),
    )


def emotional_distance(profile_a: Sequence[float], profile_b: Sequence[float]) -> float:
    """Jensen-Shannon distance (base 2) between two non-negative CHIME distributions."""
    va, vb = np.asarray(profile_a, dtype=float), np.asarray(profile_b, dtype=float)
    if va.shape != vb.shape or va.ndim != 1 or np.any(va < 0.0) or np.any(vb < 0.0):
        raise ValueError("Profiles must be 1D non-negative arrays of equal length")
    sa, sb = float(np.sum(va)), float(np.sum(vb))
    if sa <= 0.0 or sb <= 0.0:
        raise ValueError("Profiles must have positive mass")
    na, nb = va / sa, vb / sb
    if np.allclose(na, nb, atol=1e-15, rtol=0.0):
        return 0.0
    dist = float(jensenshannon(na, nb, base=2.0))
    return 0.0 if math.isnan(dist) else float(min(1.0, max(0.0, dist)))


def compute_jsd_matrix(profiles: np.ndarray) -> np.ndarray:
    """Compute symmetric N x N Jensen-Shannon distance matrix."""
    n = len(profiles)
    mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            mat[i, j] = mat[j, i] = emotional_distance(profiles[i], profiles[j])
    return mat


def _row_rank_stats(mat_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_const = np.ptp(mat_2d, axis=1) == 0.0
    ranks = rankdata(mat_2d, axis=1)
    centered = ranks - np.mean(ranks, axis=1, keepdims=True)
    norms = np.sqrt(np.sum(centered * centered, axis=1))
    return centered, norms, is_const | (norms <= 1e-15)


def _fold_spearman_from_stats(
    dx: np.ndarray,
    nx: np.ndarray,
    cx: np.ndarray,
    dy: np.ndarray,
    ny: np.ndarray,
    cy: np.ndarray,
) -> np.ndarray:
    corrs = np.where(cx | cy, 0.0, np.sum(dx * dy, axis=1) / np.maximum(nx * ny, 1e-15))
    return np.clip(corrs, -1.0, 1.0)


def mean_fold_spearman(pred_2d: np.ndarray, y_2d: np.ndarray) -> float:
    """Mean Spearman correlation across leave-place-out folds (rows = folds)."""
    return float(
        np.mean(
            _fold_spearman_from_stats(*_row_rank_stats(pred_2d), *_row_rank_stats(y_2d))
        )
    )


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute R^2 safely for small or constant targets."""
    if len(y_true) < 2:
        return 0.0
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return (
        0.0
        if ss_tot <= 1e-15
        else float(1.0 - float(np.sum((y_true - y_pred) ** 2)) / ss_tot)
    )


def iter_leave_place_out_splits(
    pair_i: np.ndarray, pair_j: np.ndarray, n_places: int
) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    """Yield (held_out_place_idx, train_mask, test_mask) with zero held-out place pairs in train."""
    for p_idx in range(n_places):
        test_mask = (pair_i == p_idx) | (pair_j == p_idx)
        yield p_idx, ~test_mask, test_mask


def _prepare_folds(
    x_mat: np.ndarray,
    splits: Sequence[Tuple[int, np.ndarray, np.ndarray]],
    ridge_alpha: float,
):
    eye = ridge_alpha * np.eye(x_mat.shape[1], dtype=float)
    folds = []
    for _, tr_mask, te_mask in splits:
        x_tr, x_te = x_mat[tr_mask], x_mat[te_mask]
        mean, std = np.mean(x_tr, axis=0), np.std(x_tr, axis=0)
        active = std > 1e-12
        s_std = np.where(active, std, 1.0)
        x_tr_s = np.where(active, (x_tr - mean) / s_std, 0.0)
        x_te_s = np.where(active, (x_te - mean) / s_std, 0.0)
        proj = np.linalg.solve(x_tr_s.T @ x_tr_s + eye, x_tr_s.T)
        folds.append((tr_mask, te_mask, x_tr_s, x_te_s, proj))
    return folds


def _predict_lpo(
    y: np.ndarray, folds, use_nnls: bool = False, include_intercept: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_rows, p_rows, coefs = [], [], []
    for tr_mask, te_mask, x_tr_s, x_te_s, proj in folds:
        y_tr = y[tr_mask]
        y_mean = float(np.mean(y_tr))
        coef = nnls(x_tr_s, y_tr - y_mean)[0] if use_nnls else (proj @ (y_tr - y_mean))
        y_rows.append(y[te_mask])
        pred = x_te_s @ coef
        p_rows.append((y_mean + pred) if include_intercept else pred)
        coefs.append(coef)
    return np.asarray(y_rows), np.asarray(p_rows), np.mean(coefs, axis=0)


def compute_variance_decomposition(
    dataset: SyntheticDataset,
) -> VarianceDecompositionResult:
    """Decompose visit CHIME variance into group, type|group, place|type, and residual."""
    if not dataset.visits:
        raise ValueError("dataset has no visits")
    y_all = np.asarray(
        [[v.chime[d] for d in CHIME_DIMENSIONS] for v in dataset.visits], dtype=float
    )
    gmean = np.mean(y_all, axis=0)
    ss_total = float(np.sum((y_all - gmean) ** 2))
    denom = ss_total if ss_total > 1e-15 else 1.0

    by_grp: Dict[str, List[int]] = {}
    by_typ: Dict[str, List[int]] = {}
    by_plc: Dict[str, List[int]] = {}
    t2g, p2t = {}, {}
    for idx, v in enumerate(dataset.visits):
        by_grp.setdefault(v.place_group, []).append(idx)
        by_typ.setdefault(v.place_type, []).append(idx)
        by_plc.setdefault(v.place_id, []).append(idx)
        t2g[v.place_type] = v.place_group
        p2t[v.place_id] = v.place_type

    gm = {k: np.mean(y_all[i], axis=0) for k, i in by_grp.items()}
    tm = {k: np.mean(y_all[i], axis=0) for k, i in by_typ.items()}
    pm = {k: np.mean(y_all[i], axis=0) for k, i in by_plc.items()}

    ss_g = float(sum(len(i) * np.sum((gm[k] - gmean) ** 2) for k, i in by_grp.items()))
    ss_t = float(
        sum(len(i) * np.sum((tm[k] - gm[t2g[k]]) ** 2) for k, i in by_typ.items())
    )
    ss_p = float(
        sum(len(i) * np.sum((pm[k] - tm[p2t[k]]) ** 2) for k, i in by_plc.items())
    )
    ss_r = float(sum(np.sum((y_all[i] - pm[k]) ** 2) for k, i in by_plc.items()))

    cfg = dataset.config
    planted_terms = np.array(
        [
            cfg.group_strength**2,
            cfg.category_strength**2,
            cfg.place_strength**2,
            cfg.user_strength**2 + cfg.noise_sd**2,
            cfg.geo_strength**2 + cfg.lang_strength**2 + cfg.cult_strength**2,
        ],
        dtype=float,
    )
    ptot = float(np.sum(planted_terms))
    ps = planted_terms / ptot if ptot > 0 else np.zeros(5)
    return VarianceDecompositionResult(
        len(dataset.visits),
        len(by_plc),
        len(by_typ),
        len(by_grp),
        ss_g / denom,
        ss_t / denom,
        (ss_g + ss_t) / denom,
        ss_p / denom,
        ss_r / denom,
        float(ps[0]),
        float(ps[1]),
        float(ps[2]),
        float(ps[3]),
    )


def evaluate_matrices(
    jsd_mat: np.ndarray,
    features: Mapping[str, np.ndarray],
    m3_vec: Optional[np.ndarray] = None,
    feature_names: Sequence[str] = MODEL_FEATURES,
    ridge_alpha: float = 1.0,
    n_permutations: int = 500,
    n_bootstrap: int = 200,
    seed: int = 42,
    include_m5: bool = True,
    permutation_include_m5: bool = True,
) -> Tuple[
    Dict[str, ModelMetrics],
    Dict[str, float],
    Dict[str, float],
    Dict[str, AblationResult],
]:
    """Run LPO CV, permutations, bootstrap CIs, and ablations on arbitrary pair matrices."""
    n_places = jsd_mat.shape[0]
    tri_i, tri_j = np.triu_indices(n_places, k=1)
    target = -jsd_mat[tri_i, tri_j]
    splits = list(iter_leave_place_out_splits(tri_i, tri_j, n_places))
    test_idx = np.asarray([np.flatnonzero(tm) for _, _, tm in splits], dtype=int)
    y_2d = target[test_idx]

    x_full = np.column_stack([features[d] for d in feature_names])
    folds = _prepare_folds(x_full, splits, ridge_alpha=ridge_alpha)

    fixed: Dict[str, np.ndarray] = {
        k: v
        for k, v in (
            ("M0", features.get("geo")),
            ("M1", features.get("category_tree")),
            ("M2", features.get("semantic_name")),
            ("M3", m3_vec),
        )
        if v is not None
    }
    fold_out: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[float]]] = {}
    fixed_stats = {}
    for name, vec in fixed.items():
        p2d = vec[test_idx]
        fold_out[name] = (y_2d, p2d, None)
        fixed_stats[name] = _row_rank_stats(p2d)

    yt4, yp4, m4_coefs = _predict_lpo(target, folds, use_nnls=False)
    fold_out["M4"] = (yt4, yp4, safe_r2(yt4.ravel(), yp4.ravel()))
    m5_weights: Dict[str, float] = {}
    if include_m5:
        yt5, yp5, m5_coefs = _predict_lpo(target, folds, use_nnls=True)
        fold_out["M5"] = (yt5, yp5, safe_r2(yt5.ravel(), yp5.ravel()))
        m5_weights = {d: float(w) for d, w in zip(feature_names, m5_coefs)}

    fold_corrs = {
        n: _fold_spearman_from_stats(*_row_rank_stats(yp), *_row_rank_stats(yt))
        for n, (yt, yp, _) in fold_out.items()
    }
    rng = np.random.default_rng(seed)

    nulls: Dict[str, List[float]] = {
        n: []
        for n in (
            *fixed_stats,
            "M4",
            *(("M5",) if include_m5 and permutation_include_m5 else ()),
        )
    }
    for _ in range(n_permutations):
        perm = rng.permutation(n_places)
        y_perm = -jsd_mat[np.ix_(perm, perm)][tri_i, tri_j]
        dy, ny, cy = _row_rank_stats(y_perm[test_idx])
        for n, st in fixed_stats.items():
            nulls[n].append(float(np.mean(_fold_spearman_from_stats(*st, dy, ny, cy))))
        _, p4, _ = _predict_lpo(y_perm, folds, use_nnls=False)
        nulls["M4"].append(
            float(np.mean(_fold_spearman_from_stats(*_row_rank_stats(p4), dy, ny, cy)))
        )
        if "M5" in nulls:
            _, p5, _ = _predict_lpo(y_perm, folds, use_nnls=True)
            nulls["M5"].append(
                float(
                    np.mean(_fold_spearman_from_stats(*_row_rank_stats(p5), dy, ny, cy))
                )
            )

    boot_idx = rng.integers(0, n_places, size=(n_bootstrap, n_places))
    models: Dict[str, ModelMetrics] = {}
    for n, (_, _, r2_v) in fold_out.items():
        rho = float(np.mean(fold_corrs[n]))
        b_means = np.mean(fold_corrs[n][boot_idx], axis=1)
        n_arr = np.asarray(nulls[n], dtype=float) if n in nulls else None
        models[n] = ModelMetrics(
            n,
            rho,
            r2_v,
            float(np.percentile(b_means, 2.5)),
            float(np.percentile(b_means, 97.5)),
            (
                None
                if n_arr is None
                else float((1 + np.sum(n_arr >= rho)) / (len(n_arr) + 1))
            ),
            None if n_arr is None else float(np.mean(n_arr)),
            None if n_arr is None else float(np.std(n_arr)),
        )

    m4_sp, m4_r2 = models["M4"].spearman, models["M4"].r2 or 0.0
    ablations: Dict[str, AblationResult] = {}
    for drop_i, drop_d in enumerate(feature_names):
        if x_full.shape[1] <= 1:
            break
        keep = [i for i in range(len(feature_names)) if i != drop_i]
        sub_folds = _prepare_folds(x_full[:, keep], splits, ridge_alpha=ridge_alpha)
        yt_s, yp_s, _ = _predict_lpo(target, sub_folds, use_nnls=False)
        sp_s, r2_s = mean_fold_spearman(yp_s, yt_s), safe_r2(yt_s.ravel(), yp_s.ravel())
        ablations[drop_d] = AblationResult(
            drop_d, sp_s, r2_s, sp_s - m4_sp, r2_s - m4_r2
        )

    return (
        models,
        {d: float(w) for d, w in zip(feature_names, m4_coefs)},
        m5_weights,
        ablations,
    )


def evaluate_dataset(
    dataset: SyntheticDataset,
    min_visits: int = 5,
    ridge_alpha: float = 1.0,
    n_permutations: int = 500,
    n_bootstrap: int = 200,
    semantic_backend: str = "auto",
    seed: int = 42,
    include_m5: bool = True,
    permutation_include_m5: bool = True,
) -> EvaluationResult:
    """Run LPO CV, ablations, permutation tests, and nested ANOVA on SyntheticDataset."""
    eligible, _, profiles = build_eligible_place_profiles(
        dataset.places, dataset.visits, min_visits=min_visits
    )
    if len(eligible) < 4:
        raise ValueError(
            f"Need at least 4 places with >= {min_visits} visits, got {len(eligible)}"
        )
    tri_i, tri_j = np.triu_indices(len(eligible), k=1)
    dim_mats = pairwise_dimension_matrices(
        eligible, dimensions=MODEL_FEATURES, semantic_backend=semantic_backend
    )
    m3_mat = pairwise_matrix(
        eligible,
        dimension="composite",
        weights=REPO_DEFAULT_WEIGHTS,
        semantic_backend=semantic_backend,
    )
    models, m4_w, m5_w, abl = evaluate_matrices(
        compute_jsd_matrix(profiles),
        {d: dim_mats[d][tri_i, tri_j] for d in MODEL_FEATURES},
        m3_vec=m3_mat[tri_i, tri_j],
        ridge_alpha=ridge_alpha,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed,
        include_m5=include_m5,
        permutation_include_m5=permutation_include_m5,
    )
    return EvaluationResult(
        len(eligible),
        len(tri_i),
        models,
        m4_w,
        m5_w,
        abl,
        compute_variance_decomposition(dataset),
    )


def _vec_spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(
        _fold_spearman_from_stats(
            *_row_rank_stats(a.reshape(1, -1)), *_row_rank_stats(b.reshape(1, -1))
        )[0]
    )


def iter_leave_both_places_out_subset(
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    max_pairs: int = 300,
    seed: int = 42,
) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    """Yield (pair_idx, train_mask, test_mask) excluding both endpoints from training."""
    n_pairs = len(pair_i)
    if n_pairs <= max_pairs:
        chosen = np.arange(n_pairs, dtype=int)
    else:
        chosen = np.sort(
            np.random.default_rng(seed).choice(n_pairs, size=max_pairs, replace=False)
        )
    for idx in chosen:
        pi, pj = int(pair_i[idx]), int(pair_j[idx])
        train_mask = (pair_i != pi) & (pair_j != pi) & (pair_i != pj) & (pair_j != pj)
        test_mask = np.zeros(n_pairs, dtype=bool)
        test_mask[idx] = True
        yield int(idx), train_mask, test_mask


def _pair_bootstrap_ci(
    pred: np.ndarray, y: np.ndarray, n_bootstrap: int = 200, seed: int = 42
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_bootstrap, len(y)))
    rhos = _fold_spearman_from_stats(
        *_row_rank_stats(pred[idx]), *_row_rank_stats(y[idx])
    )
    return float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))


def evaluate_leave_both_places_out(
    jsd_mat: np.ndarray,
    features: Mapping[str, np.ndarray],
    feature_names: Sequence[str] = MODEL_FEATURES,
    ridge_alpha: float = 1.0,
    max_pairs: int = 300,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> Dict[str, object]:
    """Evaluate fixed and learned models under leave-both-places-out CV without fold-intercept bias."""
    n_places = jsd_mat.shape[0]
    tri_i, tri_j = np.triu_indices(n_places, k=1)
    target = -jsd_mat[tri_i, tri_j]
    splits = list(
        iter_leave_both_places_out_subset(tri_i, tri_j, max_pairs=max_pairs, seed=seed)
    )
    eval_idx = np.asarray([idx for idx, _, _ in splits], dtype=int)
    y_eval = target[eval_idx]

    x_full = np.column_stack([features[d] for d in feature_names])
    folds = _prepare_folds(x_full, splits, ridge_alpha=ridge_alpha)

    out: Dict[str, Dict[str, float]] = {}
    for mname, key in (("M0", "geo"), ("M1", "category_tree"), ("M2", "semantic_name")):
        if key in features:
            pred = features[key][eval_idx]
            lo, hi = _pair_bootstrap_ci(
                pred, y_eval, n_bootstrap=n_bootstrap, seed=seed
            )
            out[mname] = {
                "spearman": _vec_spearman(pred, y_eval),
                "ci_low": lo,
                "ci_high": hi,
            }

    yt4, yp4, _ = _predict_lpo(target, folds, use_nnls=False, include_intercept=False)
    lo4, hi4 = _pair_bootstrap_ci(
        yp4.ravel(), yt4.ravel(), n_bootstrap=n_bootstrap, seed=seed
    )
    out["M4"] = {
        "spearman": _vec_spearman(yp4.ravel(), yt4.ravel()),
        "ci_low": lo4,
        "ci_high": hi4,
    }
    yt5, yp5, _ = _predict_lpo(target, folds, use_nnls=True, include_intercept=False)
    lo5, hi5 = _pair_bootstrap_ci(
        yp5.ravel(), yt5.ravel(), n_bootstrap=n_bootstrap, seed=seed
    )
    out["M5"] = {
        "spearman": _vec_spearman(yp5.ravel(), yt5.ravel()),
        "ci_low": lo5,
        "ci_high": hi5,
    }
    return {"n_eval_pairs": len(eval_idx), "models": out}
