"""Within-place partial pooling benchmark: place_id vs. place_type on held-out visits."""

from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from research.proximity_validation.evaluate import emotional_distance
from research.proximity_validation.generate import GeneratorConfig, generate_dataset
from research.proximity_validation.real_data_check import (
    PURE_AFFECT_LEXICON,
    build_real_taxonomy,
    load_reviews_csv,
)


def _normalize(vec: np.ndarray, smoothing: float) -> np.ndarray:
    shifted = np.asarray(vec, dtype=float) + smoothing
    tot = float(np.sum(shifted))
    return shifted / tot if tot > 0 else np.full(len(shifted), 1.0 / len(shifted))


def _bootstrap_mean_ci(
    diffs: np.ndarray, n_bootstrap: int = 300, seed: int = 42
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_bootstrap, len(diffs)))
    means = np.mean(diffs[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _split_place_observations(
    obs_by_place: Dict[str, np.ndarray],
    place_types: Dict[str, str],
    rng: np.random.Generator,
    n_obs: Optional[int],
    smoothing: float,
):
    obs_vecs, full_obs_vecs, test_vecs, weights = {}, {}, {}, {}
    for pid in sorted(obs_by_place):
        mat = obs_by_place[pid]
        perm = rng.permutation(len(mat))
        half = len(mat) // 2
        tr_idx = perm[:half]
        te_idx = perm[half:]
        chosen = tr_idx if (n_obs is None or len(tr_idx) <= n_obs) else tr_idx[:n_obs]
        obs_vecs[pid] = _normalize(np.sum(mat[chosen], axis=0), smoothing)
        full_obs_vecs[pid] = _normalize(np.sum(mat[tr_idx], axis=0), smoothing)
        test_vecs[pid] = _normalize(np.sum(mat[te_idx], axis=0), smoothing)
        weights[pid] = len(chosen)

    by_type: Dict[str, List[str]] = defaultdict(list)
    for pid in obs_vecs:
        by_type[place_types[pid]].append(pid)

    type_loo: Dict[str, np.ndarray] = {}
    all_pids = list(obs_vecs)
    for pid in all_pids:
        same_type = [q for q in by_type[place_types[pid]] if q != pid]
        pool = same_type if same_type else [q for q in all_pids if q != pid]
        type_loo[pid] = _normalize(
            np.mean([full_obs_vecs[q] for q in pool], axis=0), 0.0
        )
    return obs_vecs, test_vecs, type_loo, weights


def evaluate_partial_pooling(
    obs_by_place: Dict[str, np.ndarray],
    place_types: Dict[str, str],
    n_obs_grid: Sequence[Optional[int]] = (1, 2, 5, 10, None),
    m_values: Sequence[float] = (2.0, 5.0, 10.0),
    smoothing: float = 0.0,
    min_visits_per_place: int = 10,
    n_splits: int = 10,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Compare type_only, place_only, and partial pooling on held-out visit JSD."""
    eligible = {
        p: np.asarray(m, dtype=float)
        for p, m in obs_by_place.items()
        if len(m) >= min_visits_per_place
    }
    pids = sorted(eligible)
    if len(pids) < 4:
        raise ValueError(
            f"Need at least 4 places with >= {min_visits_per_place} visits"
        )

    rows: List[Dict[str, object]] = []
    for n_obs in n_obs_grid:
        per_place: Dict[str, Dict[str, List[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for sp in range(n_splits):
            rng = np.random.default_rng(seed + sp)
            obs_v, te_v, typ_v, w_map = _split_place_observations(
                eligible, place_types, rng, n_obs, smoothing
            )
            for pid in pids:
                y_te, y_obs, y_typ, n_k = te_v[pid], obs_v[pid], typ_v[pid], w_map[pid]
                per_place[pid]["type_only"].append(emotional_distance(y_typ, y_te))
                per_place[pid]["place_only"].append(emotional_distance(y_obs, y_te))
                for m in m_values:
                    lam = n_k / (n_k + m)
                    pred = _normalize(lam * y_obs + (1.0 - lam) * y_typ, 0.0)
                    per_place[pid][f"pooled_m{int(m)}"].append(
                        emotional_distance(pred, y_te)
                    )

        type_arr = np.array([np.mean(per_place[p]["type_only"]) for p in pids])
        for mname in (
            "type_only",
            "place_only",
            *[f"pooled_m{int(m)}" for m in m_values],
        ):
            arr = np.array([np.mean(per_place[p][mname]) for p in pids])
            diffs = type_arr - arr
            ci_lo, ci_hi = (
                (0.0, 0.0)
                if mname == "type_only"
                else _bootstrap_mean_ci(diffs, n_bootstrap=n_bootstrap, seed=seed)
            )
            rows.append(
                {
                    "n_obs": "half" if n_obs is None else int(n_obs),
                    "n_places": len(pids),
                    "model": mname,
                    "mean_jsd": float(np.mean(arr)),
                    "delta_vs_type": float(np.mean(diffs)),
                    "ci_low": ci_lo,
                    "ci_high": ci_hi,
                    "win_rate": (
                        float(np.mean(diffs > 0.0)) if mname != "type_only" else 0.5
                    ),
                }
            )
    return rows


def run_synthetic_partial_pooling(seed: int = 42) -> Dict[str, List[Dict[str, object]]]:
    """Run within-place partial pooling across place_strength regimes."""
    out: Dict[str, List[Dict[str, object]]] = {}
    for ps in (0.0, 0.4, 1.0):
        cfg = GeneratorConfig(
            n_places=60,
            n_users=120,
            mean_visits_per_user=16.0,
            category_strength=0.8,
            group_strength=0.5,
            place_strength=ps,
        )
        ds = generate_dataset(cfg, seed=seed)
        obs: Dict[str, List[List[float]]] = defaultdict(list)
        ptypes = {p.id: p.type for p in ds.places}
        for v in ds.visits:
            obs[v.place_id].append(list(v.chime.values()))
        out[f"place_strength={ps:.1f}"] = evaluate_partial_pooling(
            {k: np.asarray(val) for k, val in obs.items()},
            ptypes,
            n_obs_grid=(1, 2, 5, 10, None),
            smoothing=0.0,
            min_visits_per_place=20,
            seed=seed,
        )
    return out


def extract_real_visit_matrices(
    rows: Sequence[Dict[str, str]], min_reviews: int = 20
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, str]]:
    """Build per-place visit matrices for star ratings and custom affect hits."""
    tax = build_real_taxonomy("three_group")
    by_place: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        name = (row.get("Location_Name") or "").strip()
        if name:
            by_place[name].append(row)

    rating_mats, affect_mats, ptypes = {}, {}, {}
    for pname in sorted(by_place):
        prs = by_place[pname]
        ptype = Counter(
            (r.get("Location_Type") or "").strip() for r in prs
        ).most_common(1)[0][0]
        if len(prs) < min_reviews or ptype.lower() not in tax:
            continue
        r_list, a_list = [], []
        for r in prs:
            star = int(r["Rating"]) if (r.get("Rating") or "").isdigit() else 0
            if not (1 <= star <= 5):
                continue
            r_oh = np.zeros(5, dtype=float)
            r_oh[star - 1] = 1.0
            r_list.append(r_oh)
            toks = [
                t.strip(".,!?;:\"'()-")
                for t in ((r.get("Title") or "") + " " + (r.get("Text") or ""))
                .lower()
                .split()
            ]
            a_list.append(
                [
                    sum(1 for t in toks if t in kws)
                    for kws in PURE_AFFECT_LEXICON.values()
                ]
            )
        if len(r_list) >= min_reviews:
            rating_mats[pname] = np.asarray(r_list, dtype=float)
            affect_mats[pname] = np.asarray(a_list, dtype=float)
            ptypes[pname] = ptype
    return rating_mats, affect_mats, ptypes


def run_real_partial_pooling(
    rows: Optional[Sequence[Dict[str, str]]] = None, seed: int = 42
) -> Dict[str, List[Dict[str, object]]]:
    """Run within-place partial pooling on Zenodo 10073091 ratings and affect."""
    csv_rows = load_reviews_csv() if rows is None else rows
    r_mats, a_mats, ptypes = extract_real_visit_matrices(csv_rows, min_reviews=20)
    return {
        "Ratings (1-5 JSD)": evaluate_partial_pooling(
            r_mats, ptypes, smoothing=0.05, min_visits_per_place=20, seed=seed
        ),
        "Affect (5-bucket JSD)": evaluate_partial_pooling(
            a_mats, ptypes, smoothing=0.05, min_visits_per_place=20, seed=seed
        ),
    }


def format_partial_pooling_markdown(
    synth: Dict[str, List[Dict[str, object]]],
    real: Dict[str, List[Dict[str, object]]],
) -> str:
    """Format synthetic and real partial-pooling results cleanly."""
    lines = [
        "# Partial Pooling Experiment: `place_id` vs. `place_type`",
        "",
        "Compares held-out within-place JSD (lower is better; positive `ΔJSD` beats `type_only`).",
        "All predictors use only observed training visits (type averages leave out the target place).",
        "",
    ]
    for title, data in (
        ("Synthetic Sanity Check", synth),
        ("Zenodo 10073091 Proxy", real),
    ):
        lines.extend([f"## {title}", ""])
        for regime, rlist in data.items():
            lines.extend(
                [
                    f"### {regime} (`n_places={rlist[0]['n_places']}`)",
                    "",
                    "| `n_obs` | Model | Held-out JSD | ΔJSD vs `type_only` (95% CI) | Win rate |",
                    "|---:|---|---:|---|---:|",
                ]
            )
            for row in rlist:
                lines.append(
                    f"| `{row['n_obs']}` | `{row['model']}` | {row['mean_jsd']:.4f} | "
                    f"{row['delta_vs_type']:+.4f} [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] | "
                    f"{100 * row['win_rate']:.1f}% |"
                )
            lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    md = format_partial_pooling_markdown(
        run_synthetic_partial_pooling(), run_real_partial_pooling()
    )
    out_path = Path(__file__).resolve().parents[1] / "results" / "partial_pooling.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8", newline="\n")
    print(md, end="")
