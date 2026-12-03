"""Chronological time-and-ordering check: elapsed-time slopes and past-to-future prediction."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from research.proximity_validation.evaluate import emotional_distance
from research.proximity_validation.partial_pooling import _bootstrap_mean_ci, _normalize
from research.proximity_validation.real_data_check import (
    PURE_AFFECT_LEXICON,
    build_real_taxonomy,
    load_reviews_csv,
)


def index_vs_elapsed_days_slope(
    values: Sequence[float], timestamps: Sequence[datetime]
) -> Tuple[float, float]:
    """Compare visit-index OLS slope (per visit) vs elapsed-time OLS slope (per 30 days)."""
    n = len(values)
    if n < 2:
        return 0.0, 0.0
    y = np.asarray(values, dtype=float)
    x_idx = np.arange(n, dtype=float)
    t0 = timestamps[0]
    x_30d = np.array(
        [(ts - t0).total_seconds() / (86400.0 * 30.0) for ts in timestamps]
    )

    def _ols(x: np.ndarray) -> float:
        dx = x - np.mean(x)
        denom = float(np.sum(dx * dx))
        return float(np.sum(dx * (y - np.mean(y))) / denom) if denom > 1e-12 else 0.0

    return _ols(x_idx), _ols(x_30d)


def _parse_iso(raw: str) -> Optional[datetime]:
    s = (raw or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return (
            dt.astimezone(timezone.utc)
            if dt.tzinfo
            else dt.replace(tzinfo=timezone.utc)
        )
    except ValueError:
        return None


def extract_dated_place_visits(
    rows: Sequence[Dict[str, str]], min_reviews: int = 20
) -> Tuple[Dict[str, List[Tuple[datetime, np.ndarray, np.ndarray]]], Dict[str, str]]:
    """Extract chronologically sorted (timestamp, rating_oh, affect_hits) per place."""
    tax = build_real_taxonomy("three_group")
    by_place: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        name = (row.get("Location_Name") or "").strip()
        if name:
            by_place[name].append(row)

    out: Dict[str, List[Tuple[datetime, np.ndarray, np.ndarray]]] = {}
    ptypes: Dict[str, str] = {}
    for pname in sorted(by_place):
        prs = by_place[pname]
        ptype = Counter(
            (r.get("Location_Type") or "").strip() for r in prs
        ).most_common(1)[0][0]
        if len(prs) < min_reviews or ptype.lower() not in tax:
            continue
        dated = []
        for r in prs:
            ts = _parse_iso(r.get("Published_Date", ""))
            star = int(r["Rating"]) if (r.get("Rating") or "").isdigit() else 0
            if ts is None or not (1 <= star <= 5):
                continue
            r_oh = np.zeros(5, dtype=float)
            r_oh[star - 1] = 1.0
            toks = [
                t.strip(".,!?;:\"'()-")
                for t in ((r.get("Title") or "") + " " + (r.get("Text") or ""))
                .lower()
                .split()
            ]
            a_vec = np.array(
                [
                    sum(1 for t in toks if t in kws)
                    for kws in PURE_AFFECT_LEXICON.values()
                ],
                dtype=float,
            )
            dated.append((ts, r_oh, a_vec))
        if len(dated) >= min_reviews:
            dated.sort(key=lambda item: item[0])
            out[pname] = dated
            ptypes[pname] = ptype
    return out, ptypes


def evaluate_chronological_pooling(
    dated_by_place: Dict[str, List[Tuple[datetime, np.ndarray, np.ndarray]]],
    place_types: Dict[str, str],
    target_idx: int = 1,
    smoothing: float = 0.05,
    pool_m: float = 10.0,
    half_life_days: float = 180.0,
) -> List[Dict[str, object]]:
    """Split each place chronologically (earliest 50% -> latest 50%) and compare predictors."""
    pids = sorted(dated_by_place)
    obs_unif, obs_rec, test_vecs, weights = {}, {}, {}, {}
    for pid in pids:
        items = dated_by_place[pid]
        half = len(items) // 2
        past, future = items[:half], items[half:]
        t_ref = past[-1][0]
        rec_w = np.array(
            [
                np.exp(-((t_ref - it[0]).total_seconds() / 86400.0) / half_life_days)
                for it in past
            ],
            dtype=float,
        )
        rec_w = rec_w * (len(past) / max(float(np.sum(rec_w)), 1e-12))
        past_m = np.asarray([it[target_idx] for it in past], dtype=float)
        fut_m = np.asarray([it[target_idx] for it in future], dtype=float)
        obs_unif[pid] = _normalize(np.sum(past_m, axis=0), smoothing)
        obs_rec[pid] = _normalize(np.sum(past_m * rec_w[:, None], axis=0), smoothing)
        test_vecs[pid] = _normalize(np.sum(fut_m, axis=0), smoothing)
        weights[pid] = len(past)

    by_type: Dict[str, List[str]] = defaultdict(list)
    for pid in pids:
        by_type[place_types[pid]].append(pid)

    scores: Dict[str, List[float]] = defaultdict(list)
    for pid in pids:
        same_t = [q for q in by_type[place_types[pid]] if q != pid]
        pool = same_t if same_t else [q for q in pids if q != pid]
        y_typ = _normalize(np.mean([obs_unif[q] for q in pool], axis=0), 0.0)
        y_te, n_k = test_vecs[pid], weights[pid]
        lam = n_k / (n_k + pool_m)
        preds = {
            "type_only": y_typ,
            "place_only": obs_unif[pid],
            "place_recency": obs_rec[pid],
            f"pooled_m{int(pool_m)}": _normalize(
                lam * obs_unif[pid] + (1.0 - lam) * y_typ, 0.0
            ),
            f"pooled_m{int(pool_m)}_recency": _normalize(
                lam * obs_rec[pid] + (1.0 - lam) * y_typ, 0.0
            ),
        }
        for name, pr in preds.items():
            scores[name].append(emotional_distance(pr, y_te))

    type_arr = np.asarray(scores["type_only"])
    out = []
    for name, vals in scores.items():
        arr = np.asarray(vals)
        diffs = type_arr - arr
        lo, hi = (
            (0.0, 0.0)
            if name == "type_only"
            else _bootstrap_mean_ci(diffs, n_bootstrap=300, seed=42)
        )
        out.append(
            {
                "n_places": len(pids),
                "model": name,
                "future_jsd": float(np.mean(arr)),
                "delta_vs_type": float(np.mean(diffs)),
                "ci_low": lo,
                "ci_high": hi,
                "win_rate": float(np.mean(diffs > 0.0)) if name != "type_only" else 0.5,
            }
        )
    return out


def format_temporal_markdown(
    rating_rows: Sequence[Dict[str, object]],
    affect_rows: Sequence[Dict[str, object]],
) -> str:
    """Format chronological past->future split evaluation markdown."""
    lines = [
        "# Time-and-Ordering Experiment (Chronological Split, Zenodo 10073091)",
        "",
        "Earliest 50% of reviews by `Published_Date` predict latest 50% of reviews at the same destination.",
        f"Places: `{rating_rows[0]['n_places']}`, recency half-life `180` days.",
        "",
    ]
    for title, rlist in (
        ("Ratings (1-5 JSD)", rating_rows),
        ("Affect (5-bucket JSD)", affect_rows),
    ):
        lines.extend(
            [
                f"## {title}",
                "",
                "| Model | Future JSD | ΔJSD vs `type_only` (95% CI) | Win rate |",
                "|---|---:|---|---:|",
            ]
        )
        for r in rlist:
            lines.append(
                f"| `{r['model']}` | {r['future_jsd']:.4f} | "
                f"{r['delta_vs_type']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | "
                f"{100 * r['win_rate']:.1f}% |"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    dated, ptypes = extract_dated_place_visits(load_reviews_csv())
    r_res = evaluate_chronological_pooling(dated, ptypes, target_idx=1)
    a_res = evaluate_chronological_pooling(dated, ptypes, target_idx=2)
    md = format_temporal_markdown(r_res, a_res)
    out = Path(__file__).resolve().parents[1] / "results" / "temporal_order.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8", newline="\n")
    print(md, end="")
