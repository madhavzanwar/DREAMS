"""Independent real-data evaluation on Zenodo 10073091 (CC-BY-4.0, Sri Lanka Destinations)."""

from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import re
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.request

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from research.proximity_validation.distances import (  # noqa: E402
    category_tree_similarity,
    pairwise_matrix,
)
from research.proximity_validation.evaluate import (  # noqa: E402
    compute_jsd_matrix,
    evaluate_leave_both_places_out,
    evaluate_matrices,
)
from research.proximity_validation.generate import TaxonomyNode  # noqa: E402

ZENODO_CSV_URL = "https://zenodo.org/api/records/10073091/files/Reviews.csv/content"
EXPECTED_REVIEWS_MD5 = "da9f4fedb69e063194d0b6bf450be5d4"
DEFAULT_CACHE_PATH = (
    Path(tempfile.gettempdir()) / "sri_lanka_reviews_zenodo_10073091.csv"
)
DEFAULT_OUT_PATH = _REPO_ROOT / "research" / "results" / "real_data_summary.md"
DEFAULT_PROFILE_PATH = _REPO_ROOT / "research" / "results" / "real_data_profile.md"

REAL_TAXONOMY_GROUPS: Dict[str, Tuple[str, ...]] = {
    "heritage_religious": ("Religious Sites", "Historic Sites", "Museums"),
    "water_nature": ("Beaches", "Waterfalls", "Bodies of Water"),
    "land_nature": (
        "Gardens",
        "National Parks",
        "Nature & Wildlife Areas",
        "Zoological Gardens",
        "Farms",
    ),
}

# Alternative 4-group taxonomy separating managed attractions (gardens/zoos/farms)
# from wild natural areas (national parks/wildlife areas).
FOUR_GROUP_TAXONOMY: Dict[str, Tuple[str, ...]] = {
    "heritage_culture": ("Religious Sites", "Historic Sites", "Museums"),
    "water": ("Beaches", "Waterfalls", "Bodies of Water"),
    "wild_nature": ("National Parks", "Nature & Wildlife Areas"),
    "managed_attractions": ("Gardens", "Zoological Gardens", "Farms"),
}
TAXONOMY_NAMES: Tuple[str, ...] = ("three_group", "flat", "four_group")

# Custom 57-word English affect keyword lexicon authored for this prototype (MIT, same as repo).
# Not an external validated psychometric lexicon; explicitly excludes taxonomy and venue nouns.
PURE_AFFECT_LEXICON: Dict[str, Tuple[str, ...]] = {
    "calm_peace": (
        "peace",
        "peaceful",
        "calm",
        "serene",
        "quiet",
        "relax",
        "relaxing",
        "tranquil",
        "soothing",
    ),
    "joy_delight": (
        "happy",
        "joy",
        "love",
        "loved",
        "wonderful",
        "amazing",
        "awesome",
        "fantastic",
        "enjoy",
        "enjoyed",
        "delightful",
        "pleased",
    ),
    "awe_inspiration": (
        "awe",
        "inspiring",
        "inspired",
        "moving",
        "touched",
        "humble",
        "humbling",
        "majestic",
        "magical",
        "blessed",
    ),
    "warmth_belonging": (
        "friendly",
        "warm",
        "kind",
        "welcoming",
        "welcome",
        "helpful",
        "hospitable",
        "sharing",
        "together",
    ),
    "discomfort_distress": (
        "crowded",
        "dirty",
        "disappointing",
        "disappointed",
        "bad",
        "boring",
        "noisy",
        "rude",
        "terrible",
        "awful",
        "sad",
        "uncomfortable",
        "annoying",
        "waste",
    ),
}

VENUE_STOP_NOUNS: Tuple[str, ...] = (
    "religious",
    "historic",
    "heritage",
    "museum",
    "museums",
    "beach",
    "beaches",
    "waterfall",
    "waterfalls",
    "water",
    "garden",
    "gardens",
    "park",
    "parks",
    "nature",
    "wildlife",
    "zoo",
    "zoological",
    "farm",
    "farms",
    "temple",
    "church",
    "mosque",
    "site",
    "sites",
    "lake",
    "river",
    "falls",
)


def forbidden_venue_words() -> set:
    """Return lowercase taxonomy and venue nouns excluded from affect lexicon and stripped names."""
    forbidden = set(VENUE_STOP_NOUNS)
    for groups in (REAL_TAXONOMY_GROUPS, FOUR_GROUP_TAXONOMY):
        for grp, leaves in groups.items():
            forbidden.update(w.strip().lower() for w in grp.replace("_", " ").split())
            for leaf in leaves:
                forbidden.update(w.strip().lower() for w in leaf.lower().split())
    return forbidden


def strip_venue_nouns_from_name(name: str) -> str:
    """Remove taxonomy and venue nouns from a place name; return fallback if empty."""
    forbidden = forbidden_venue_words()
    kept = [
        tok
        for tok in re.split(r"[^A-Za-z0-9']+", name)
        if tok and tok.lower() not in forbidden
    ]
    return " ".join(kept) if kept else "unknown_place"


def validate_lexicon_excludes_venue_nouns(
    lexicon: Dict[str, Tuple[str, ...]] = PURE_AFFECT_LEXICON,
) -> None:
    """Ensure affect lexicon contains no taxonomy or venue nouns."""
    words = {w.lower() for bucket in lexicon.values() for w in bucket}
    overlap = sorted(words & forbidden_venue_words())
    if overlap:
        raise ValueError(f"Affect lexicon overlaps venue/taxonomy nouns: {overlap}")


validate_lexicon_excludes_venue_nouns()


def build_real_taxonomy(variant: str = "three_group") -> Dict[str, TaxonomyNode]:
    """Build taxonomy mapping ('three_group', 'flat', or 'four_group') over the 11 Location_Type values."""
    if variant == "flat":
        leaves = tuple(leaf for grp in REAL_TAXONOMY_GROUPS.values() for leaf in grp)
        nodes = {"root": TaxonomyNode("root", None, 0, leaves)}
        for leaf in leaves:
            nodes[leaf.lower()] = TaxonomyNode(leaf.lower(), "root", 1, ())
        return nodes
    groups = (
        REAL_TAXONOMY_GROUPS
        if variant == "three_group"
        else FOUR_GROUP_TAXONOMY if variant == "four_group" else None
    )
    if groups is None:
        raise ValueError(
            f"Unknown taxonomy variant {variant!r}; expected one of {TAXONOMY_NAMES}"
        )
    nodes = {"root": TaxonomyNode("root", None, 0, tuple(groups))}
    for grp, leaves in groups.items():
        nodes[grp] = TaxonomyNode(grp, "root", 1, leaves)
        for leaf in leaves:
            nodes[leaf.lower()] = TaxonomyNode(leaf.lower(), grp, 2, ())
    return nodes


REAL_TAXONOMY_NODES = build_real_taxonomy("three_group")


def verify_file_md5(path: Path, expected_md5: str = EXPECTED_REVIEWS_MD5) -> str:
    """Compute MD5 of path; delete file and raise ValueError if it mismatches."""
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if digest.lower() != expected_md5.lower():
        path.unlink(missing_ok=True)
        raise ValueError(
            f"MD5 mismatch for {path.name}: expected {expected_md5}, got {digest}"
        )
    return digest


def load_reviews_csv(
    csv_path: Path = DEFAULT_CACHE_PATH,
    expected_md5: Optional[str] = EXPECTED_REVIEWS_MD5,
) -> List[Dict[str, str]]:
    """Load Reviews.csv from cache or Zenodo, verifying MD5 integrity."""
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(
            ZENODO_CSV_URL, headers={"User-Agent": "dreams-research-check"}
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            csv_path.write_bytes(resp.read())
    if expected_md5 is not None:
        verify_file_md5(csv_path, expected_md5=expected_md5)
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        return list(csv.DictReader(handle))


def profile_reviews_csv(rows: Sequence[Dict[str, str]]) -> Dict[str, object]:
    """Measure columns, counts, ratings, review lengths, and coordinate presence."""
    if not rows:
        raise ValueError("rows must be non-empty")
    columns = list(rows[0].keys())
    coord_cols = [
        c
        for c in columns
        if any(tok in c.lower() for tok in ("lat", "lon", "lng", "coord", "distance"))
    ]
    dests = {
        (r.get("Location_Name") or "").strip()
        for r in rows
        if (r.get("Location_Name") or "").strip()
    }
    loc_types = Counter((r.get("Location_Type") or "").strip() for r in rows)
    ratings = Counter((r.get("Rating") or "").strip() for r in rows)
    lengths = np.array(
        [
            len(((r.get("Title") or "") + " " + (r.get("Text") or "")).split())
            for r in rows
        ],
        dtype=float,
    )
    return {
        "columns": columns,
        "n_rows": len(rows),
        "n_destinations": len(dests),
        "location_types": dict(loc_types.most_common()),
        "ratings": dict(sorted(ratings.items())),
        "review_length_words": {
            "min": int(np.min(lengths)),
            "median": float(np.median(lengths)),
            "mean": float(np.mean(lengths)),
            "max": int(np.max(lengths)),
        },
        "coordinate_columns": coord_cols,
        "has_coordinates": bool(coord_cols),
    }


def format_profile_markdown(profile: Dict[str, object]) -> str:
    """Format measured CSV profile into research/results/real_data_profile.md."""
    rl = profile["review_length_words"]
    coord_note = (
        f"Present ({profile['coordinate_columns']}); Haversine distance used."
        if profile["has_coordinates"]
        else "None found (`has_coordinates=False`). Geography uses binary `same_city`/`same_province` flags "
        "and is not comparable to the synthetic Haversine distance dimension."
    )
    lines = [
        "# Measured Profile of `Reviews.csv` (Zenodo 10073091)",
        "",
        "Measured directly from the local MD5-verified `Reviews.csv` file (`da9f4fedb69e063194d0b6bf450be5d4`).",
        "",
        f"- **Columns ({len(profile['columns'])}):** `{', '.join(profile['columns'])}`",
        f"- **Rows:** `{profile['n_rows']}`",
        f"- **Distinct destinations (`Location_Name`):** `{profile['n_destinations']}`",
        f"- **Coordinates / distance columns:** {coord_note}",
        (
            f"- **Review length (`Title + Text` words):** min `{rl['min']}`, median `{rl['median']:.1f}`, "
            f"mean `{rl['mean']:.1f}`, max `{rl['max']}`"
        ),
        "",
        "## `Location_Type` Counts",
        "",
        "| `Location_Type` | Rows |",
        "|---|---:|",
        *(f"| `{k}` | {v} |" for k, v in profile["location_types"].items()),
        "",
        "## `Rating` Distribution",
        "",
        "| `Rating` | Rows |",
        "|---|---:|",
        *(f"| `{k}` | {v} |" for k, v in profile["ratings"].items()),
    ]
    return "\n".join(lines) + "\n"


def _compute_rating_variance(
    all_ratings: Sequence[Tuple[str, str, np.ndarray]],
) -> Dict[str, float]:
    if not all_ratings:
        raise ValueError("No valid review ratings found")
    y_mat = np.asarray([x[2] for x in all_ratings])
    gmean = np.mean(y_mat, axis=0)
    ss_tot = max(float(np.sum((y_mat - gmean) ** 2)), 1e-15)
    by_type, by_loc, p2t = defaultdict(list), defaultdict(list), {}
    for pname, ptype, vec in all_ratings:
        by_type[ptype].append(vec)
        by_loc[pname].append(vec)
        p2t[pname] = ptype
    tm = {t: np.mean(v, axis=0) for t, v in by_type.items()}
    pm = {p: np.mean(v, axis=0) for p, v in by_loc.items()}
    ss_type = float(
        sum(len(v) * np.sum((tm[t] - gmean) ** 2) for t, v in by_type.items())
    )
    ss_place = float(
        sum(len(v) * np.sum((pm[p] - tm[p2t[p]]) ** 2) for p, v in by_loc.items())
    )
    return {
        "n_reviews": float(len(all_ratings)),
        "type_share": ss_type / ss_tot,
        "place_within_type_share": ss_place / ss_tot,
        "residual_share": 1.0 - (ss_type + ss_place) / ss_tot,
    }


def _score_place_rows(
    pname: str,
    ptype: str,
    prs: Sequence[Dict[str, str]],
    lexicon: Dict[str, Tuple[str, ...]],
    smoothing: float,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, str, np.ndarray]]]:
    rhist = np.zeros(5, dtype=float)
    ahist = np.full(len(lexicon), smoothing, dtype=float)
    place_ratings: List[Tuple[str, str, np.ndarray]] = []
    for r in prs:
        star = int(r["Rating"]) if (r.get("Rating") or "").isdigit() else 0
        if 1 <= star <= 5:
            one_hot = np.zeros(5, dtype=float)
            one_hot[star - 1] = 1.0
            rhist += one_hot
            place_ratings.append((pname, ptype, one_hot))
        toks = [
            t.strip(".,!?;:\"'()-")
            for t in ((r.get("Title") or "") + " " + (r.get("Text") or ""))
            .lower()
            .split()
        ]
        for idx, kws in enumerate(lexicon.values()):
            ahist[idx] += sum(1 for t in toks if t in kws)
    return rhist, ahist, place_ratings


def _place_rating_and_affect_profiles(
    rows: Sequence[Dict[str, str]],
    min_reviews: int = 10,
    lexicon: Dict[str, Tuple[str, ...]] = PURE_AFFECT_LEXICON,
    smoothing: float = 0.5,
    rng: Optional[np.random.Generator] = None,
    subsample_n: Optional[int] = None,
) -> Tuple[List[Dict[str, object]], np.ndarray, np.ndarray, Dict[str, float]]:
    by_place: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        name = (row.get("Location_Name") or "").strip()
        if name:
            by_place[name].append(row)

    places, rating_vecs, affect_vecs = [], [], []
    all_ratings: List[Tuple[str, str, np.ndarray]] = []
    for pname in sorted(by_place):
        prs = by_place[pname]
        ptype = Counter(
            (r.get("Location_Type") or "").strip() for r in prs
        ).most_common(1)[0][0]
        if len(prs) < min_reviews or ptype.lower() not in REAL_TAXONOMY_NODES:
            continue
        chosen = (
            [prs[int(i)] for i in rng.choice(len(prs), size=subsample_n, replace=False)]
            if rng is not None and subsample_n is not None and len(prs) > subsample_n
            else prs
        )
        rhist, ahist, place_ratings = _score_place_rows(
            pname, ptype, chosen, lexicon, smoothing
        )
        all_ratings.extend(place_ratings)
        if rhist.sum() > 0:
            city = Counter(
                (r.get("Located_City") or "").strip() for r in prs
            ).most_common(1)[0][0]
            prov = Counter(
                (r.get("Location") or "").split(",")[-1].strip() for r in prs
            ).most_common(1)[0][0]
            rating_vecs.append(rhist / rhist.sum())
            affect_vecs.append(ahist / ahist.sum())
            places.append(
                {
                    "id": pname,
                    "name": pname,
                    "type": ptype,
                    "city": city,
                    "province": prov,
                    "n_reviews": len(prs),
                }
            )

    return (
        places,
        np.asarray(rating_vecs),
        np.asarray(affect_vecs),
        _compute_rating_variance(all_ratings),
    )


def _build_place_features(
    places: Sequence[Dict[str, object]],
    tax_nodes: Dict[str, TaxonomyNode],
) -> Dict[str, np.ndarray]:
    n = len(places)
    tri_i, tri_j = np.triu_indices(n, k=1)
    cat_mat = np.eye(n)
    city_mat = np.eye(n)
    prov_mat = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            cat_mat[i, j] = cat_mat[j, i] = category_tree_similarity(
                places[i], places[j], taxonomy=tax_nodes
            )
            city_mat[i, j] = city_mat[j, i] = (
                1.0 if places[i]["city"] == places[j]["city"] else 0.0
            )
            prov_mat[i, j] = prov_mat[j, i] = (
                1.0 if places[i]["province"] == places[j]["province"] else 0.0
            )
    sem_mat = pairwise_matrix(
        places, dimension="semantic_name", semantic_backend="tfidf"
    )
    return {
        "geo": 0.5 * (city_mat[tri_i, tri_j] + prov_mat[tri_i, tri_j]),
        "category_tree": cat_mat[tri_i, tri_j],
        "semantic_name": sem_mat[tri_i, tri_j],
        "same_city": city_mat[tri_i, tri_j],
    }


def evaluate_real_reviews(
    rows: Sequence[Dict[str, str]],
    min_reviews: int = 10,
    n_permutations: int = 1000,
    n_bootstrap: int = 200,
    seed: int = 42,
    taxonomy: str = "three_group",
    strip_names: bool = False,
) -> Dict[str, object]:
    """Run LPO CV and place-permutation tests on rating and pure-affect profiles."""
    validate_lexicon_excludes_venue_nouns()
    tax_nodes = build_real_taxonomy(taxonomy)
    places, r_vecs, a_vecs, var = _place_rating_and_affect_profiles(
        rows, min_reviews=min_reviews
    )
    if strip_names:
        places = [
            {**p, "name": strip_venue_nouns_from_name(str(p["name"]))} for p in places
        ]
    n = len(places)
    if n < 4:
        raise ValueError(
            f"Need at least 4 places with >= {min_reviews} reviews, got {n}"
        )
    features = _build_place_features(places, tax_nodes)
    feat_names = ("geo", "category_tree", "semantic_name")
    rating_res = evaluate_matrices(
        compute_jsd_matrix(r_vecs),
        features,
        feature_names=feat_names,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    affect_res = evaluate_matrices(
        compute_jsd_matrix(a_vecs),
        features,
        feature_names=feat_names,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    return {
        "taxonomy": taxonomy,
        "n_places": n,
        "n_pairs": len(features["geo"]),
        "n_permutations": n_permutations,
        "variance": var,
        "rating": rating_res,
        "affect": affect_res,
    }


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
    feat_names = ("geo", "category_tree", "semantic_name")
    out: Dict[str, object] = {}
    for bucket in PURE_AFFECT_LEXICON:
        reduced = {k: v for k, v in PURE_AFFECT_LEXICON.items() if k != bucket}
        places, _, a_vecs, _ = _place_rating_and_affect_profiles(
            rows, min_reviews=min_reviews, lexicon=reduced
        )
        features = _build_place_features(places, tax_nodes)
        out[bucket] = evaluate_matrices(
            compute_jsd_matrix(a_vecs),
            features,
            feature_names=feat_names,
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
    feat_names = ("geo", "category_tree", "semantic_name")
    base_places, _, _, _ = _place_rating_and_affect_profiles(
        rows, min_reviews=min_reviews
    )
    if len(base_places) < 4:
        raise ValueError(f"Need at least 4 places with >= {min_reviews} reviews")
    target_n = min(int(p["n_reviews"]) for p in base_places)
    features = _build_place_features(base_places, tax_nodes)
    scores: Dict[str, List[float]] = {m: [] for m in ("M0", "M1", "M2", "M4", "M5")}
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + rep)
        _, _, a_vecs, _ = _place_rating_and_affect_profiles(
            rows, min_reviews=min_reviews, rng=rng, subsample_n=target_n
        )
        models, _, _, _ = evaluate_matrices(
            compute_jsd_matrix(a_vecs),
            features,
            feature_names=feat_names,
            n_permutations=0,
            n_bootstrap=5,
            seed=seed + rep,
        )
        for m in scores:
            scores[m].append(models[m].spearman)
    summary = {
        m: {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
        for m, vals in scores.items()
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
    feat_names = ("geo", "category_tree", "semantic_name")
    out: Dict[float, object] = {}
    for alpha in alphas:
        places, _, a_vecs, _ = _place_rating_and_affect_profiles(
            rows, min_reviews=min_reviews, smoothing=float(alpha)
        )
        features = _build_place_features(places, tax_nodes)
        out[float(alpha)] = evaluate_matrices(
            compute_jsd_matrix(a_vecs),
            features,
            feature_names=feat_names,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    return out


def taxonomy_sensitivity(
    rows: Sequence[Dict[str, str]],
    min_reviews: int = 10,
    n_permutations: int = 1000,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> Dict[str, Dict[str, object]]:
    """Evaluate real reviews across all three taxonomy variants."""
    return {
        name: evaluate_real_reviews(
            rows,
            min_reviews=min_reviews,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            seed=seed,
            taxonomy=name,
        )
        for name in TAXONOMY_NAMES
    }


def _fmt_p(p_val: float) -> str:
    return "p < 0.01" if p_val < 0.01 else f"{p_val:.3f}"


def format_real_summary(res: Dict[str, object]) -> str:
    """Format real-dataset LPO evaluation results with CIs and ablations (no raw tiny weights)."""
    var = res["variance"]
    n_perm = res.get("n_permutations", 1000)
    lines = [
        "# External Public Dataset Check (Zenodo 10073091, CC-BY-4.0)",
        "",
        (
            "Citation: Sewwandi, T. (2023). Tourist Reviews of Sri Lankan Destinations Dataset (v1). "
            "Zenodo. https://doi.org/10.5281/zenodo.10073091 (CC BY 4.0)."
        ),
        (
            f"Sample: `{res['n_places']}` destinations (`{res['n_pairs']}` pairs, "
            f"`{int(var['n_reviews'])}` reviews). Note: this is a tourist rating/text proxy, "
            "not CHIME emotions from recovery narratives."
        ),
        "",
        (
            "Star-rating variance decomposition: "
            f"`type_share={var['type_share']:.4f}` (`{100 * var['type_share']:.1f}%`), "
            f"`place_within_type_share={var['place_within_type_share']:.4f}` "
            f"(`{100 * var['place_within_type_share']:.1f}%`), "
            f"`residual={var['residual_share']:.4f}` "
            f"(`{100 * var['residual_share']:.1f}%` unexplained within-place review variation)."
        ),
        (
            "Affect lexicon: custom 57-word English keyword list (`PURE_AFFECT_LEXICON`, "
            "5 buckets with +0.5 smoothing, repository MIT license), verified disjoint from "
            "all taxonomy and venue nouns."
        ),
        "",
        f"## Leave-Place-Out CV & Place-Permutation Results (`B={n_perm}`)",
        "",
        "| Target (proxy) | Model | Fold Spearman | Permutation p | 95% Fold CI |",
        "|---|---|---:|---:|---|",
    ]
    for label, key in (
        ("Star ratings (1-5 JSD)", "rating"),
        ("Custom affect lexicon (JSD)", "affect"),
    ):
        models, _, _, ablations = res[key]
        for mname in ("M0", "M1", "M2", "M4", "M5"):
            m = models[mname]
            lines.append(
                f"| {label} | `{mname}` | {m.spearman:.3f} | "
                f"{_fmt_p(m.p_value)} ({m.p_value:.4f}) | [{m.ci_low:.3f}, {m.ci_high:.3f}] |"
            )
        abl_str = ", ".join(
            f"-{dim}: {abl.delta_spearman:+.3f}" for dim, abl in ablations.items()
        )
        lines.append(f"| {label} ablations (`M4`) | `ΔSpearman` | {abl_str} | — | — |")
    return "\n".join(lines) + "\n"


def _lbpo_for_target(
    rows: Sequence[Dict[str, str]],
    target: str = "rating",
    min_reviews: int = 10,
    max_pairs: int = 300,
    seed: int = 42,
) -> Dict[str, object]:
    tax_nodes = build_real_taxonomy("three_group")
    places, r_vecs, a_vecs, _ = _place_rating_and_affect_profiles(
        rows, min_reviews=min_reviews
    )
    vecs = r_vecs if target == "rating" else a_vecs
    features = _build_place_features(places, tax_nodes)
    return evaluate_leave_both_places_out(
        compute_jsd_matrix(vecs),
        features,
        feature_names=("geo", "category_tree", "semantic_name"),
        max_pairs=max_pairs,
        seed=seed,
    )


def run_full_real_data_report(
    rows: Sequence[Dict[str, str]],
    min_reviews: int = 10,
    n_permutations: int = 1000,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> str:
    """Run main LPO, taxonomy, stripped-name, lexicon robustness, and LBPO checks."""
    base = evaluate_real_reviews(
        rows,
        min_reviews=min_reviews,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    stripped = evaluate_real_reviews(
        rows,
        min_reviews=min_reviews,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed,
        strip_names=True,
    )
    tax_sens = taxonomy_sensitivity(
        rows,
        min_reviews=min_reviews,
        n_permutations=200,
        n_bootstrap=100,
        seed=seed,
    )
    drop_one = affect_drop_one_bucket(
        rows, min_reviews=min_reviews, n_permutations=200, n_bootstrap=100, seed=seed
    )
    balanced = affect_balanced_subsample(
        rows, seed=seed, n_repeats=20, min_reviews=min_reviews
    )
    smooth = affect_smoothing_sensitivity(
        rows,
        alphas=(0.1, 0.5, 1.0),
        min_reviews=min_reviews,
        n_permutations=200,
        n_bootstrap=100,
        seed=seed,
    )
    lbpo_r = _lbpo_for_target(rows, target="rating", min_reviews=min_reviews, seed=seed)
    lbpo_a = _lbpo_for_target(rows, target="affect", min_reviews=min_reviews, seed=seed)

    lines = [format_real_summary(base).rstrip(), ""]
    lines.extend(["## Taxonomy Sensitivity (`M1` and `M4` LPO Spearman)", ""])
    lines.extend(
        ["| Taxonomy | Target | M1 (95% CI) | M4 (95% CI) |", "|---|---|---|---:|"]
    )
    for tname in TAXONOMY_NAMES:
        for label, key in (("Ratings", "rating"), ("Affect", "affect")):
            ms = tax_sens[tname][key][0]
            lines.append(
                f"| `{tname}` | {label} | {ms['M1'].spearman:.3f} [{ms['M1'].ci_low:.3f}, {ms['M1'].ci_high:.3f}] "
                f"| {ms['M4'].spearman:.3f} [{ms['M4'].ci_low:.3f}, {ms['M4'].ci_high:.3f}] |"
            )

    lines.extend(["", "## Raw vs. Stripped Place Names (`M2` and `M4`)", ""])
    lines.extend(
        ["| Condition | Target | M2 (95% CI) | M4 (95% CI) |", "|---|---|---|---:|"]
    )
    for cond, r_obj in (("Raw names", base), ("Stripped venue nouns", stripped)):
        for label, key in (("Ratings", "rating"), ("Affect", "affect")):
            ms = r_obj[key][0]
            lines.append(
                f"| {cond} | {label} | {ms['M2'].spearman:.3f} [{ms['M2'].ci_low:.3f}, {ms['M2'].ci_high:.3f}] "
                f"| {ms['M4'].spearman:.3f} [{ms['M4'].ci_low:.3f}, {ms['M4'].ci_high:.3f}] |"
            )

    lines.extend(["", "## Lexicon Robustness (Exploratory, Affect JSD)", ""])
    lines.extend(
        [
            "### Drop-One-Bucket",
            "",
            "| Dropped bucket | M1 Spearman | M4 Spearman |",
            "|---|---:|---:|",
        ]
    )
    for bucket, b_res in drop_one.items():
        ms = b_res[0]
        lines.append(
            f"| `{bucket}` | {ms['M1'].spearman:.3f} | {ms['M4'].spearman:.3f} |"
        )

    lines.extend(
        [
            "",
            f"### Balanced Subsampling (`n_repeats={balanced['n_repeats']}`, `subsample_n={balanced['subsample_n']}`)",
            "",
            "| Model | Mean Spearman | SD | Min | Max |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for mname, st in balanced["models"].items():
        lines.append(
            f"| `{mname}` | {st['mean']:.3f} | {st['sd']:.3f} | {st['min']:.3f} | {st['max']:.3f} |"
        )

    lines.extend(
        [
            "",
            "### Smoothing Sensitivity",
            "",
            "| Alpha | M1 Spearman | M4 Spearman |",
            "|---:|---:|---:|",
        ]
    )
    for alpha, s_res in smooth.items():
        ms = s_res[0]
        lines.append(
            f"| {alpha:.1f} | {ms['M1'].spearman:.3f} | {ms['M4'].spearman:.3f} |"
        )

    lines.extend(
        [
            "",
            f"## Leave-One-Place-Out vs. Leave-Both-Places-Out (`max_pairs={lbpo_r['n_eval_pairs']}`)",
            "",
            "| Target | Model | LPO Fold Spearman | LBPO Pair Spearman |",
            "|---|---|---:|---:|",
        ]
    )
    for label, key, lbpo_obj in (
        ("Ratings", "rating", lbpo_r),
        ("Affect", "affect", lbpo_a),
    ):
        lpo_ms = base[key][0]
        for mname in ("M0", "M1", "M2", "M4", "M5"):
            lines.append(
                f"| {label} | `{mname}` | {lpo_ms[mname].spearman:.3f} "
                f"| {lbpo_obj['models'][mname]['spearman']:.3f} |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    csv_rows = load_reviews_csv()
    prof = profile_reviews_csv(csv_rows)
    DEFAULT_PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_PROFILE_PATH.write_text(
        format_profile_markdown(prof), encoding="utf-8", newline="\n"
    )
    summary = run_full_real_data_report(csv_rows)
    DEFAULT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT_PATH.write_text(summary, encoding="utf-8", newline="\n")
    print(summary, end="")
