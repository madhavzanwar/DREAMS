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

from research.proximity_validation.distances import category_tree_similarity, pairwise_matrix  # noqa: E402
from research.proximity_validation.evaluate import compute_jsd_matrix, evaluate_matrices  # noqa: E402
from research.proximity_validation.generate import TaxonomyNode  # noqa: E402

ZENODO_CSV_URL = "https://zenodo.org/api/records/10073091/files/Reviews.csv/content"
EXPECTED_REVIEWS_MD5 = "da9f4fedb69e063194d0b6bf450be5d4"
DEFAULT_CACHE_PATH = Path(tempfile.gettempdir()) / "sri_lanka_reviews_zenodo_10073091.csv"
DEFAULT_OUT_PATH = _REPO_ROOT / "research" / "results" / "real_data_summary.md"
DEFAULT_PROFILE_PATH = _REPO_ROOT / "research" / "results" / "real_data_profile.md"

REAL_TAXONOMY_GROUPS: Dict[str, Tuple[str, ...]] = {
    "heritage_spiritual": ("Religious Sites", "Historic Sites", "Museums"),
    "water_coast": ("Beaches", "Waterfalls", "Bodies of Water"),
    "nature_wildlife": ("Gardens", "National Parks", "Nature & Wildlife Areas", "Zoological Gardens", "Farms"),
}
FOUR_GROUP_TAXONOMY: Dict[str, Tuple[str, ...]] = {
    "heritage_spiritual": ("Religious Sites", "Historic Sites", "Museums"),
    "water_coast": ("Beaches", "Waterfalls", "Bodies of Water"),
    "parks_wildlife": ("National Parks", "Nature & Wildlife Areas", "Zoological Gardens"),
    "cultivated_nature": ("Gardens", "Farms"),
}
TAXONOMY_NAMES: Tuple[str, ...] = ("three_group", "flat", "four_group")
PURE_AFFECT_LEXICON: Dict[str, Tuple[str, ...]] = {
    "calm_peace": tuple("calm peaceful serene tranquil quiet relaxing relaxed soothing stillness rest".split()),
    "joy_delight": tuple(
        "happy joy joyful delighted delightful pleasant cheerful glad love loved amazing awesome great fun".split()
    ),
    "awe_inspiration": tuple("awe inspiring breathtaking stunning magnificent wonderful incredible impressive".split()),
    "warmth_belonging": tuple(
        "warm friendly welcoming kind hospitality hospitable community welcome helpful sharing together".split()
    ),
    "discomfort_distress": tuple(
        "crowded dirty disappointing disappointed bad boring noisy rude terrible awful sad uncomfortable annoying waste"
        .split()
    ),
}
VENUE_STOP_NOUNS = set(
    "religious historic heritage museum museums beach beaches waterfall waterfalls water garden gardens "
    "park parks nature wildlife zoo zoological farm farms temple church mosque site sites lake river falls".split()
)


def forbidden_venue_words() -> set:
    forbidden = set(VENUE_STOP_NOUNS)
    for groups in (REAL_TAXONOMY_GROUPS, FOUR_GROUP_TAXONOMY):
        for grp, leaves in groups.items():
            forbidden.update(grp.replace("_", " ").lower().split())
            for leaf in leaves:
                forbidden.update(leaf.lower().split())
    return forbidden


def strip_venue_nouns_from_name(name: str) -> str:
    forbidden = forbidden_venue_words()
    kept = [t for t in re.split(r"[^A-Za-z0-9']+", name) if t and t.lower() not in forbidden]
    return " ".join(kept) if kept else "unknown_place"


def validate_lexicon_excludes_venue_nouns(lexicon: Dict[str, Tuple[str, ...]] = PURE_AFFECT_LEXICON) -> None:
    overlap = sorted({w.lower() for b in lexicon.values() for w in b} & forbidden_venue_words())
    if overlap:
        raise ValueError(f"Affect lexicon overlaps venue/taxonomy nouns: {overlap}")


def build_real_taxonomy(variant: str = "three_group") -> Dict[str, TaxonomyNode]:
    if variant == "flat":
        leaves = tuple(leaf for grp in REAL_TAXONOMY_GROUPS.values() for leaf in grp)
        nodes = {"root": TaxonomyNode("root", None, 0, leaves)}
        nodes.update({lf.lower(): TaxonomyNode(lf.lower(), "root", 1, ()) for lf in leaves})
        return nodes
    groups = (
        REAL_TAXONOMY_GROUPS if variant == "three_group" else FOUR_GROUP_TAXONOMY if variant == "four_group" else None
    )
    if groups is None:
        raise ValueError(f"Unknown taxonomy variant {variant!r}; expected {TAXONOMY_NAMES}")
    nodes = {"root": TaxonomyNode("root", None, 0, tuple(groups))}
    for grp, leaves in groups.items():
        nodes[grp] = TaxonomyNode(grp, "root", 1, leaves)
        for leaf in leaves:
            nodes[leaf.lower()] = TaxonomyNode(leaf.lower(), grp, 2, ())
    return nodes


def verify_file_md5(path: Path, expected_md5: str = EXPECTED_REVIEWS_MD5) -> str:
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if digest.lower() != expected_md5.lower():
        path.unlink(missing_ok=True)
        raise ValueError(f"MD5 mismatch for {path.name}: expected {expected_md5}, got {digest}")
    return digest


def load_reviews_csv(
    csv_path: Path = DEFAULT_CACHE_PATH, expected_md5: Optional[str] = EXPECTED_REVIEWS_MD5
) -> List[Dict[str, str]]:
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(ZENODO_CSV_URL, headers={"User-Agent": "dreams-research-check"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            csv_path.write_bytes(resp.read())
    if expected_md5 is not None:
        verify_file_md5(csv_path, expected_md5=expected_md5)
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        return list(csv.DictReader(handle))


def profile_reviews_csv(rows: Sequence[Dict[str, str]]) -> Dict[str, object]:
    if not rows:
        raise ValueError("rows must be non-empty")
    cols = list(rows[0].keys())
    coord_cols = [c for c in cols if any(t in c.lower() for t in ("lat", "lon", "lng", "coord", "distance"))]
    dests = {(r.get("Location_Name") or "").strip() for r in rows if (r.get("Location_Name") or "").strip()}
    lengths = np.array(
        [len(((r.get("Title") or "") + " " + (r.get("Text") or "")).split()) for r in rows], dtype=float
    )
    return {
        "columns": cols, "n_rows": len(rows), "n_destinations": len(dests),
        "location_types": dict(Counter((r.get("Location_Type") or "").strip() for r in rows).most_common()),
        "ratings": dict(sorted(Counter((r.get("Rating") or "").strip() for r in rows).items())),
        "review_length_words": {
            "min": int(np.min(lengths)), "median": float(np.median(lengths)),
            "mean": float(np.mean(lengths)), "max": int(np.max(lengths)),
        },
        "coordinate_columns": coord_cols, "has_coordinates": bool(coord_cols),
    }


def format_profile_markdown(profile: Dict[str, object]) -> str:
    rl = profile["review_length_words"]
    coord = (
        f"Present ({profile['coordinate_columns']})" if profile["has_coordinates"]
        else "None (`has_coordinates=False`); binary `same_city`/`same_province`, not comparable to the synthetic Haversine."
    )
    lines = [
        "# Measured Profile of `Reviews.csv` (Zenodo 10073091)", "",
        f"- **Columns ({len(profile['columns'])}):** `{', '.join(profile['columns'])}`",
        f"- **Rows:** `{profile['n_rows']}` | **Destinations:** `{profile['n_destinations']}` | **Coordinates:** {coord}",
        f"- **Words/review:** min `{rl['min']}`, median `{rl['median']:.1f}`, mean `{rl['mean']:.1f}`, max `{rl['max']}`",
        "", "## `Location_Type` Counts", "", "| `Location_Type` | Rows |", "|---|---:|",
        *(f"| `{k}` | {v} |" for k, v in profile["location_types"].items()),
        "", "## `Rating` Distribution", "", "| `Rating` | Rows |", "|---|---:|",
        *(f"| `{k}` | {v} |" for k, v in profile["ratings"].items()),
    ]
    return "\n".join(lines) + "\n"


def _compute_rating_variance(all_ratings: Sequence[Tuple[str, str, np.ndarray]]) -> Dict[str, float]:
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
    tm, pm = {t: np.mean(v, axis=0) for t, v in by_type.items()}, {p: np.mean(v, axis=0) for p, v in by_loc.items()}
    ss_type = float(sum(len(v) * np.sum((tm[t] - gmean) ** 2) for t, v in by_type.items()))
    ss_place = float(sum(len(v) * np.sum((pm[p] - tm[p2t[p]]) ** 2) for p, v in by_loc.items()))
    return {
        "n_reviews": float(len(all_ratings)),
        "type_share": ss_type / ss_tot,
        "place_within_type_share": ss_place / ss_tot,
        "residual_share": 1.0 - (ss_type + ss_place) / ss_tot,
    }


def _place_rating_and_affect_profiles(
    rows: Sequence[Dict[str, str]],
    min_reviews: int = 10,
    lexicon: Dict[str, Tuple[str, ...]] = PURE_AFFECT_LEXICON,
    smoothing: float = 0.5,
    rng: Optional[np.random.Generator] = None,
    subsample_n: Optional[int] = None,
) -> Tuple[List[Dict[str, object]], np.ndarray, np.ndarray, Dict[str, float]]:
    tax = build_real_taxonomy("three_group")
    by_place: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        name = (row.get("Location_Name") or "").strip()
        if name:
            by_place[name].append(row)
    places, r_vecs, a_vecs, all_ratings = [], [], [], []
    for pname in sorted(by_place):
        prs = by_place[pname]
        ptype = Counter((r.get("Location_Type") or "").strip() for r in prs).most_common(1)[0][0]
        if len(prs) < min_reviews or ptype.lower() not in tax:
            continue
        chosen = (
            [prs[int(i)] for i in rng.choice(len(prs), size=subsample_n, replace=False)]
            if rng is not None and subsample_n is not None and len(prs) > subsample_n
            else prs
        )
        rhist, ahist = np.zeros(5, dtype=float), np.full(len(lexicon), smoothing, dtype=float)
        for r in chosen:
            star = int(r["Rating"]) if (r.get("Rating") or "").isdigit() else 0
            if 1 <= star <= 5:
                oh = np.zeros(5, dtype=float)
                oh[star - 1] = 1.0
                rhist += oh
                all_ratings.append((pname, ptype, oh))
            toks = [
                t.strip(".,!?;:\"'()-") for t in ((r.get("Title") or "") + " " + (r.get("Text") or "")).lower().split()
            ]
            for idx, kws in enumerate(lexicon.values()):
                ahist[idx] += sum(1 for t in toks if t in kws)
        if rhist.sum() > 0:
            city = Counter((r.get("Located_City") or "").strip() for r in prs).most_common(1)[0][0]
            prov = Counter((r.get("Location") or "").split(",")[-1].strip() for r in prs).most_common(1)[0][0]
            r_vecs.append(rhist / rhist.sum())
            a_vecs.append(ahist / ahist.sum())
            places.append({"id": pname, "name": pname, "type": ptype, "city": city, "province": prov, "n_reviews": len(prs)})
    return places, np.asarray(r_vecs), np.asarray(a_vecs), _compute_rating_variance(all_ratings)


def _build_place_features(places: Sequence[Dict[str, object]], tax_nodes: Dict[str, TaxonomyNode]) -> Dict[str, np.ndarray]:
    n = len(places)
    tri_i, tri_j = np.triu_indices(n, k=1)
    cat_mat, city_mat, prov_mat = np.eye(n), np.eye(n), np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            cat_mat[i, j] = cat_mat[j, i] = category_tree_similarity(places[i], places[j], taxonomy=tax_nodes)
            city_mat[i, j] = city_mat[j, i] = 1.0 if places[i]["city"] == places[j]["city"] else 0.0
            prov_mat[i, j] = prov_mat[j, i] = 1.0 if places[i]["province"] == places[j]["province"] else 0.0
    sem_mat = pairwise_matrix(places, dimension="semantic_name", semantic_backend="tfidf")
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
    validate_lexicon_excludes_venue_nouns()
    tax_nodes = build_real_taxonomy(taxonomy)
    places, r_vecs, a_vecs, var = _place_rating_and_affect_profiles(rows, min_reviews=min_reviews)
    if strip_names:
        places = [{**p, "name": strip_venue_nouns_from_name(str(p["name"]))} for p in places]
    if len(places) < 4:
        raise ValueError(f"Need at least 4 places with >= {min_reviews} reviews, got {len(places)}")
    feats = _build_place_features(places, tax_nodes)
    kw = {
        "feature_names": ("geo", "category_tree", "semantic_name"),
        "n_permutations": n_permutations, "n_bootstrap": n_bootstrap, "seed": seed,
    }
    return {
        "taxonomy": taxonomy, "n_places": len(places), "n_pairs": len(feats["geo"]),
        "n_permutations": n_permutations, "variance": var,
        "rating": evaluate_matrices(compute_jsd_matrix(r_vecs), feats, **kw),
        "affect": evaluate_matrices(compute_jsd_matrix(a_vecs), feats, **kw),
    }


def taxonomy_sensitivity(
    rows: Sequence[Dict[str, str]], min_reviews: int = 10, n_permutations: int = 1000, n_bootstrap: int = 200, seed: int = 42
) -> Dict[str, Dict[str, object]]:
    return {
        n: evaluate_real_reviews(rows, min_reviews, n_permutations, n_bootstrap, seed, taxonomy=n)
        for n in TAXONOMY_NAMES
    }


def format_real_summary(res: Dict[str, object]) -> str:
    var, n_perm = res["variance"], res.get("n_permutations", 1000)
    lines = [
        "# External Public Dataset Check (Zenodo 10073091, CC-BY-4.0)", "",
        "Citation: Sewwandi, T. (2023). Tourist Reviews of Sri Lankan Destinations Dataset (v1).",
        "Zenodo. https://doi.org/10.5281/zenodo.10073091 (CC BY 4.0).",
        f"Sample: `{res['n_places']}` destinations (`{res['n_pairs']}` pairs, `{int(var['n_reviews'])}` reviews).",
        f"Variance: `type={100 * var['type_share']:.1f}%`, `place|type={100 * var['place_within_type_share']:.1f}%`, "
        f"`residual={100 * var['residual_share']:.1f}%`.", "",
        f"## Leave-Place-Out CV (`B={n_perm}`)", "",
        "| Target | Model | Fold Spearman | Permutation p | 95% Fold CI |", "|---|---|---:|---:|---|",
    ]
    for label, key in (("Star ratings (1-5 JSD)", "rating"), ("Custom affect lexicon (JSD)", "affect")):
        models, _, _, abl = res[key]
        for mn in ("M0", "M1", "M2", "M4", "M5"):
            m = models[mn]
            ptxt = "p < 0.01" if m.p_value < 0.01 else f"{m.p_value:.3f}"
            lines.append(
                f"| {label} | `{mn}` | {m.spearman:.3f} | {ptxt} ({m.p_value:.4f}) | [{m.ci_low:.3f}, {m.ci_high:.3f}] |"
            )
        abl_str = ", ".join(f"-{d}: {a.delta_spearman:+.3f}" for d, a in abl.items())
        lines.append(f"| {label} ablations (`M4`) | `ΔSpearman` | {abl_str} | — | — |")
    return "\n".join(lines) + "\n"
