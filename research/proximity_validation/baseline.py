"""Reproduce baseline DREAMS proximity and type-pooled signature behavior."""

from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dreams_app.core.extra import (  # noqa: E402
    categorical_proximity,
    composite_proximity,
    cultural_similarity,
    linguistic_similarity,
    normalize_geographic_distance,
)
from dreams_app.core.extra.place_emotion_signature import (  # noqa: E402
    CHIME_DIMENSIONS,
    PlaceEmotionSignature,
    build_place_signature,
    chime_proximity,
    detect_recovery_anchors,
)
from dreams_app.location_proximity import calculate_distance  # noqa: E402

GEO_ONLY_WEIGHTS: Dict[str, float] = {"geo": 1.0, "cat": 0.0, "ling": 0.0, "cult": 0.0}
CATEGORY_ONLY_WEIGHTS: Dict[str, float] = {
    "geo": 0.0,
    "cat": 1.0,
    "ling": 0.0,
    "cult": 0.0,
}
DEFAULT_OUTPUT_PATH = _REPO_ROOT / "research" / "results" / "baseline_output.txt"

_PLACE_SPECS = (
    (
        "anc_church_recovery",
        "St. John's",
        "Anchorage",
        61.2176,
        -149.8997,
        "church",
        "english",
        ["christian", "community", "alaskan"],
    ),
    (
        "anc_clinic_north",
        "North Star Clinic",
        "Anchorage",
        61.2195,
        -149.8940,
        "clinic",
        "english",
        ["healthcare", "community", "alaskan"],
    ),
    (
        "anc_park_town",
        "Town Square Park",
        "Anchorage",
        61.2178,
        -149.8950,
        "park",
        "english",
        ["outdoor", "public", "alaskan"],
    ),
    (
        "anc_cafe_kaladi",
        "Kaladi Cafe",
        "Anchorage",
        61.2165,
        -149.8880,
        "cafe",
        "english",
        ["coffee", "social", "alaskan"],
    ),
    (
        "sea_church_grief",
        "St. James Chapel",
        "Seattle",
        47.6074,
        -122.3257,
        "church",
        "english",
        ["christian", "memorial", "pacific_northwest"],
    ),
    (
        "sea_hospital_harbor",
        "Harborview Hospital",
        "Seattle",
        47.6040,
        -122.3240,
        "hospital",
        "english",
        ["healthcare", "emergency", "pacific_northwest"],
    ),
    (
        "sea_park_cal",
        "Cal Anderson Park",
        "Seattle",
        47.6175,
        -122.3190,
        "park",
        "english",
        ["outdoor", "public", "pacific_northwest"],
    ),
    (
        "sea_cafe_victrola",
        "Victrola Cafe",
        "Seattle",
        47.6130,
        -122.3220,
        "cafe",
        "english",
        ["coffee", "social", "pacific_northwest"],
    ),
    (
        "lis_church_se",
        "Lisbon Cathedral",
        "Lisbon",
        38.7098,
        -9.1326,
        "church",
        "portuguese",
        ["christian", "catholic", "european"],
    ),
    (
        "lis_hospital_jose",
        "Hospital de Sao Jose",
        "Lisbon",
        38.7176,
        -9.1370,
        "hospital",
        "portuguese",
        ["healthcare", "public", "european"],
    ),
    (
        "lis_park_eduardo",
        "Parque Eduardo VII",
        "Lisbon",
        38.7285,
        -9.1520,
        "park",
        "portuguese",
        ["outdoor", "public", "european"],
    ),
    (
        "lis_cafe_brasileira",
        "Cafe A Brasileira",
        "Lisbon",
        38.7106,
        -9.1422,
        "cafe",
        "portuguese",
        ["coffee", "historic", "european"],
    ),
)

_VISIT_SPECS = (
    ("anc_church_recovery", "church", (0.85, 0.90, 0.70, 0.85, 0.75)),
    ("anc_church_recovery", "church", (0.80, 0.85, 0.75, 0.80, 0.70)),
    ("anc_church_recovery", "church", (0.90, 0.85, 0.75, 0.90, 0.80)),
    ("sea_church_grief", "church", (0.25, 0.20, 0.30, 0.65, 0.15)),
    ("sea_church_grief", "church", (0.20, 0.15, 0.25, 0.60, 0.20)),
    ("sea_church_grief", "church", (0.30, 0.25, 0.35, 0.70, 0.25)),
    ("anc_clinic_north", "clinic", (0.55, 0.70, 0.45, 0.50, 0.65)),
    ("anc_clinic_north", "clinic", (0.60, 0.75, 0.50, 0.55, 0.70)),
    ("sea_hospital_harbor", "hospital", (0.30, 0.40, 0.25, 0.35, 0.30)),
    ("sea_hospital_harbor", "hospital", (0.35, 0.45, 0.30, 0.40, 0.35)),
    ("anc_park_town", "park", (0.65, 0.75, 0.60, 0.70, 0.75)),
    ("sea_park_cal", "park", (0.70, 0.80, 0.65, 0.72, 0.78)),
    ("anc_cafe_kaladi", "cafe", (0.75, 0.65, 0.60, 0.55, 0.60)),
    ("lis_cafe_brasileira", "cafe", (0.80, 0.70, 0.65, 0.60, 0.65)),
)


def build_baseline_places() -> List[Dict]:
    """Return 12 sample places across Anchorage, Seattle, and Lisbon."""
    keys = (
        "id",
        "name",
        "city",
        "latitude",
        "longitude",
        "type",
        "language",
        "cultural_tags",
    )
    return [
        {k: (list(v) if isinstance(v, list) else v) for k, v in zip(keys, row)}
        for row in _PLACE_SPECS
    ]


def build_baseline_visits() -> List[Dict]:
    """Return sample CHIME visit dicts demonstrating within-type place divergence."""
    return [
        {"place_id": pid, "place_type": pt, "chime": dict(zip(CHIME_DIMENSIONS, vec))}
        for pid, pt, vec in _VISIT_SPECS
    ]


def compute_proximity_matrix(
    places: Sequence[Dict], weights: Optional[Dict[str, float]] = None
) -> np.ndarray:
    """Compute the symmetric N x N composite_proximity matrix using existing DREAMS helpers."""
    n = len(places)
    mat = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            dist_km = (
                calculate_distance(
                    places[i]["latitude"],
                    places[i]["longitude"],
                    places[j]["latitude"],
                    places[j]["longitude"],
                )
                / 1000.0
            )
            geo_prox = normalize_geographic_distance(dist_km)
            score = composite_proximity(
                {**places[i], "geo_proximity": geo_prox},
                {**places[j], "geo_proximity": geo_prox},
                weights=weights,
            )
            mat[i, j] = mat[j, i] = score
    return mat


def _group_signatures(
    visits: Sequence[Dict], key_field: str
) -> Dict[str, PlaceEmotionSignature]:
    grouped: Dict[str, List[Dict[str, float]]] = {}
    for visit in visits:
        grouped.setdefault(visit[key_field], []).append(visit["chime"])
    return {key: build_place_signature(key, chimes) for key, chimes in grouped.items()}


def build_type_signatures(visits: Sequence[Dict]) -> Dict[str, PlaceEmotionSignature]:
    """Aggregate visit CHIME dicts into one PlaceEmotionSignature per place_type."""
    return _group_signatures(visits, "place_type")


def build_instance_signatures(
    visits: Sequence[Dict],
) -> Dict[str, PlaceEmotionSignature]:
    """Aggregate visit CHIME dicts per physical place_id."""
    return _group_signatures(visits, "place_id")


def get_signature_for_place(
    place: Dict, type_signatures: Dict[str, PlaceEmotionSignature]
) -> PlaceEmotionSignature:
    """Look up the type-pooled PlaceEmotionSignature for a place."""
    return type_signatures[place["type"]]


def _format_sig(label: str, sig: PlaceEmotionSignature) -> str:
    dims = ", ".join(f"{d[:4]}={sig.chime_vector[d]:.3f}" for d in CHIME_DIMENSIONS)
    return f"{label} (type={sig.place_type}, n={sig.visit_count}, vol={sig.volatility:.3f}): [{dims}]"


def _pair_summary(p1: Dict, p2: Dict) -> str:
    dist_km = (
        calculate_distance(
            p1["latitude"], p1["longitude"], p2["latitude"], p2["longitude"]
        )
        / 1000.0
    )
    geo = normalize_geographic_distance(dist_km)
    cat = categorical_proximity(p1["type"], p2["type"])
    ling = linguistic_similarity(p1["language"], p2["language"])
    cult = cultural_similarity(p1["cultural_tags"], p2["cultural_tags"])
    a, b = {**p1, "geo_proximity": geo}, {**p2, "geo_proximity": geo}
    return (
        f"  {p1['id']} vs {p2['id']} ({dist_km:.1f} km): geo={geo:.3f}, cat={cat:.3f}, "
        f"ling={ling:.3f}, cult={cult:.3f} | default={composite_proximity(a, b):.3f}, "
        f"geo_only={composite_proximity(a, b, weights=GEO_ONLY_WEIGHTS):.3f}, "
        f"cat_only={composite_proximity(a, b, weights=CATEGORY_ONLY_WEIGHTS):.3f}"
    )


def run_baseline(output_path: Optional[Path] = None) -> str:
    """Run the baseline proximity and signature checks and return a plain report."""
    places, visits = build_baseline_places(), build_baseline_visits()
    by_id = {p["id"]: p for p in places}
    mat_def = compute_proximity_matrix(places)
    mat_geo = compute_proximity_matrix(places, weights=GEO_ONLY_WEIGHTS)
    mat_cat = compute_proximity_matrix(places, weights=CATEGORY_ONLY_WEIGHTS)
    type_sigs, inst_sigs = build_type_signatures(visits), build_instance_signatures(
        visits
    )
    anchors = detect_recovery_anchors(type_sigs, threshold=0.6, min_visits=2)
    anc_ch, sea_ch = by_id["anc_church_recovery"], by_id["sea_church_grief"]
    sig_anc, sig_sea = get_signature_for_place(
        anc_ch, type_sigs
    ), get_signature_for_place(sea_ch, type_sigs)

    lines = [
        "=== DREAMS BASELINE PROXIMITY & SIGNATURE REPORT ===",
        (
            f"Places: {len(places)} | Visits: {len(visits)} | "
            f"Default mean={mat_def.mean():.3f} geo={mat_geo.mean():.3f} cat={mat_cat.mean():.3f}"
        ),
        f"Type-level anchors (threshold=0.6): {anchors}",
        "",
        "Type signatures:",
        *("  " + _format_sig(pt, type_sigs[pt]) for pt in sorted(type_sigs)),
        "",
        "Research-gap examples:",
        _pair_summary(anc_ch, by_id["lis_church_se"]),
        _pair_summary(anc_ch, by_id["anc_clinic_north"]),
        f"  Pooled church check: equal={sig_anc == sig_sea}, chime_proximity={chime_proximity(sig_anc, sig_sea):.3f}",
        "  "
        + _format_sig("anc_church_recovery (actual)", inst_sigs["anc_church_recovery"]),
        "  "
        + _format_sig("sea_church_grief    (actual)", inst_sigs["sea_church_grief"]),
        (
            "  Actual church chime_proximity="
            f"{chime_proximity(inst_sigs['anc_church_recovery'], inst_sigs['sea_church_grief']):.3f}"
        ),
    ]
    report = "\n".join(lines) + "\n"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    print(run_baseline(output_path=DEFAULT_OUTPUT_PATH), end="")
