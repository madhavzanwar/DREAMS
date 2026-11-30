"""Deterministic synthetic generator with independent effects for all proximity dimensions."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dreams_app.core.extra.place_emotion_signature import CHIME_DIMENSIONS  # noqa: E402
from dreams_app.core.extra.proximity_calculator import (  # noqa: E402
    normalize_geographic_distance,
)
from dreams_app.core.extra.proximity_trajectory import PlaceVisit  # noqa: E402
from dreams_app.location_proximity import calculate_distance  # noqa: E402

PLACE_TAXONOMY_TREE: Dict[str, Tuple[str, ...]] = {
    "religious": ("church", "temple", "mosque"),
    "healthcare": ("hospital", "clinic", "pharmacy"),
    "recreation": ("park", "garden", "beach"),
    "food": ("restaurant", "cafe", "bar"),
    "civic": ("library", "school", "community_center"),
}


@dataclass(frozen=True)
class TaxonomyNode:
    """Node in the 3-level place taxonomy tree."""

    name: str
    parent: Optional[str]
    depth: int
    children: Tuple[str, ...] = ()


def build_taxonomy_nodes() -> Dict[str, TaxonomyNode]:
    """Build node mapping for root -> parent groups -> leaf place types."""
    nodes: Dict[str, TaxonomyNode] = {
        "root": TaxonomyNode("root", None, 0, tuple(PLACE_TAXONOMY_TREE))
    }
    for group_name, leaves in PLACE_TAXONOMY_TREE.items():
        nodes[group_name] = TaxonomyNode(group_name, "root", 1, leaves)
        for leaf in leaves:
            nodes[leaf] = TaxonomyNode(leaf, group_name, 2, ())
    return nodes


TAXONOMY_NODES = build_taxonomy_nodes()
TAXONOMY_DEPTHS: Dict[str, int] = {k: v.depth for k, v in TAXONOMY_NODES.items()}
LEAF_TYPES: Tuple[str, ...] = tuple(
    leaf for leaves in PLACE_TAXONOMY_TREE.values() for leaf in leaves
)
LEAF_TO_GROUP: Dict[str, str] = {
    leaf: grp for grp, leaves in PLACE_TAXONOMY_TREE.items() for leaf in leaves
}

_CITIES = (
    ("Anchorage", 61.2181, -149.9003),
    ("Seattle", 47.6062, -122.3321),
    ("Portland", 45.5152, -122.6784),
    ("Lisbon", 38.7223, -9.1393),
    ("Madrid", 40.4168, -3.7038),
    ("Osaka", 34.6937, 135.5023),
)
_LANGUAGES = ("english", "portuguese", "french", "spanish", "japanese")
_CULTURAL_TAGS = (
    "coastal",
    "heritage",
    "quiet",
    "bustling",
    "artistic",
    "traditional",
    "modern",
    "rural",
)
_NAME_PREFIXES = (
    "Northside",
    "Harborview",
    "Cedar Grove",
    "Oakridge",
    "Sunrise",
    "Lakeside",
    "Greenfield",
    "Riverside",
    "Valley View",
    "Bayside",
    "Pinecrest",
    "Maple",
)
_NEUTRAL_SUFFIXES = (
    "Place",
    "Commons",
    "Corner",
    "Annex",
    "Station",
    "Terrace",
    "Haven",
    "Crossroads",
)


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for synthetic places, dimensions, and CHIME visit emotions."""

    n_places: int = 60
    n_cities: int = 4
    n_users: int = 40
    mean_visits_per_user: float = 8.0
    geo_category_correlation: float = 0.0
    geo_strength: float = 0.0
    category_strength: float = 1.0
    group_strength: float = 0.8
    lang_strength: float = 0.0
    cult_strength: float = 0.0
    place_strength: float = 0.8
    user_strength: float = 0.5
    noise_sd: float = 0.3
    city_spread_deg: float = 0.04
    leak_type_in_name: bool = False
    base_timestamp: str = "2026-01-01T00:00:00+00:00"
    horizon_days: int = 180

    def __post_init__(self) -> None:
        if self.n_places < 1 or self.n_cities < 1 or self.n_users < 1:
            raise ValueError("n_places, n_cities, and n_users must be >= 1")
        if self.mean_visits_per_user <= 0:
            raise ValueError("mean_visits_per_user must be positive")
        if not 0.0 <= self.geo_category_correlation <= 1.0:
            raise ValueError("geo_category_correlation must be in [0, 1]")
        if self.noise_sd < 0.0 or self.city_spread_deg < 0.0 or self.horizon_days < 1:
            raise ValueError(
                "noise_sd >= 0, city_spread_deg >= 0, and horizon_days >= 1 required"
            )


@dataclass(frozen=True)
class PlaceRecord:
    """Synthetic physical place with geographic, categorical, and cultural attributes."""

    id: str
    name: str
    type: str
    group: str
    city: str
    latitude: float
    longitude: float
    language: str
    cultural_tags: Tuple[str, ...]

    def to_place_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type,
            "group": self.group,
            "city": self.city,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "language": self.language,
            "cultural_tags": list(self.cultural_tags),
        }


@dataclass(frozen=True)
class SyntheticVisit:
    """Single user visit with generated CHIME scores and underlying logits."""

    visit_id: str
    user_id: str
    place_id: str
    place_type: str
    place_group: str
    timestamp: datetime
    chime: Dict[str, float]
    logits: Dict[str, float]


@dataclass(frozen=True)
class GroundTruthEffects:
    """Planted latent effect vectors across CHIME_DIMENSIONS."""

    geo_anchor_effect: Dict[str, Dict[str, float]]
    category_effect: Dict[str, Dict[str, float]]
    group_effect: Dict[str, Dict[str, float]]
    lang_effect: Dict[str, Dict[str, float]]
    cult_effect: Dict[str, Dict[str, float]]
    place_effect: Dict[str, Dict[str, float]]
    user_effect: Dict[str, Dict[str, float]]


@dataclass(frozen=True)
class SyntheticDataset:
    """Complete synthetic benchmark holding config, places, visits, and ground truth."""

    config: GeneratorConfig
    taxonomy: Mapping[str, TaxonomyNode]
    places: List[PlaceRecord]
    visits: List[SyntheticVisit]
    effects: GroundTruthEffects


def _softmax(logits: np.ndarray) -> np.ndarray:
    vals = np.exp(logits - np.max(logits))
    return vals / np.sum(vals)


def _vec_dict(vec: np.ndarray) -> Dict[str, float]:
    return {dim: float(vec[i]) for i, dim in enumerate(CHIME_DIMENSIONS)}


def _city_coords(n_cities: int) -> List[Tuple[str, float, float]]:
    cities = list(_CITIES[:n_cities])
    for i in range(len(_CITIES), n_cities):
        cities.append(
            (
                f"City_{i + 1}",
                float(((i * 17) % 100) - 50),
                float(((i * 43) % 240) - 120),
            )
        )
    return cities


def _build_places(cfg: GeneratorConfig, rng: np.random.Generator) -> List[PlaceRecord]:
    cities = _city_coords(cfg.n_cities)
    home_city = {
        leaf: int(c)
        for leaf, c in zip(
            LEAF_TYPES, rng.permutation(np.arange(len(LEAF_TYPES)) % cfg.n_cities)
        )
    }
    types = [LEAF_TYPES[i % len(LEAF_TYPES)] for i in rng.permutation(cfg.n_places)]
    places: List[PlaceRecord] = []
    for idx, ptype in enumerate(types):
        cidx = (
            home_city[ptype]
            if rng.random() < cfg.geo_category_correlation
            else int(rng.integers(0, cfg.n_cities))
        )
        cname, clat, clon = cities[cidx]
        lat = float(np.clip(clat + rng.normal(0.0, cfg.city_spread_deg), -90.0, 90.0))
        lon = float(np.clip(clon + rng.normal(0.0, cfg.city_spread_deg), -180.0, 180.0))

        prefix = _NAME_PREFIXES[idx % len(_NAME_PREFIXES)]
        suffix = (
            ptype.replace("_", " ").title()
            if cfg.leak_type_in_name
            else _NEUTRAL_SUFFIXES[
                (idx // len(_NAME_PREFIXES)) % len(_NEUTRAL_SUFFIXES)
            ]
        )
        name = f"{prefix} {suffix} {idx + 1}"

        lang = _LANGUAGES[int(rng.integers(0, len(_LANGUAGES)))]
        n_tags = int(rng.integers(0, 4))
        chosen = (
            rng.choice(len(_CULTURAL_TAGS), size=n_tags, replace=False)
            if n_tags
            else ()
        )
        tags = tuple(_CULTURAL_TAGS[int(k)] for k in chosen)
        places.append(
            PlaceRecord(
                id=f"place_{idx:03d}",
                name=name,
                type=ptype,
                group=LEAF_TO_GROUP[ptype],
                city=cname,
                latitude=lat,
                longitude=lon,
                language=lang,
                cultural_tags=tags,
            )
        )
    return places


def _place_geo_vector(
    place: PlaceRecord, cities: List[Tuple[str, float, float]], anchor_vecs: np.ndarray
) -> np.ndarray:
    weights = np.array(
        [
            normalize_geographic_distance(
                calculate_distance(place.latitude, place.longitude, clat, clon) / 1000.0
            )
            for _, clat, clon in cities
        ]
    )
    weights = weights / max(float(np.sum(weights)), 1e-12)
    vec = weights @ anchor_vecs
    return vec / max(float(np.sqrt(np.sum(weights**2))), 1e-12)


def _place_cult_vector(
    place: PlaceRecord, cult_vecs: Mapping[str, np.ndarray]
) -> np.ndarray:
    if not place.cultural_tags:
        return np.zeros(len(CHIME_DIMENSIONS))
    stacked = np.mean([cult_vecs[t] for t in place.cultural_tags], axis=0)
    return stacked * np.sqrt(len(place.cultural_tags))


def generate_dataset(
    config: Optional[GeneratorConfig] = None, seed: int = 42
) -> SyntheticDataset:
    """Generate deterministic places, CHIME visits, and planted ground-truth tables."""
    cfg = config if config is not None else GeneratorConfig()
    rng = np.random.default_rng(seed)
    places = _build_places(cfg, rng)
    cities = _city_coords(cfg.n_cities)
    user_ids = [f"user_{i:03d}" for i in range(cfg.n_users)]
    nd = len(CHIME_DIMENSIONS)

    anchor_arr = rng.normal(0.0, 1.0, size=(len(cities), nd))
    cat_arr = {k: rng.normal(0.0, 1.0, size=nd) for k in LEAF_TYPES}
    grp_arr = {k: rng.normal(0.0, 1.0, size=nd) for k in PLACE_TAXONOMY_TREE}
    lang_arr = {k: rng.normal(0.0, 1.0, size=nd) for k in _LANGUAGES}
    cult_arr = {k: rng.normal(0.0, 1.0, size=nd) for k in _CULTURAL_TAGS}
    plc_arr = {p.id: rng.normal(0.0, 1.0, size=nd) for p in places}
    usr_arr = {u: rng.normal(0.0, 1.0, size=nd) for u in user_ids}

    geo_by_place = {p.id: _place_geo_vector(p, cities, anchor_arr) for p in places}
    cult_by_place = {p.id: _place_cult_vector(p, cult_arr) for p in places}

    base_dt = datetime.fromisoformat(cfg.base_timestamp)
    if base_dt.tzinfo is None:
        base_dt = base_dt.replace(tzinfo=timezone.utc)
    horizon_sec = cfg.horizon_days * 86400

    raw: List[Tuple[datetime, str, PlaceRecord, np.ndarray, np.ndarray]] = []
    for uid in user_ids:
        for _ in range(int(rng.poisson(cfg.mean_visits_per_user))):
            p = places[int(rng.integers(0, len(places)))]
            ts = base_dt + timedelta(seconds=int(rng.integers(0, horizon_sec)))
            noise = (
                rng.normal(0.0, cfg.noise_sd, size=nd)
                if cfg.noise_sd > 0
                else np.zeros(nd)
            )
            logits = (
                cfg.geo_strength * geo_by_place[p.id]
                + cfg.category_strength * cat_arr[p.type]
                + cfg.group_strength * grp_arr[p.group]
                + cfg.lang_strength * lang_arr[p.language]
                + cfg.cult_strength * cult_by_place[p.id]
                + cfg.place_strength * plc_arr[p.id]
                + cfg.user_strength * usr_arr[uid]
                + noise
            )
            raw.append((ts, uid, p, _softmax(logits), logits))

    raw.sort(key=lambda item: (item[0], item[1], item[2].id))
    visits = [
        SyntheticVisit(
            f"visit_{i:05d}", u, p.id, p.type, p.group, ts, _vec_dict(pr), _vec_dict(lg)
        )
        for i, (ts, u, p, pr, lg) in enumerate(raw)
    ]
    effects = GroundTruthEffects(
        geo_anchor_effect={
            c[0]: _vec_dict(anchor_arr[i]) for i, c in enumerate(cities)
        },
        category_effect={k: _vec_dict(v) for k, v in cat_arr.items()},
        group_effect={k: _vec_dict(v) for k, v in grp_arr.items()},
        lang_effect={k: _vec_dict(v) for k, v in lang_arr.items()},
        cult_effect={k: _vec_dict(v) for k, v in cult_arr.items()},
        place_effect={k: _vec_dict(v) for k, v in plc_arr.items()},
        user_effect={k: _vec_dict(v) for k, v in usr_arr.items()},
    )
    return SyntheticDataset(
        config=cfg,
        taxonomy=TAXONOMY_NODES,
        places=places,
        visits=visits,
        effects=effects,
    )


def export_to_place_visits(dataset: SyntheticDataset) -> List[PlaceVisit]:
    """Export synthetic visits as DREAMS PlaceVisit objects."""
    return [
        PlaceVisit(place_type=v.place_type, timestamp=v.timestamp, chime=dict(v.chime))
        for v in dataset.visits
    ]


def export_chime_by_type(
    dataset: SyntheticDataset,
) -> Dict[str, List[Dict[str, float]]]:
    """Group CHIME visit dicts by place_type for build_place_signature()."""
    grouped: Dict[str, List[Dict[str, float]]] = {}
    for visit in dataset.visits:
        grouped.setdefault(visit.place_type, []).append(dict(visit.chime))
    return grouped
