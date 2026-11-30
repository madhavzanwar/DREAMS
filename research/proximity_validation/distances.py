"""Pure multi-dimensional place proximity and similarity functions."""

import importlib.util
import math
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dreams_app.core.extra.proximity_calculator import (  # noqa: E402
    categorical_proximity,
    cultural_similarity,
    linguistic_similarity,
    normalize_geographic_distance,
)
from dreams_app.location_proximity import calculate_distance  # noqa: E402
from research.proximity_validation.generate import (  # noqa: E402
    TAXONOMY_NODES,
    TaxonomyNode,
)

REPO_DEFAULT_WEIGHTS: Dict[str, float] = {
    "geo": 0.3,
    "cat": 0.4,
    "ling": 0.15,
    "cult": 0.15,
}
VALID_SEMANTIC_BACKENDS = ("auto", "tfidf", "sentence_transformers")
VALID_DIMENSIONS = ("geo", "cat", "category_tree", "semantic_name", "ling", "cult")
_ST_MODEL_CACHE: Dict[str, Any] = {}


def _get(place: Any, field: str, default: Any = None) -> Any:
    if isinstance(place, Mapping):
        return place.get(field, default)
    if hasattr(place, "__dict__"):
        return getattr(place, field, default)
    raise TypeError(f"Expected Mapping or place object, got {type(place).__name__}")


def _coord(val: Any, name: str, lo: float, hi: float) -> float:
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(float(val))
        or not (lo <= float(val) <= hi)
    ):
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {val!r}")
    return float(val)


def _clamp(score: float) -> float:
    return float(min(1.0, max(0.0, score)))


def geographic_proximity(
    place1: Any, place2: Any, max_distance_km: float = 500.0
) -> float:
    """Return geographic proximity in (0, 1] using Haversine and repo exponential decay."""
    lat1, lon1 = _coord(_get(place1, "latitude"), "latitude", -90.0, 90.0), _coord(
        _get(place1, "longitude"), "longitude", -180.0, 180.0
    )
    lat2, lon2 = _coord(_get(place2, "latitude"), "latitude", -90.0, 90.0), _coord(
        _get(place2, "longitude"), "longitude", -180.0, 180.0
    )
    return _clamp(
        normalize_geographic_distance(
            calculate_distance(lat1, lon1, lat2, lon2) / 1000.0,
            max_distance_km=max_distance_km,
        )
    )


def _ancestors(node_name: str, taxonomy: Mapping[str, TaxonomyNode]) -> List[str]:
    chain, cur = [], node_name
    while cur is not None:
        if cur not in taxonomy:
            raise ValueError(f"Broken taxonomy link for node {cur!r}")
        chain.append(cur)
        cur = taxonomy[cur].parent
    return chain


def category_tree_similarity(
    place1: Any, place2: Any, taxonomy: Mapping[str, TaxonomyNode] = TAXONOMY_NODES
) -> float:
    """Wu-Palmer similarity over the taxonomy tree (vs hard-coded 3-pair categorical_proximity).

    Unlike ``categorical_proximity`` (which scores 0.5 only for clinic/hospital,
    church/temple, and cafe/restaurant), Wu-Palmer scores identical types 1.0,
    all same-group siblings 0.5, and cross-group pairs 0.0.
    """
    raw1, raw2 = _get(place1, "type"), _get(place2, "type")
    if (
        not isinstance(raw1, str)
        or not raw1.strip()
        or not isinstance(raw2, str)
        or not raw2.strip()
    ):
        raise ValueError("Both places must have non-empty string 'type'")
    t1, t2 = raw1.lower().strip(), raw2.lower().strip()
    if t1 not in taxonomy or t2 not in taxonomy:
        raise ValueError(f"Unknown place type: {t1!r}, {t2!r}")
    if t1 == t2:
        return 1.0
    anc1 = set(_ancestors(t1, taxonomy))
    lca = next((a for a in _ancestors(t2, taxonomy) if a in anc1), None)
    depth_sum = taxonomy[t1].depth + taxonomy[t2].depth
    return (
        0.0
        if lca is None
        else (
            1.0 if depth_sum == 0 else _clamp((2.0 * taxonomy[lca].depth) / depth_sum)
        )
    )


def _sentence_transformers_available() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def _encode_names(names: Sequence[str], backend: str) -> np.ndarray:
    if backend not in VALID_SEMANTIC_BACKENDS:
        raise ValueError(
            f"backend must be one of {VALID_SEMANTIC_BACKENDS}, got {backend!r}"
        )
    if backend == "sentence_transformers" or (
        backend == "auto" and _sentence_transformers_available()
    ):
        if not _sentence_transformers_available():
            raise ImportError("sentence-transformers is not installed")
        try:
            if "all-MiniLM-L6-v2" not in _ST_MODEL_CACHE:
                from sentence_transformers import SentenceTransformer

                _ST_MODEL_CACHE["all-MiniLM-L6-v2"] = SentenceTransformer(
                    "all-MiniLM-L6-v2"
                )
            return np.asarray(
                _ST_MODEL_CACHE["all-MiniLM-L6-v2"].encode(
                    list(names), normalize_embeddings=True
                ),
                dtype=float,
            )
        except Exception:
            if backend == "sentence_transformers":
                raise
    return (
        TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 3), lowercase=True, norm="l2"
        )
        .fit_transform(names)
        .toarray()
    )


def _valid_name(place: Any, label: str) -> str:
    raw = _get(place, "name")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label} missing valid 'name': {raw!r}")
    return raw.strip()


def semantic_name_similarity(place1: Any, place2: Any, backend: str = "auto") -> float:
    """Cosine similarity of place-name embeddings in [0, 1]."""
    n1, n2 = _valid_name(place1, "place1"), _valid_name(place2, "place2")
    if backend not in VALID_SEMANTIC_BACKENDS:
        raise ValueError(
            f"backend must be one of {VALID_SEMANTIC_BACKENDS}, got {backend!r}"
        )
    if n1.lower() == n2.lower():
        return 1.0
    emb = _encode_names([n1, n2], backend=backend)
    denom = float(np.linalg.norm(emb[0]) * np.linalg.norm(emb[1]))
    return 0.0 if denom == 0.0 else _clamp(float(np.dot(emb[0], emb[1]) / denom))


def linguistic_proximity(place1: Any, place2: Any) -> float:
    """Linguistic similarity in {0.0, 1.0} reusing repo linguistic_similarity."""
    l1, l2 = _get(place1, "language"), _get(place2, "language")
    if (
        not isinstance(l1, str)
        or not l1.strip()
        or not isinstance(l2, str)
        or not l2.strip()
    ):
        raise ValueError("Both places must have non-empty string 'language'")
    return _clamp(linguistic_similarity(l1, l2))


def _extract_tags(place: Any, label: str) -> List[str]:
    tags = _get(place, "cultural_tags")
    if (
        tags is None
        or isinstance(tags, (str, bytes))
        or not isinstance(tags, (list, tuple, set))
    ):
        raise ValueError(
            f"{label} 'cultural_tags' must be a list/tuple/set of strings, got {tags!r}"
        )
    if any(not isinstance(t, str) for t in tags):
        raise ValueError(f"{label} cultural tags must all be str")
    return list(tags)


def cultural_proximity(place1: Any, place2: Any) -> float:
    """Cultural tag Jaccard similarity in [0, 1] reusing repo cultural_similarity."""
    return _clamp(
        cultural_similarity(
            _extract_tags(place1, "place1"), _extract_tags(place2, "place2")
        )
    )


def _validate_weights(weights: Optional[Mapping[str, float]]) -> Dict[str, float]:
    if weights is None:
        return dict(REPO_DEFAULT_WEIGHTS)
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError("weights must be a non-empty mapping")
    cleaned: Dict[str, float] = {}
    for dim, val in weights.items():
        if dim not in VALID_DIMENSIONS:
            raise ValueError(f"Unknown proximity dimension {dim!r}")
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(float(val))
            or float(val) < 0.0
        ):
            raise ValueError(
                f"Weight for {dim!r} must be finite and non-negative, got {val!r}"
            )
        cleaned[dim] = float(val)
    return cleaned


def _dimension_score(
    dim: str, p1: Any, p2: Any, backend: str, max_distance_km: float
) -> Optional[float]:
    if dim == "geo":
        gvals = [
            _get(p, "geo_proximity")
            for p in (p1, p2)
            if _get(p, "geo_proximity") is not None
        ]
        if gvals:
            return float(np.mean([_coord(v, "geo_proximity", 0.0, 1.0) for v in gvals]))
        coords = [
            _get(p1, "latitude"),
            _get(p1, "longitude"),
            _get(p2, "latitude"),
            _get(p2, "longitude"),
        ]
        return (
            None
            if any(c is None for c in coords)
            else geographic_proximity(p1, p2, max_distance_km=max_distance_km)
        )
    if dim in ("cat", "category_tree"):
        t1, t2 = _get(p1, "type"), _get(p2, "type")
        if not (t1 and t2):
            return None
        return (
            categorical_proximity(t1, t2)
            if dim == "cat"
            else category_tree_similarity(p1, p2)
        )
    if dim == "semantic_name":
        n1, n2 = _get(p1, "name"), _get(p2, "name")
        return (
            semantic_name_similarity(p1, p2, backend=backend)
            if (
                isinstance(n1, str)
                and n1.strip()
                and isinstance(n2, str)
                and n2.strip()
            )
            else None
        )
    if dim == "ling":
        l1, l2 = _get(p1, "language"), _get(p2, "language")
        return linguistic_similarity(l1, l2) if (l1 and l2) else None
    if dim == "cult":
        if _get(p1, "cultural_tags") is None or _get(p2, "cultural_tags") is None:
            return None
        t1, t2 = _extract_tags(p1, "place1"), _extract_tags(p2, "place2")
        return cultural_similarity(t1, t2) if (t1 and t2) else None
    raise ValueError(f"Unsupported dimension {dim!r}")


def composite_similarity(
    place1: Any,
    place2: Any,
    weights: Optional[Mapping[str, float]] = None,
    semantic_backend: str = "auto",
    max_distance_km: float = 500.0,
) -> float:
    """Combine any subset of dimensions, renormalizing weights over present dimensions."""
    wmap = _validate_weights(weights)
    scores = {
        d: s
        for d in wmap
        if (s := _dimension_score(d, place1, place2, semantic_backend, max_distance_km))
        is not None
    }
    total_w = sum(wmap[d] for d in scores)
    return (
        0.0
        if total_w == 0.0
        else _clamp(sum(wmap[d] * s for d, s in scores.items()) / total_w)
    )


def _tfidf_pairwise_2doc_matrix(names: Sequence[str]) -> np.ndarray:
    """Exact 2-document char-3-gram TF-IDF cosine matrix without cross-place IDF leakage."""
    counts = (
        CountVectorizer(analyzer="char_wb", ngram_range=(3, 3), lowercase=True)
        .fit_transform(names)
        .toarray()
        .astype(float)
    )
    idf1_sq = (math.log(3.0 / 2.0) + 1.0) ** 2
    present, sq = (counts > 0).astype(float), counts * counts
    norm_sq = sq @ (present.T + idf1_sq * (1.0 - present.T))
    denom = np.sqrt(norm_sq * norm_sq.T)
    mat = np.where(denom > 0.0, (counts @ counts.T) / np.maximum(denom, 1e-15), 0.0)
    lower = np.char.lower(np.asarray(names, dtype=str))
    mat = np.where(lower[:, None] == lower[None, :], 1.0, np.clip(mat, 0.0, 1.0))
    np.fill_diagonal(mat, 1.0)
    return 0.5 * (mat + mat.T)


def _semantic_name_matrix(places: Sequence[Any], backend: str) -> np.ndarray:
    if backend not in VALID_SEMANTIC_BACKENDS:
        raise ValueError(
            f"backend must be one of {VALID_SEMANTIC_BACKENDS}, got {backend!r}"
        )
    names = [_valid_name(p, f"places[{i}]") for i, p in enumerate(places)]
    if backend == "tfidf" or (
        backend == "auto" and not _sentence_transformers_available()
    ):
        return _tfidf_pairwise_2doc_matrix(names)
    try:
        emb = _encode_names(names, backend=backend)
    except Exception:
        if backend == "auto":
            return _tfidf_pairwise_2doc_matrix(names)
        raise
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    normed = emb / np.where(norms == 0.0, 1.0, norms)
    mat = np.clip(normed @ normed.T, 0.0, 1.0)
    np.fill_diagonal(mat, 1.0)
    return 0.5 * (mat + mat.T)


def pairwise_matrix(
    places: Sequence[Any],
    dimension: str = "composite",
    weights: Optional[Mapping[str, float]] = None,
    semantic_backend: str = "auto",
    max_distance_km: float = 500.0,
) -> np.ndarray:
    """Compute the full N x N similarity matrix for one dimension or composite weights."""
    if not places:
        raise ValueError("places must be non-empty")
    if dimension == "semantic_name":
        return _semantic_name_matrix(places, backend=semantic_backend)
    fn_map: Dict[str, Callable[[Any, Any], float]] = {
        "geo": lambda a, b: geographic_proximity(a, b, max_distance_km=max_distance_km),
        "cat": lambda a, b: categorical_proximity(_get(a, "type"), _get(b, "type")),
        "category_tree": category_tree_similarity,
        "ling": linguistic_proximity,
        "cult": cultural_proximity,
        "composite": lambda a, b: composite_similarity(
            a,
            b,
            weights=weights,
            semantic_backend=semantic_backend,
            max_distance_km=max_distance_km,
        ),
    }
    if dimension not in fn_map:
        raise ValueError(
            f"Unknown dimension {dimension!r}; expected one of {(*VALID_DIMENSIONS, 'composite')}"
        )
    n, fn = len(places), fn_map[dimension]
    mat = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            mat[i, j] = mat[j, i] = fn(places[i], places[j])
    return mat


def pairwise_dimension_matrices(
    places: Sequence[Any],
    dimensions: Iterable[str] = (
        "geo",
        "category_tree",
        "semantic_name",
        "ling",
        "cult",
    ),
    semantic_backend: str = "auto",
    max_distance_km: float = 500.0,
) -> Dict[str, np.ndarray]:
    """Compute dictionary mapping each dimension name to its N x N similarity matrix."""
    return {
        d: pairwise_matrix(
            places,
            dimension=d,
            semantic_backend=semantic_backend,
            max_distance_km=max_distance_km,
        )
        for d in dimensions
    }
