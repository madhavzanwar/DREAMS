"""Unit tests for proximity and similarity dimensions."""

import numpy as np
import pytest

from dreams_app.core.extra.proximity_calculator import (
    categorical_proximity,
    composite_proximity,
    normalize_geographic_distance,
)
from dreams_app.location_proximity import calculate_distance
from research.proximity_validation.distances import (
    REPO_DEFAULT_WEIGHTS,
    category_tree_similarity,
    composite_similarity,
    cultural_proximity,
    geographic_proximity,
    linguistic_proximity,
    pairwise_matrix,
    semantic_name_similarity,
)
from research.proximity_validation.generate import GeneratorConfig, generate_dataset


def _sample_places():
    return [
        {
            "id": "p0",
            "name": "St. Mary's Church",
            "type": "church",
            "latitude": 61.2176,
            "longitude": -149.8997,
            "language": "english",
            "cultural_tags": ["christian", "alaskan"],
        },
        {
            "id": "p1",
            "name": "Holy Trinity Church",
            "type": "church",
            "latitude": 47.6074,
            "longitude": -122.3257,
            "language": "english",
            "cultural_tags": ["christian", "historic"],
        },
        {
            "id": "p2",
            "name": "Al-Noor Mosque",
            "type": "mosque",
            "latitude": 45.5017,
            "longitude": -73.5673,
            "language": "french",
            "cultural_tags": ["spiritual"],
        },
        {
            "id": "p3",
            "name": "Central City Library",
            "type": "library",
            "latitude": 61.2190,
            "longitude": -149.8950,
            "language": "english",
            "cultural_tags": ["learning"],
        },
        {
            "id": "p4",
            "name": "Lisbon Hospital",
            "type": "hospital",
            "latitude": 38.7176,
            "longitude": -9.1370,
            "language": "portuguese",
            "cultural_tags": [],
        },
    ]


def test_geographic_symmetry_identity_and_range():
    mat = pairwise_matrix(_sample_places(), dimension="geo")
    assert np.allclose(mat, mat.T) and np.allclose(np.diag(mat), 1.0)
    assert np.all((mat > 0.0) & (mat <= 1.0))


def test_category_tree_wu_palmer_ordering_and_vs_repo():
    assert category_tree_similarity(
        {"type": "church"}, {"type": "church"}
    ) == pytest.approx(1.0)
    assert category_tree_similarity(
        {"type": "church"}, {"type": "mosque"}
    ) > category_tree_similarity({"type": "church"}, {"type": "library"})
    assert category_tree_similarity(
        {"type": "hospital"}, {"type": "clinic"}
    ) == pytest.approx(categorical_proximity("hospital", "clinic"))
    for a, b in (
        ("church", "mosque"),
        ("park", "garden"),
        ("library", "school"),
        ("cafe", "bar"),
    ):
        assert categorical_proximity(a, b) == 0.0
        assert category_tree_similarity({"type": a}, {"type": b}) > 0.0


def test_semantic_name_ordering_and_range():
    places = _sample_places()
    assert semantic_name_similarity(
        places[0], places[1], backend="tfidf"
    ) > semantic_name_similarity(places[0], places[3], backend="tfidf")
    mat = pairwise_matrix(places, dimension="semantic_name", semantic_backend="tfidf")
    assert (
        np.allclose(mat, mat.T)
        and np.allclose(np.diag(mat), 1.0)
        and np.all((mat >= 0.0) & (mat <= 1.0))
    )


def test_semantic_matrix_matches_pairwise_without_corpus_leakage():
    places = _sample_places()
    mat_sem = pairwise_matrix(
        places, dimension="semantic_name", semantic_backend="tfidf"
    )
    mat_comp = pairwise_matrix(
        places,
        dimension="composite",
        weights={"semantic_name": 1.0},
        semantic_backend="tfidf",
    )
    assert np.allclose(mat_sem, mat_comp, atol=1e-12)
    for i in range(len(places)):
        for j in range(i + 1, len(places)):
            assert mat_sem[i, j] == pytest.approx(
                semantic_name_similarity(places[i], places[j], backend="tfidf"),
                abs=1e-12,
            )


def test_linguistic_and_cultural_properties():
    places = _sample_places()
    ling = pairwise_matrix(places, dimension="ling")
    cult = pairwise_matrix(places, dimension="cult")
    assert np.allclose(ling, ling.T) and np.all((ling == 0.0) | (ling == 1.0))
    assert (
        np.allclose(cult, cult.T)
        and np.allclose(np.diag(cult), 1.0)
        and np.all((cult >= 0.0) & (cult <= 1.0))
    )
    assert cultural_proximity(places[4], places[4]) == 1.0


def test_composite_reproduces_repo_default_weights():
    places = _sample_places()
    for i, j in ((0, 1), (0, 2), (0, 4)):
        p1, p2 = places[i], places[j]
        geo = normalize_geographic_distance(
            calculate_distance(
                p1["latitude"], p1["longitude"], p2["latitude"], p2["longitude"]
            )
            / 1000.0
        )
        expected = composite_proximity(
            {**p1, "geo_proximity": geo},
            {**p2, "geo_proximity": geo},
            weights=REPO_DEFAULT_WEIGHTS,
        )
        assert composite_similarity(
            p1, p2, weights=REPO_DEFAULT_WEIGHTS
        ) == pytest.approx(expected, abs=1e-12)


def test_composite_renormalizes_with_missing_dimensions():
    p1 = {
        "name": "A",
        "type": "church",
        "latitude": 61.2,
        "longitude": -149.9,
        "language": "english",
        "cultural_tags": [],
    }
    p2 = {
        "name": "B",
        "type": "church",
        "latitude": 47.6,
        "longitude": -122.3,
        "language": None,
        "cultural_tags": ["christian"],
    }
    expected = (0.3 * geographic_proximity(p1, p2) + 0.4 * 1.0) / 0.7
    assert composite_similarity(
        p1, p2, weights={"geo": 0.3, "category_tree": 0.4, "ling": 0.15, "cult": 0.15}
    ) == pytest.approx(expected)


def test_composite_rejects_string_cultural_tags():
    valid = _sample_places()[0]
    with pytest.raises(ValueError, match="cultural_tags"):
        composite_similarity({**valid, "cultural_tags": "christian"}, valid)


def test_invalid_inputs_raise_clear_errors():
    valid = _sample_places()[0]
    with pytest.raises(ValueError):
        geographic_proximity({**valid, "latitude": 120.0}, valid)
    with pytest.raises(ValueError):
        category_tree_similarity({"type": "spaceship"}, valid)
    with pytest.raises(ValueError):
        semantic_name_similarity(valid, valid, backend="nonexistent")
    with pytest.raises(ValueError):
        linguistic_proximity({"language": ""}, valid)
    with pytest.raises(ValueError):
        cultural_proximity({"cultural_tags": None}, valid)
    with pytest.raises(ValueError):
        composite_similarity(valid, valid, weights={"bogus": 1.0})
    with pytest.raises(ValueError):
        composite_similarity(valid, valid, weights={"geo": -0.5})
    with pytest.raises(ValueError):
        pairwise_matrix([])
    with pytest.raises(ValueError):
        pairwise_matrix([valid], dimension="unknown_dim")


def test_semantic_auto_fallback_handles_missing_package(monkeypatch):
    ds = generate_dataset(GeneratorConfig(n_places=8, n_users=5), seed=4)
    assert pairwise_matrix(
        ds.places[:5],
        dimension="composite",
        weights={"category_tree": 0.5, "ling": 0.5},
    ).shape == (5, 5)
    monkeypatch.setattr(
        "research.proximity_validation.distances._sentence_transformers_available",
        lambda: False,
    )
    assert semantic_name_similarity(
        _sample_places()[0], _sample_places()[1], backend="auto"
    ) == pytest.approx(
        semantic_name_similarity(
            _sample_places()[0], _sample_places()[1], backend="tfidf"
        )
    )
