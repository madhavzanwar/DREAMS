"""Unit tests for baseline proximity and signature reproduction."""

from copy import deepcopy

import numpy as np
import pytest

from dreams_app.core.extra.place_emotion_signature import chime_proximity
from research.proximity_validation.baseline import (
    CATEGORY_ONLY_WEIGHTS,
    GEO_ONLY_WEIGHTS,
    build_baseline_places,
    build_baseline_visits,
    build_instance_signatures,
    build_type_signatures,
    compute_proximity_matrix,
    get_signature_for_place,
)


def test_matrices_are_symmetric():
    places = build_baseline_places()
    for weights in (None, GEO_ONLY_WEIGHTS, CATEGORY_ONLY_WEIGHTS):
        mat = compute_proximity_matrix(places, weights=weights)
        assert mat.shape == (len(places), len(places))
        assert np.allclose(mat, mat.T)
    assert 0.4 < compute_proximity_matrix(places)[0, 8] < 0.5


def test_matrix_diagonals_equal_one():
    places = build_baseline_places()
    for weights in (None, GEO_ONLY_WEIGHTS, CATEGORY_ONLY_WEIGHTS):
        assert np.allclose(
            np.diag(compute_proximity_matrix(places, weights=weights)), 1.0
        )


def test_geo_only_matrix_depends_only_on_coordinates():
    places = build_baseline_places()
    base = compute_proximity_matrix(places, weights=GEO_ONLY_WEIGHTS)
    mutated = deepcopy(places)
    for i, p in enumerate(mutated):
        p["type"], p["language"], p["cultural_tags"] = f"t_{i}", f"l_{i}", [f"tag_{i}"]
    assert np.allclose(
        base, compute_proximity_matrix(mutated, weights=GEO_ONLY_WEIGHTS)
    )

    shifted = deepcopy(places)
    shifted[0]["latitude"], shifted[0]["longitude"] = 0.0, 0.0
    assert not np.allclose(
        base, compute_proximity_matrix(shifted, weights=GEO_ONLY_WEIGHTS)
    )


def test_category_only_matrix_depends_only_on_type():
    places = build_baseline_places()
    base = compute_proximity_matrix(places, weights=CATEGORY_ONLY_WEIGHTS)
    mutated = deepcopy(places)
    for i, p in enumerate(mutated):
        p["latitude"], p["longitude"] = float((i * 13) % 80 - 40), float(
            (i * 29) % 160 - 80
        )
        p["language"], p["cultural_tags"] = f"l_{i}", [f"tag_{i}"]
    assert np.allclose(
        base, compute_proximity_matrix(mutated, weights=CATEGORY_ONLY_WEIGHTS)
    )

    retyped = deepcopy(places)
    retyped[0]["type"] = "park"
    assert not np.allclose(
        base, compute_proximity_matrix(retyped, weights=CATEGORY_ONLY_WEIGHTS)
    )


def test_same_type_places_get_identical_type_signature_despite_visit_differences():
    places, visits = build_baseline_places(), build_baseline_visits()
    type_sigs, inst_sigs = build_type_signatures(visits), build_instance_signatures(
        visits
    )
    churches = [p for p in places if p["type"] == "church"]
    sig_a, sig_b = get_signature_for_place(
        churches[0], type_sigs
    ), get_signature_for_place(churches[1], type_sigs)
    assert sig_a == sig_b and chime_proximity(sig_a, sig_b) == pytest.approx(1.0)
    assert (
        inst_sigs["anc_church_recovery"].chime_vector["Hope"]
        > inst_sigs["sea_church_grief"].chime_vector["Hope"] + 0.5
    )
    assert (
        chime_proximity(inst_sigs["anc_church_recovery"], inst_sigs["sea_church_grief"])
        < 1.0
    )
