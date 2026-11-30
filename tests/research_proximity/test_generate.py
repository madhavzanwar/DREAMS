"""Deterministic unit tests for the synthetic generator."""

from collections import Counter
import time

import numpy as np
import pytest

from dreams_app.core.extra.place_emotion_signature import (
    CHIME_DIMENSIONS,
    build_place_signature,
)
from dreams_app.core.extra.proximity_trajectory import (
    PlaceVisit,
    build_place_trajectories,
)
from research.proximity_validation.generate import (
    LEAF_TYPES,
    PLACE_TAXONOMY_TREE,
    TAXONOMY_DEPTHS,
    TAXONOMY_NODES,
    GeneratorConfig,
    export_chime_by_type,
    export_to_place_visits,
    generate_dataset,
)


def _same_type_same_city_fraction(places) -> float:
    same = total = 0
    for i in range(len(places)):
        for j in range(i + 1, len(places)):
            if places[i].type == places[j].type:
                total += 1
                same += int(places[i].city == places[j].city)
    return same / total


def test_determinism_same_and_different_seeds():
    cfg = GeneratorConfig()
    ds_a, ds_b = generate_dataset(cfg, seed=42), generate_dataset(cfg, seed=42)
    ds_other = generate_dataset(cfg, seed=99)
    assert (
        ds_a.places == ds_b.places
        and ds_a.visits == ds_b.visits
        and ds_a.effects == ds_b.effects
    )
    assert (
        ds_a.effects.category_effect != ds_other.effects.category_effect
        and ds_a.visits != ds_other.visits
    )


def test_dataset_shapes_and_place_attributes():
    ds = generate_dataset(GeneratorConfig(n_places=60, n_cities=4, n_users=40), seed=7)
    assert len(ds.places) == 60 and len({p.city for p in ds.places}) == 4
    for p in ds.places:
        assert (
            p.id.startswith("place_")
            and p.name
            and p.type in LEAF_TYPES
            and p.group in PLACE_TAXONOMY_TREE
        )
        assert -90.0 <= p.latitude <= 90.0 and -180.0 <= p.longitude <= 180.0
        assert p.language and 0 <= len(p.cultural_tags) <= 3
    assert len(ds.effects.user_effect) == 40 and len(ds.visits) > 0


def test_non_leaky_names_by_default():
    ds = generate_dataset(GeneratorConfig(n_places=45), seed=12)
    type_words = {t.replace("_", " ").lower() for t in LEAF_TYPES}
    for p in ds.places:
        assert not any(word in p.name.lower() for word in type_words)


def test_chime_vectors_sum_to_one():
    ds = generate_dataset(GeneratorConfig(), seed=11)
    for v in ds.visits:
        assert tuple(v.chime.keys()) == tuple(CHIME_DIMENSIONS)
        assert all(0.0 < val < 1.0 for val in v.chime.values())
        assert sum(v.chime.values()) == pytest.approx(1.0, abs=1e-6)


def test_taxonomy_tree_depths_and_structure():
    assert TAXONOMY_DEPTHS["root"] == 0 and TAXONOMY_NODES["root"].parent is None
    assert len(PLACE_TAXONOMY_TREE) == 5
    for grp, leaves in PLACE_TAXONOMY_TREE.items():
        assert (
            TAXONOMY_DEPTHS[grp] == 1
            and TAXONOMY_NODES[grp].parent == "root"
            and len(leaves) == 3
        )
        for leaf in leaves:
            assert TAXONOMY_DEPTHS[leaf] == 2 and TAXONOMY_NODES[leaf].parent == grp


def test_geo_category_correlation_changes_same_city_clustering():
    ds_ind = generate_dataset(
        GeneratorConfig(n_places=120, n_cities=4, geo_category_correlation=0.0), seed=5
    )
    ds_cls = generate_dataset(
        GeneratorConfig(n_places=120, n_cities=4, geo_category_correlation=1.0), seed=5
    )
    assert _same_type_same_city_fraction(ds_cls.places) == pytest.approx(1.0)
    assert 0.05 <= _same_type_same_city_fraction(ds_ind.places) <= 0.45


def test_strength_parameters_drive_between_type_and_between_place_variance():
    def _between_type_var(ds):
        by_t = {}
        for v in ds.visits:
            by_t.setdefault(v.place_type, []).append(
                [v.chime[d] for d in CHIME_DIMENSIONS]
            )
        return float(
            np.mean(np.var([np.mean(r, axis=0) for r in by_t.values()], axis=0))
        )

    def _within_type_place_var(ds):
        by_tp = {}
        for v in ds.visits:
            by_tp.setdefault(v.place_type, {}).setdefault(v.place_id, []).append(
                [v.chime[d] for d in CHIME_DIMENSIONS]
            )
        return float(
            np.mean(
                [
                    np.mean(np.var([np.mean(r, axis=0) for r in bp.values()], axis=0))
                    for bp in by_tp.values()
                    if len(bp) >= 2
                ]
            )
        )

    common = dict(
        n_places=30,
        n_users=40,
        mean_visits_per_user=12.0,
        group_strength=0.0,
        user_strength=0.0,
        noise_sd=0.25,
    )
    assert _between_type_var(
        generate_dataset(
            GeneratorConfig(**common, category_strength=2.5, place_strength=0.0), seed=5
        )
    ) > 5.0 * _between_type_var(
        generate_dataset(
            GeneratorConfig(**common, category_strength=0.0, place_strength=0.0), seed=5
        )
    )
    assert _within_type_place_var(
        generate_dataset(
            GeneratorConfig(**common, category_strength=1.0, place_strength=2.5), seed=5
        )
    ) > 3.0 * _within_type_place_var(
        generate_dataset(
            GeneratorConfig(**common, category_strength=1.0, place_strength=0.0), seed=5
        )
    )


def test_exports_validation_and_speed():
    start = time.perf_counter()
    ds = generate_dataset(GeneratorConfig(), seed=21)
    assert time.perf_counter() - start < 1.0
    pvs = export_to_place_visits(ds)
    assert len(pvs) == len(ds.visits) and all(isinstance(pv, PlaceVisit) for pv in pvs)
    trajs = build_place_trajectories(pvs)
    assert {k: v.visit_count for k, v in trajs.items()} == dict(
        Counter(v.place_type for v in ds.visits)
    )
    for pt, rows in export_chime_by_type(ds).items():
        assert build_place_signature(pt, rows).visit_count == len(rows)
    with pytest.raises(ValueError):
        GeneratorConfig(city_spread_deg=-0.1)
    with pytest.raises(ValueError):
        GeneratorConfig(horizon_days=0)
