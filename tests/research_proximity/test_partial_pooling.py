"""Unit tests for within-place partial pooling vs. place_type baseline."""

import numpy as np

from research.proximity_validation.partial_pooling import (
    evaluate_partial_pooling,
    run_synthetic_partial_pooling,
)


def test_partial_pooling_beats_type_when_places_differ():
    rng = np.random.default_rng(7)
    obs = {}
    ptypes = {}
    for idx in range(12):
        pid = f"p{idx}"
        ptypes[pid] = "church" if idx < 6 else "park"
        center = (
            np.array([0.85, 0.05, 0.05, 0.025, 0.025])
            if idx % 2 == 0
            else np.array([0.05, 0.85, 0.05, 0.025, 0.025])
        )
        obs[pid] = rng.dirichlet(center * 40.0, size=24)

    rows = evaluate_partial_pooling(
        obs,
        ptypes,
        n_obs_grid=(1, 10),
        m_values=(5.0,),
        min_visits_per_place=20,
        n_splits=5,
        n_bootstrap=50,
        seed=0,
    )
    by_key = {(r["n_obs"], r["model"]): r for r in rows}
    assert by_key[(10, "place_only")]["delta_vs_type"] > 0.1
    assert by_key[(10, "pooled_m5")]["delta_vs_type"] > 0.1


def test_synthetic_partial_pooling_zero_vs_nonzero_place_strength():
    synth = run_synthetic_partial_pooling(seed=1)
    r0 = {(r["n_obs"], r["model"]): r for r in synth["place_strength=0.0"]}
    r1 = {(r["n_obs"], r["model"]): r for r in synth["place_strength=1.0"]}
    assert r0[(1, "place_only")]["delta_vs_type"] < 0.0
    assert r0[(1, "pooled_m10")]["mean_jsd"] < r0[(1, "place_only")]["mean_jsd"]
    assert r1[("half", "pooled_m5")]["ci_low"] > 0.0
