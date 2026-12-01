"""Unit tests for LPO evaluation, determinism, multi-dimension ranking, real-data checks, and sweeps."""

import csv

import numpy as np
import pytest

from research.proximity_validation.evaluate import (
    MODEL_FEATURES,
    compute_jsd_matrix,
    compute_variance_decomposition,
    emotional_distance,
    evaluate_dataset,
    evaluate_leave_both_places_out,
    iter_leave_both_places_out_subset,
    iter_leave_place_out_splits,
)
from research.proximity_validation.generate import GeneratorConfig, generate_dataset
from research.proximity_validation.lexicon_checks import (
    affect_balanced_subsample,
    affect_drop_one_bucket,
    affect_smoothing_sensitivity,
)
from research.proximity_validation.real_data_check import (
    PURE_AFFECT_LEXICON,
    build_real_taxonomy,
    evaluate_real_reviews,
    format_profile_markdown,
    load_reviews_csv,
    profile_reviews_csv,
    strip_venue_nouns_from_name,
    taxonomy_sensitivity,
    validate_lexicon_excludes_venue_nouns,
    verify_file_md5,
)
from research.proximity_validation.run_experiments import (
    format_summary_markdown,
    run_sweep,
    write_experiments_csv,
)


def test_jsd_symmetric_zero_for_identical_bounded_and_validates():
    p, q = [0.4, 0.2, 0.2, 0.1, 0.1], [0.1, 0.1, 0.5, 0.2, 0.1]
    assert emotional_distance(p, p) == 0.0
    d_pq, d_qp = emotional_distance(p, q), emotional_distance(q, p)
    assert d_pq == pytest.approx(d_qp) and 0.0 < d_pq <= 1.0
    with pytest.raises(ValueError):
        emotional_distance([-0.1, 1.1], [0.5, 0.5])
    with pytest.raises(ValueError):
        emotional_distance([0.0, 0.0], [0.5, 0.5])


def test_leave_place_out_splits_have_no_train_test_leakage():
    n_places = 10
    tri_i, tri_j = np.triu_indices(n_places, k=1)
    for held_out, train_mask, test_mask in iter_leave_place_out_splits(
        tri_i, tri_j, n_places
    ):
        assert np.sum(test_mask) == n_places - 1
        assert np.sum(train_mask) == (n_places - 1) * (n_places - 2) // 2
        assert np.all((tri_i[train_mask] != held_out) & (tri_j[train_mask] != held_out))
        assert np.all((tri_i[test_mask] == held_out) | (tri_j[test_mask] == held_out))
        assert not np.any(train_mask & test_mask)


def test_evaluation_determinism_given_seed():
    cfg = GeneratorConfig(
        n_places=24, n_users=25, mean_visits_per_user=10.0, category_strength=1.5
    )
    res_a = evaluate_dataset(
        generate_dataset(cfg, seed=42),
        min_visits=5,
        n_permutations=40,
        n_bootstrap=30,
        semantic_backend="tfidf",
        seed=42,
    )
    res_b = evaluate_dataset(
        generate_dataset(cfg, seed=42),
        min_visits=5,
        n_permutations=40,
        n_bootstrap=30,
        semantic_backend="tfidf",
        seed=42,
    )
    assert res_a == res_b


def test_eligible_places_filtered_by_min_visits():
    ds = generate_dataset(
        GeneratorConfig(n_places=20, n_users=30, mean_visits_per_user=6.0), seed=10
    )
    res_lo = evaluate_dataset(
        ds,
        min_visits=2,
        n_permutations=25,
        n_bootstrap=25,
        semantic_backend="tfidf",
        seed=10,
    )
    res_hi = evaluate_dataset(
        ds,
        min_visits=8,
        n_permutations=25,
        n_bootstrap=25,
        semantic_backend="tfidf",
        seed=10,
    )
    assert res_lo.n_eligible_places >= res_hi.n_eligible_places


def test_non_leaky_names_null_semantic_and_ranks_active_dimensions():
    cfg_lg = GeneratorConfig(
        n_places=40,
        n_cities=4,
        n_users=45,
        mean_visits_per_user=12.0,
        geo_strength=1.5,
        lang_strength=1.5,
        category_strength=0.0,
        group_strength=0.0,
        cult_strength=0.0,
        place_strength=0.0,
        user_strength=0.0,
        noise_sd=0.2,
    )
    res_lg = evaluate_dataset(
        generate_dataset(cfg_lg, seed=7),
        min_visits=5,
        n_permutations=40,
        n_bootstrap=30,
        semantic_backend="tfidf",
        seed=7,
    )
    assert res_lg.m5_weights["geo"] > res_lg.m5_weights["category_tree"]
    assert res_lg.m5_weights["ling"] > res_lg.m5_weights["cult"]
    assert res_lg.models["M2"].p_value > 0.05

    cfg_cult = GeneratorConfig(
        n_places=40,
        n_cities=4,
        n_users=45,
        mean_visits_per_user=12.0,
        geo_strength=0.0,
        lang_strength=0.0,
        category_strength=0.0,
        group_strength=0.0,
        cult_strength=1.8,
        place_strength=0.0,
        user_strength=0.0,
        noise_sd=0.2,
    )
    res_c = evaluate_dataset(
        generate_dataset(cfg_cult, seed=11),
        min_visits=5,
        n_permutations=40,
        n_bootstrap=30,
        semantic_backend="tfidf",
        seed=11,
    )
    assert (
        res_c.m5_weights["cult"] > res_c.m5_weights["geo"]
        and res_c.models["M5"].spearman > 0.2
    )


def test_m5_nnls_weights_non_negative_and_predictive():
    cfg = GeneratorConfig(
        n_places=45,
        n_cities=4,
        n_users=40,
        mean_visits_per_user=12.0,
        category_strength=2.0,
        group_strength=1.0,
        place_strength=0.0,
        user_strength=0.2,
        noise_sd=0.2,
    )
    res = evaluate_dataset(
        generate_dataset(cfg, seed=14),
        min_visits=5,
        n_permutations=30,
        n_bootstrap=30,
        semantic_backend="tfidf",
        seed=14,
        include_m5=True,
    )
    assert set(res.m5_weights) == set(MODEL_FEATURES) and all(
        w >= 0.0 for w in res.m5_weights.values()
    )
    assert res.models["M5"].spearman > 0.15 and res.models["M5"].p_value < 0.05
    assert (res.models["M4"].r2 or 0.0) > 0.1
    assert res.m5_weights["category_tree"] > res.m5_weights["geo"]


def test_ablations_identify_dominant_category_dimension():
    cfg = GeneratorConfig(
        n_places=45,
        n_cities=4,
        n_users=40,
        mean_visits_per_user=12.0,
        category_strength=2.0,
        group_strength=1.0,
        place_strength=0.0,
        user_strength=0.0,
        noise_sd=0.2,
    )
    res = evaluate_dataset(
        generate_dataset(cfg, seed=42),
        min_visits=5,
        n_permutations=30,
        n_bootstrap=25,
        semantic_backend="tfidf",
        seed=42,
    )
    assert res.ablations["category_tree"].delta_spearman < -0.05
    assert (
        res.ablations["category_tree"].delta_spearman
        < res.ablations["geo"].delta_spearman
    )


def test_zero_effect_strengths_do_not_beat_permutation_null():
    cfg = GeneratorConfig(
        n_places=24,
        n_users=30,
        mean_visits_per_user=12.0,
        category_strength=0.0,
        group_strength=0.0,
        place_strength=0.0,
        user_strength=0.0,
        noise_sd=0.5,
    )
    res = evaluate_dataset(
        generate_dataset(cfg, seed=19),
        min_visits=5,
        n_permutations=80,
        n_bootstrap=25,
        semantic_backend="tfidf",
        seed=19,
    )
    for name in ("M0", "M1", "M2", "M4", "M5"):
        assert (
            res.models[name].p_value > 0.05 and abs(res.models[name].null_mean) < 0.08
        )


def test_skipped_m5_permutation_sets_none_instead_of_fake_p_value():
    res = evaluate_dataset(
        generate_dataset(
            GeneratorConfig(n_places=24, n_users=25, mean_visits_per_user=10.0), seed=8
        ),
        min_visits=5,
        n_permutations=20,
        n_bootstrap=20,
        semantic_backend="tfidf",
        seed=8,
        permutation_include_m5=False,
    )
    assert (
        res.models["M4"].p_value is not None
        and res.models["M5"].p_value is None
        and res.models["M5"].null_mean is None
    )


def test_variance_shares_sum_to_one_and_track_place_strength():
    cfg_lo = GeneratorConfig(
        n_places=30,
        n_users=30,
        mean_visits_per_user=12.0,
        place_strength=0.0,
        noise_sd=0.2,
    )
    cfg_hi = GeneratorConfig(
        n_places=30,
        n_users=30,
        mean_visits_per_user=12.0,
        place_strength=2.0,
        noise_sd=0.2,
    )
    v_lo, v_hi = compute_variance_decomposition(
        generate_dataset(cfg_lo, seed=3)
    ), compute_variance_decomposition(generate_dataset(cfg_hi, seed=3))
    assert (
        v_lo.group_share
        + v_lo.type_within_group_share
        + v_lo.place_within_type_share
        + v_lo.residual_share
        == pytest.approx(1.0)
    )
    assert v_hi.place_within_type_share > v_lo.place_within_type_share + 0.15


def test_sweep_and_outputs_in_tmp_dir(tmp_path):
    rows = run_sweep(
        regimes=(
            (
                "null",
                {
                    "category_strength": 0.0,
                    "group_strength": 0.0,
                    "place_strength": 0.0,
                },
            ),
            ("cat", {"category_strength": 1.0}),
        ),
        seeds=(0,),
        n_permutations=20,
        n_bootstrap=20,
        min_visits=4,
        base_kwargs={"n_places": 20, "n_users": 25, "mean_visits_per_user": 10.0},
    )
    csv_file = tmp_path / "exp.csv"
    write_experiments_csv(rows, csv_file)
    with csv_file.open("r", encoding="utf-8") as h:
        assert len(list(csv.DictReader(h))) == 2
    assert "Planted Contributions" in format_summary_markdown(rows)


def test_real_data_adapter_offline_and_lexicon_excludes_nouns():
    validate_lexicon_excludes_venue_nouns()
    with pytest.raises(ValueError, match="overlaps"):
        validate_lexicon_excludes_venue_nouns({"bad": ("beach", "calm")})
    sample_rows = []
    specs = [
        (
            "Place One",
            "Religious Sites",
            "Kandy",
            "Kandy, Central Province",
            5,
            "peaceful calm serene",
        ),
        (
            "Place Two",
            "Religious Sites",
            "Anuradhapura",
            "North Central Province",
            5,
            "peaceful sacred quiet",
        ),
        (
            "Place Three",
            "National Parks",
            "Yala",
            "Southern Province",
            3,
            "amazing crowded noisy",
        ),
        (
            "Place Four",
            "National Parks",
            "Udawalawe",
            "Sabaragamuwa Province",
            3,
            "wonderful crowded",
        ),
        (
            "Place Five",
            "Museums",
            "Colombo",
            "Western Province",
            2,
            "disappointing boring",
        ),
    ]
    for name, ltype, city, loc, rating, text in specs:
        for _ in range(10):
            sample_rows.append(
                {
                    "Location_Name": name,
                    "Location_Type": ltype,
                    "Located_City": city,
                    "Location": loc,
                    "Rating": str(rating),
                    "Title": text,
                    "Text": text,
                }
            )
    out = evaluate_real_reviews(
        sample_rows, min_reviews=5, n_permutations=20, n_bootstrap=20, seed=0
    )
    assert (
        out["n_places"] == 5
        and out["variance"]["n_reviews"] == 50
        and out["rating"][0]["M1"].spearman > 0.0
    )


def test_verify_file_md5_rejects_and_deletes_corrupt_file(tmp_path):
    bad_file = tmp_path / "fake_reviews.csv"
    bad_file.write_text("Location_Name,Rating\nA,5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="MD5 mismatch"):
        verify_file_md5(bad_file)
    assert not bad_file.exists()

    bad_cache = tmp_path / "bad_cache.csv"
    bad_cache.write_text("corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="MD5 mismatch"):
        load_reviews_csv(bad_cache)
    assert not bad_cache.exists()


def test_profile_reviews_csv_measures_columns_counts_and_coords():
    rows = [
        {
            "Location_Name": "A",
            "Location_Type": "Beaches",
            "Rating": "5",
            "Title": "Nice",
            "Text": "calm sunny day",
        },
        {
            "Location_Name": "A",
            "Location_Type": "Beaches",
            "Rating": "4",
            "Title": "Good",
            "Text": "quiet",
        },
        {
            "Location_Name": "B",
            "Location_Type": "Museums",
            "Rating": "3",
            "Title": "Okay",
            "Text": "crowded hall",
        },
    ]
    prof = profile_reviews_csv(rows)
    assert prof["n_rows"] == 3 and prof["n_destinations"] == 2
    assert prof["location_types"] == {"Beaches": 2, "Museums": 1}
    assert prof["ratings"] == {"3": 1, "4": 1, "5": 1}
    assert prof["has_coordinates"] is False
    md = format_profile_markdown(prof)
    assert "not comparable to the synthetic Haversine" in md


def test_taxonomy_sensitivity_flat_and_grouped():
    from research.proximity_validation.distances import category_tree_similarity

    flat = build_real_taxonomy("flat")
    assert (
        category_tree_similarity(
            {"type": "Beaches"}, {"type": "Waterfalls"}, taxonomy=flat
        )
        == 0.0
    )
    assert (
        category_tree_similarity(
            {"type": "Beaches"}, {"type": "Beaches"}, taxonomy=flat
        )
        == 1.0
    )

    four = build_real_taxonomy("four_group")
    assert category_tree_similarity(
        {"type": "Gardens"}, {"type": "Farms"}, taxonomy=four
    ) == pytest.approx(0.5)
    assert (
        category_tree_similarity(
            {"type": "Gardens"}, {"type": "National Parks"}, taxonomy=four
        )
        == 0.0
    )

    rows = [
        {
            "Location_Name": n,
            "Location_Type": lt,
            "Located_City": c,
            "Location": l,
            "Rating": str(r),
            "Title": t,
            "Text": t,
        }
        for n, lt, c, l, r, t in (
            ("P1", "Religious Sites", "Kandy", "Central", 5, "peaceful calm"),
            (
                "P2",
                "Historic Sites",
                "Anuradhapura",
                "North Central",
                5,
                "peaceful quiet",
            ),
            ("P3", "Beaches", "Galle", "Southern", 3, "crowded noisy"),
            ("P4", "Waterfalls", "Ella", "Uva", 3, "crowded"),
            ("P5", "Gardens", "Kandy", "Central", 4, "happy"),
        )
        for _ in range(6)
    ]
    sens = taxonomy_sensitivity(
        rows, min_reviews=5, n_permutations=20, n_bootstrap=20, seed=0
    )
    assert set(sens) == {"three_group", "flat", "four_group"}


def test_strip_venue_nouns_from_name():
    assert strip_venue_nouns_from_name("Mirissa Beach") == "Mirissa"
    assert (
        strip_venue_nouns_from_name("Temple of the Sacred Tooth Relic")
        == "the Sacred Tooth Relic"
    )
    assert strip_venue_nouns_from_name("Ravana Falls") == "Ravana"
    assert strip_venue_nouns_from_name("Beach") == "unknown_place"


def test_lexicon_robustness_helpers_offline():
    rows = [
        {
            "Location_Name": n,
            "Location_Type": lt,
            "Located_City": c,
            "Location": l,
            "Rating": str(r),
            "Title": t,
            "Text": t,
        }
        for n, lt, c, l, r, t, count in (
            ("P1", "Religious Sites", "Kandy", "Central", 5, "peaceful calm serene", 8),
            (
                "P2",
                "Historic Sites",
                "Anuradhapura",
                "North Central",
                5,
                "calm quiet awe",
                6,
            ),
            ("P3", "Beaches", "Galle", "Southern", 3, "crowded noisy happy", 7),
            ("P4", "Waterfalls", "Ella", "Uva", 3, "warm welcoming joyful", 5),
            ("P5", "Gardens", "Kandy", "Central", 4, "happy delight peaceful", 6),
        )
        for _ in range(count)
    ]
    drop_res = affect_drop_one_bucket(
        rows, min_reviews=5, n_permutations=10, n_bootstrap=10, seed=0
    )
    assert set(drop_res) == set(PURE_AFFECT_LEXICON)

    bal_res = affect_balanced_subsample(rows, seed=0, n_repeats=4, min_reviews=5)
    assert bal_res["subsample_n"] == 5
    assert bal_res["n_repeats"] == 4
    assert set(bal_res["models"]) == {"M0", "M1", "M2", "M4", "M5"}

    smooth_res = affect_smoothing_sensitivity(
        rows,
        alphas=(0.1, 0.5, 1.0),
        min_reviews=5,
        n_permutations=10,
        n_bootstrap=10,
        seed=0,
    )
    assert set(smooth_res) == {0.1, 0.5, 1.0}


def test_leave_both_places_out_no_leakage_and_deterministic():
    n_places = 8
    tri_i, tri_j = np.triu_indices(n_places, k=1)
    splits = list(iter_leave_both_places_out_subset(tri_i, tri_j, max_pairs=12, seed=7))
    assert len(splits) == 12
    for idx, tr_mask, te_mask in splits:
        pi, pj = int(tri_i[idx]), int(tri_j[idx])
        assert te_mask.sum() == 1 and te_mask[idx]
        assert not np.any(tr_mask & te_mask)
        assert not np.any(tri_i[tr_mask] == pi)
        assert not np.any(tri_j[tr_mask] == pi)
        assert not np.any(tri_i[tr_mask] == pj)
        assert not np.any(tri_j[tr_mask] == pj)

    rng = np.random.default_rng(11)
    profiles = rng.dirichlet(np.ones(5), size=n_places)
    jsd = compute_jsd_matrix(profiles)
    feats = {
        "geo": rng.random(len(tri_i)),
        "category_tree": rng.random(len(tri_i)),
        "semantic_name": rng.random(len(tri_i)),
    }
    r1 = evaluate_leave_both_places_out(
        jsd,
        feats,
        feature_names=("geo", "category_tree", "semantic_name"),
        max_pairs=12,
        seed=7,
    )
    r2 = evaluate_leave_both_places_out(
        jsd,
        feats,
        feature_names=("geo", "category_tree", "semantic_name"),
        max_pairs=12,
        seed=7,
    )
    assert r1 == r2


def test_lbpo_pooled_spearman_no_fold_intercept_artifact():
    n_places = 10
    tri_i, tri_j = np.triu_indices(n_places, k=1)
    rng = np.random.default_rng(3)
    signal = rng.random(len(tri_i))
    jsd_mat = np.zeros((n_places, n_places), dtype=float)
    jsd_mat[tri_i, tri_j] = 1.0 - signal
    jsd_mat[tri_j, tri_i] = 1.0 - signal
    feats = {
        "geo": signal,
        "category_tree": rng.random(len(tri_i)) * 0.01,
        "semantic_name": rng.random(len(tri_i)) * 0.01,
    }
    res = evaluate_leave_both_places_out(
        jsd_mat,
        feats,
        feature_names=("geo", "category_tree", "semantic_name"),
        max_pairs=45,
        n_bootstrap=20,
        seed=3,
    )
    assert res["models"]["M4"]["spearman"] > 0.95
    assert res["models"]["M5"]["spearman"] > 0.95
