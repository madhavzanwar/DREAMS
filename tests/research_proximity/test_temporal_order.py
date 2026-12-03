"""Unit tests for elapsed-time slope vs visit-index slope and chronological pooling."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from research.proximity_validation.temporal_order import (
    evaluate_chronological_pooling,
    index_vs_elapsed_days_slope,
)


def test_index_vs_elapsed_days_slope_distinguishes_bursty_cadence():
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    # 3 rapid visits on day 0-2, then 1 visit 90 days later with score rising linearly by day
    timestamps = [
        t0,
        t0 + timedelta(days=1),
        t0 + timedelta(days=2),
        t0 + timedelta(days=90),
    ]
    values = [0.2, 0.21, 0.22, 0.80]
    s_idx, s_30d = index_vs_elapsed_days_slope(values, timestamps)
    assert s_idx > 0.1 and s_30d == pytest.approx(0.20, abs=0.02)


def test_chronological_pooling_runs_and_beats_type_on_stable_distinct_places():
    t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    dated = {}
    ptypes = {}
    for p in range(6):
        pid = f"p{p}"
        ptypes[pid] = "church"
        vec = (
            np.array([1.0, 0.0, 0.0, 0.0, 0.0])
            if p % 2 == 0
            else np.array([0.0, 0.0, 0.0, 0.0, 1.0])
        )
        dated[pid] = [
            (t0 + timedelta(days=10 * k), vec.copy(), vec.copy()) for k in range(20)
        ]
    res = {
        r["model"]: r
        for r in evaluate_chronological_pooling(dated, ptypes, target_idx=1)
    }
    assert res["pooled_m10"]["delta_vs_type"] > 0.1
    assert res["pooled_m10_recency"]["delta_vs_type"] > 0.1
