"""Tests for src/rfm.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import rfm


def test_snapshot_is_day_after_last_purchase(clean_lines):
    assert rfm.snapshot_date(clean_lines) == pd.Timestamp("2011-02-01")


def test_compute_rfm_by_hand(clean_lines):
    out = rfm.compute_rfm(clean_lines)
    # customer 10: last purchase 31 Jan -> snapshot 1 Feb -> recency 1 day
    assert out.loc[10, "Recency"] == 1
    # 4 UNIQUE invoices (A1 has two lines but counts once)
    assert out.loc[10, "Frequency"] == 4
    assert out.loc[10, "Monetary"] == pytest.approx(100 + 50 + 30 + 40 + 80)
    # customer 20: single purchase on 21 Jan -> recency 11
    assert out.loc[20, "Recency"] == 11
    assert out.loc[20, "Frequency"] == 1
    assert out.loc[20, "Monetary"] == pytest.approx(25)


def test_rule_table_covers_grid_exactly_once():
    rfm.validate_segment_rules()  # raises if overlap / gap
    lookup = rfm.segment_lookup()
    assert len(lookup) == 25
    assert set(lookup.values()) == set(rfm.SEGMENT_ORDER)


def test_scores_and_segments_on_synthetic_customers():
    rng = np.random.default_rng(0)
    n = 200
    table = pd.DataFrame(
        {
            "Recency": rng.integers(1, 700, n),
            "Frequency": rng.choice([1, 1, 1, 2, 3, 5, 10], n),  # heavy ties
            "Monetary": rng.gamma(2, 300, n),
        },
        index=pd.Index(range(n), name="CustomerID"),
    )
    scored = rfm.assign_segments(rfm.score_rfm(table))
    for col in ["R_Score", "F_Score", "M_Score", "FM_Score"]:
        assert scored[col].between(1, 5).all()
    # equal-sized quintiles thanks to rank(method="first")
    assert scored["F_Score"].value_counts().nunique() == 1
    # Recency reversed: most recent customer gets R=5
    assert scored.loc[scored["Recency"].idxmin(), "R_Score"] == 5
    assert scored["Segment"].notna().all()


def test_specific_segment_mapping():
    lookup = rfm.segment_lookup()
    assert lookup[(5, 5)] == "Champions"
    assert lookup[(1, 5)] == "Can't Lose Them"
    assert lookup[(1, 1)] == "Lost"
    assert lookup[(5, 1)] == "New Customers"
    assert lookup[(2, 4)] == "At Risk"
