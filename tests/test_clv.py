"""Tests for the CLV input preparation in src/clv.py (no model fitting here)."""
from __future__ import annotations

import pandas as pd
import pytest

from src import clv

OBS_END = pd.Timestamp("2011-02-10")


def test_daily_transactions_merges_same_day_invoices(clean_lines):
    daily = clv.daily_transactions(clean_lines)
    c10 = daily[daily["CustomerID"] == 10]
    assert len(c10) == 3  # 1 Jan (two invoices merged), 11 Jan, 31 Jan
    assert c10.iloc[0]["Revenue"] == pytest.approx(180.0)


def test_summary_table_by_hand(clean_lines):
    s = clv.build_clv_summary(clean_lines, OBS_END)
    # customer 10: purchase days 1 Jan, 11 Jan, 31 Jan
    assert s.loc[10, "frequency"] == 2            # 3 days - 1
    assert s.loc[10, "recency"] == 30             # 31 Jan - 1 Jan
    assert s.loc[10, "T"] == 40                   # 10 Feb - 1 Jan
    assert s.loc[10, "monetary_value"] == pytest.approx((40 + 80) / 2)  # repeat days only
    # customer 20: one-time buyer
    assert s.loc[20, "frequency"] == 0
    assert s.loc[20, "recency"] == 0
    assert s.loc[20, "T"] == 20
    assert s.loc[20, "monetary_value"] == 0


def test_summary_ignores_purchases_after_observation_end(clean_lines):
    s = clv.build_clv_summary(clean_lines, pd.Timestamp("2011-01-15"))
    assert s.loc[10, "frequency"] == 1   # only 1 Jan and 11 Jan
    assert 20 not in s.index             # first purchase after the cut-off


def test_calibration_holdout_split(clean_lines):
    cal = clv.build_calibration_holdout(clean_lines, pd.Timestamp("2011-01-15"), OBS_END)
    assert list(cal.index) == [10]                 # customer 20 appears only in holdout
    assert cal.loc[10, "frequency"] == 1
    assert cal.loc[10, "T"] == 14
    assert cal.loc[10, "frequency_holdout"] == 1   # 31 Jan
    assert cal.loc[10, "duration_holdout"] == 26   # 15 Jan -> 10 Feb


def test_model_frame_has_customer_id_column(clean_lines):
    frame = clv.to_model_frame(clv.build_clv_summary(clean_lines, OBS_END))
    assert list(frame.columns) == ["customer_id", "frequency", "recency", "T", "monetary_value"]


def test_holdout_metrics_perfect_prediction():
    cal = pd.DataFrame({"frequency": [1, 2], "T": [10, 10], "frequency_holdout": [1, 3], "duration_holdout": 10})
    m = clv.holdout_metrics(cal, pd.Series([1.0, 3.0], index=cal.index))
    assert m.mae == 0 and m.rmse == 0 and m.pct_error_total == 0
