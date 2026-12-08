"""Tests for src/cleaning.py."""
from __future__ import annotations

import pandas as pd

from src import cleaning


def test_drop_exact_duplicates_removes_identical_lines(raw_lines):
    out = cleaning.drop_exact_duplicates(raw_lines)
    assert len(out) == len(raw_lines) - 1  # rows 0 and 1 are identical


def test_drop_missing_customer(raw_lines):
    out = cleaning.drop_missing_customer(raw_lines)
    assert out["CustomerID"].notna().all()
    assert len(out) == 8


def test_split_cancellations_separates_c_invoices(raw_lines):
    purchases, cancels = cleaning.split_cancellations(raw_lines)
    assert cancels["Invoice"].tolist() == ["C1002"]
    assert not purchases["Invoice"].str.startswith("C").any()
    assert len(purchases) + len(cancels) == len(raw_lines)


def test_non_product_codes_detected_and_real_products_kept(raw_lines):
    codes = cleaning.find_non_product_codes(raw_lines)
    flagged = set(codes.loc[codes["is_non_product"], "StockCode"])
    assert {"POST", "M", "gift_0001_20"} <= flagged
    # numeric-style product codes are never candidates
    assert "85123A" not in set(codes["StockCode"])
    # a partner product with a real description is kept
    assert "DCGS0076" not in flagged


def test_remove_non_product_codes(raw_lines):
    out = cleaning.remove_non_product_codes(raw_lines, {"POST", "M"})
    assert not out["StockCode"].isin(["POST", "M"]).any()


def test_remove_non_positive_quantity_and_price(raw_lines):
    out = cleaning.remove_non_positive(raw_lines)
    assert (out["Quantity"] > 0).all() and (out["Price"] > 0).all()
    assert "C1002" not in out["Invoice"].tolist()  # negative quantity
    assert "1003" not in out["Invoice"].tolist()   # zero quantity


def test_add_revenue(raw_lines):
    out = cleaning.add_revenue(raw_lines)
    assert out.loc[0, "Revenue"] == 6 * 2.5


def test_cancellation_rate_counts_invoices():
    purchases = pd.DataFrame({"CustomerID": [1, 1, 1, 2], "Invoice": ["a", "a", "b", "c"]})
    cancels = pd.DataFrame({"CustomerID": [1, 1], "Invoice": ["Cx", "Cx"]})
    rate = cleaning.cancellation_rate_per_customer(purchases, cancels)
    # customer 1: 2 purchase invoices, 1 cancelled invoice -> 1/3
    assert abs(rate.loc[1, "cancellation_rate"] - 1 / 3) < 1e-9
    assert rate.loc[2, "cancellation_rate"] == 0


def test_full_pipeline_on_tiny_frame(raw_lines):
    res = cleaning.clean_transactions(raw_lines)
    tx = res.transactions
    # no cancellations, no non-products, no non-positive values, no missing ids
    assert not tx["Invoice"].str.startswith("C").any()
    assert not tx["StockCode"].isin(["POST", "M", "gift_0001_20"]).any()
    assert (tx["Quantity"] > 0).all()
    assert tx["CustomerID"].notna().all()
    assert "Revenue" in tx
    # funnel is monotonically non-increasing and starts at the raw count
    assert res.funnel["rows"].iloc[0] == len(raw_lines)
    assert res.funnel["rows"].is_monotonic_decreasing
    # cancellations kept aside, not lost
    assert res.cancellations["Invoice"].tolist() == ["C1002"]
