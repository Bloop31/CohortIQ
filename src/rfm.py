"""Phase 2 — RFM (Recency, Frequency, Monetary) scoring and segmentation.

* Recency   = days since the customer's last purchase (relative to a snapshot
              date one day after the last transaction in the data). LOW is good.
* Frequency = number of UNIQUE invoices (orders), not line items. HIGH is good.
* Monetary  = total revenue. HIGH is good.

Each metric is turned into a 1–5 score by quintiles (5 = best), and the
(R score, FM score) pair is mapped to a named segment through an explicit,
fully-covering rule table (:data:`SEGMENT_RULES`).
"""
from __future__ import annotations

import pandas as pd

# ---------------------------------------------------------------------------
# Segment rule table
# ---------------------------------------------------------------------------
# FM score = (F score + M score) / 2, rounded half-up -> 1..5.
# Each rule lists the R scores and FM scores it covers. Together the rules
# cover every one of the 5 x 5 = 25 (R, FM) cells EXACTLY once
# (checked by ``validate_segment_rules`` and by a unit test).
#
#            FM=1             FM=2              FM=3              FM=4            FM=5
#   R=5  New Customers    Potential Loyal.  Potential Loyal.  Champions       Champions
#   R=4  Promising        Potential Loyal.  Potential Loyal.  Champions       Champions
#   R=3  About to Sleep   Need Attention    Need Attention    Loyal Customers Loyal Customers
#   R=2  Hibernating      Hibernating       At Risk           At Risk         At Risk
#   R=1  Lost             Hibernating       At Risk           Can't Lose Them Can't Lose Them
SEGMENT_RULES: list[dict] = [
    {"segment": "Champions", "R": {4, 5}, "FM": {4, 5},
     "meaning": "Bought recently, buy often and spend the most."},
    {"segment": "Loyal Customers", "R": {3}, "FM": {4, 5},
     "meaning": "High spend & frequency, but last order is a little less recent."},
    {"segment": "Potential Loyalists", "R": {4, 5}, "FM": {2, 3},
     "meaning": "Recent customers with average frequency/spend — can be grown."},
    {"segment": "New Customers", "R": {5}, "FM": {1},
     "meaning": "Bought very recently, but only once / very little so far."},
    {"segment": "Promising", "R": {4}, "FM": {1},
     "meaning": "Fairly recent, low frequency and spend."},
    {"segment": "Need Attention", "R": {3}, "FM": {2, 3},
     "meaning": "Average on everything; recency starting to slip."},
    {"segment": "About to Sleep", "R": {3}, "FM": {1},
     "meaning": "Below-average recency, low frequency and spend."},
    {"segment": "At Risk", "R": {1, 2}, "FM": {3}, "extra": [(2, 4), (2, 5)],
     "meaning": "Used to buy a fair amount, but not for a long time."},
    {"segment": "Can't Lose Them", "R": {1}, "FM": {4, 5},
     "meaning": "Were among the best customers, have not returned for a long time."},
    {"segment": "Hibernating", "R": {2}, "FM": {1, 2}, "extra": [(1, 2)],
     "meaning": "Long since last purchase, low frequency and spend."},
    {"segment": "Lost", "R": {1}, "FM": {1},
     "meaning": "Lowest recency, frequency and spend."},
]

SEGMENT_ORDER: list[str] = [r["segment"] for r in SEGMENT_RULES]


def _rule_cells(rule: dict) -> set[tuple[int, int]]:
    """All (R, FM) cells covered by one rule."""
    cells = {(r, fm) for r in rule["R"] for fm in rule["FM"]}
    cells.update(rule.get("extra", []))
    return cells


def segment_lookup() -> dict[tuple[int, int], str]:
    """Build the {(R score, FM score): segment} lookup from :data:`SEGMENT_RULES`."""
    lookup: dict[tuple[int, int], str] = {}
    for rule in SEGMENT_RULES:
        for cell in _rule_cells(rule):
            lookup[cell] = rule["segment"]
    return lookup


def validate_segment_rules() -> None:
    """Raise ``ValueError`` unless the rules cover all 25 cells exactly once."""
    seen: dict[tuple[int, int], str] = {}
    for rule in SEGMENT_RULES:
        for cell in _rule_cells(rule):
            if cell in seen:
                raise ValueError(f"Cell {cell} assigned to both {seen[cell]} and {rule['segment']}")
            seen[cell] = rule["segment"]
    missing = {(r, fm) for r in range(1, 6) for fm in range(1, 6)} - set(seen)
    if missing:
        raise ValueError(f"Cells not covered by any rule: {sorted(missing)}")


def segment_rules_table() -> pd.DataFrame:
    """Human-readable version of the rule table (for README / notebook)."""
    rows = []
    for rule in SEGMENT_RULES:
        cells = sorted(_rule_cells(rule))
        rows.append({
            "segment": rule["segment"],
            "(R, FM) cells": ", ".join(f"({r},{fm})" for r, fm in cells),
            "meaning": rule["meaning"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# RFM computation
# ---------------------------------------------------------------------------
def snapshot_date(transactions: pd.DataFrame) -> pd.Timestamp:
    """Snapshot = (last transaction date, at midnight) + 1 day."""
    return transactions["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)


def compute_rfm(transactions: pd.DataFrame, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """Compute raw Recency / Frequency / Monetary per customer.

    Args:
        transactions: clean line-level data (CustomerID, Invoice, InvoiceDate, Revenue).
        snapshot: reference date; defaults to :func:`snapshot_date`.

    Returns:
        DataFrame indexed by CustomerID with Recency (days, int),
        Frequency (unique invoices, int) and Monetary (float).
    """
    snap = snapshot if snapshot is not None else snapshot_date(transactions)
    rfm = transactions.groupby("CustomerID").agg(
        LastPurchase=("InvoiceDate", "max"),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
    )
    rfm["Recency"] = (snap - rfm["LastPurchase"].dt.normalize()).dt.days.astype(int)
    return rfm[["Recency", "Frequency", "Monetary"]]


def score_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    """Add 1–5 quintile scores, the combined RFM code and the FM score.

    * Recency is reversed: the most recent 20% of customers get R=5.
    * Frequency has massive ties (thousands of customers with 1 order), so
      ``pd.qcut`` would fail with "Bin edges must be unique". Ranking with
      ``method="first"`` first breaks ties by order of appearance, giving
      exactly equal-sized quintiles.
    """
    out = rfm.copy()
    out["R_Score"] = pd.qcut(out["Recency"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    out["F_Score"] = pd.qcut(out["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["M_Score"] = pd.qcut(out["Monetary"], 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["RFM_Score"] = out["R_Score"].astype(str) + out["F_Score"].astype(str) + out["M_Score"].astype(str)
    # round-half-up average of F and M (e.g. F=4, M=5 -> 4.5 -> 5)
    out["FM_Score"] = (out["F_Score"] + out["M_Score"] + 1) // 2
    return out


def assign_segments(scored: pd.DataFrame) -> pd.DataFrame:
    """Map (R_Score, FM_Score) to a named segment using :data:`SEGMENT_RULES`."""
    validate_segment_rules()
    lookup = segment_lookup()
    out = scored.copy()
    keys = list(zip(out["R_Score"], out["FM_Score"]))
    out["Segment"] = pd.Categorical([lookup[k] for k in keys], categories=SEGMENT_ORDER, ordered=True)
    return out


def build_rfm(transactions: pd.DataFrame, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """Convenience wrapper: compute -> score -> segment."""
    return assign_segments(score_rfm(compute_rfm(transactions, snapshot)))


def segment_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    """Size, share of customers, share of revenue and mean R/F/M per segment."""
    total_rev = rfm["Monetary"].sum()
    out = rfm.groupby("Segment", observed=True).agg(
        Customers=("Recency", "size"),
        Revenue=("Monetary", "sum"),
        Mean_Recency=("Recency", "mean"),
        Mean_Frequency=("Frequency", "mean"),
        Mean_Monetary=("Monetary", "mean"),
    )
    out["Pct_Customers"] = 100 * out["Customers"] / out["Customers"].sum()
    out["Pct_Revenue"] = 100 * out["Revenue"] / total_rev
    cols = ["Customers", "Pct_Customers", "Revenue", "Pct_Revenue", "Mean_Recency", "Mean_Frequency", "Mean_Monetary"]
    return out[cols].sort_values("Pct_Revenue", ascending=False).round(2)
