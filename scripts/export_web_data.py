"""Export the precomputed outputs in reports/outputs/ to compact JSON for the
static web dashboard in web/ (deployed on Vercel).

    python scripts/export_web_data.py

Only pandas + the standard library are used, and nothing is recomputed: every
number shown on the website comes straight from reports/outputs/. Re-run this
after `python run_all.py` (run_all.py already calls it as its last step).

Files written to web/data/:
    summary.json    headline KPIs, CLV metrics, palette, segment colours, rule grid, actions
    overview.json   monthly revenue, Pareto curve, top countries, cleaning funnel
    rfm.json        RFM segment summary
    clusters.json   k-selection table, cluster profiles
    clv.json        holdout validation by frequency group, CLV deciles
    actions.json    segment action plan, priority retention list
    customers.json  {CustomerID: compact record} for the Customer Lookup tab
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402  (pandas-only module)
from src.actions import PRIORITY_ACTION, SEGMENT_ACTIONS  # noqa: E402
from src.rfm import SEGMENT_ORDER, segment_lookup  # noqa: E402

OUT = config.OUTPUTS_DIR


def _clean(obj):
    """Recursively make an object JSON-safe (no NaN/inf, numpy -> python)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item"):  # numpy scalar
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _records(df: pd.DataFrame, decimals: dict[str, int] | None = None) -> list[dict]:
    """DataFrame -> list of dicts with per-column rounding."""
    df = df.copy()
    for col, d in (decimals or {}).items():
        df[col] = df[col].astype(float).round(d)
    return _clean(df.to_dict(orient="records"))


def _write(name: str, payload) -> Path:
    """Write compact JSON (no spaces) to web/data/<name>."""
    config.WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = config.WEB_DATA_DIR / name
    path.write_text(json.dumps(_clean(payload), separators=(",", ":"), allow_nan=False, ensure_ascii=False),
                    encoding="utf-8")
    return path


def export_summary() -> dict:
    headline = json.loads((OUT / "headline_metrics.json").read_text(encoding="utf-8"))
    clv_metrics = json.loads((OUT / "clv_metrics.json").read_text(encoding="utf-8"))
    lookup = segment_lookup()
    grid = [[lookup[(r, fm)] for fm in range(1, 6)] for r in range(5, 0, -1)]  # rows R=5..1
    return {
        "headline": headline,
        "clv": {k: clv_metrics[k] for k in ("holdout", "calibration_end", "observation_end", "holdout_days",
                                             "bgnbd_params_full", "gamma_gamma_params",
                                             "freq_monetary_pearson_r", "n_fit_customers", "n_gg_fit_customers")},
        "theme": {"palette": config.PALETTE, "bg": config.BG_COLOR, "text": config.TEXT_COLOR,
                  "text_secondary": config.TEXT_SECONDARY, "grid": config.GRID_COLOR,
                  "sequential": config.SEQUENTIAL},
        "segment_order": SEGMENT_ORDER,
        "segment_family": config.SEGMENT_FAMILY,
        "family_color": config.FAMILY_COLOR,
        "rule_grid": {"rows_R": [5, 4, 3, 2, 1], "cols_FM": [1, 2, 3, 4, 5], "cells": grid},
        "segment_actions": SEGMENT_ACTIONS,
        "priority_action": PRIORITY_ACTION,
    }


def export_overview(scores: pd.DataFrame) -> dict:
    monthly = pd.read_csv(OUT / "monthly_revenue.csv")
    monthly["Month"] = monthly["Month"].str[:7]  # "2009-12"
    countries = pd.read_csv(OUT / "country_revenue.csv").head(10)
    funnel = pd.read_csv(OUT / "cleaning_funnel.csv")

    # Pareto curve sampled at every 1% of customers (101 points instead of 5,852)
    m = scores["Monetary"].sort_values(ascending=False).reset_index(drop=True)
    cum = 100 * m.cumsum() / m.sum()
    n = len(m)
    pareto = [{"pct_customers": 0, "pct_revenue": 0.0}]
    for pct in range(1, 101):
        idx = max(0, math.ceil(pct / 100 * n) - 1)
        pareto.append({"pct_customers": pct, "pct_revenue": round(float(cum.iloc[idx]), 2)})

    return {
        "monthly": _records(monthly[["Month", "Revenue", "Orders", "Customers"]], {"Revenue": 2}),
        "pareto": pareto,
        "countries": _records(countries, {"Revenue": 2}),
        "funnel": _records(funnel[["step", "rows", "rows_removed", "pct_of_raw", "customers"]], {"pct_of_raw": 2}),
    }


def export_rfm() -> dict:
    s = pd.read_csv(OUT / "rfm_segment_summary.csv")
    return {"segments": _records(s, {c: 2 for c in s.columns if c not in ("Segment", "Customers")})}


def export_clusters() -> dict:
    ev = pd.read_csv(OUT / "kmeans_evaluation.csv")
    prof = pd.read_csv(OUT / "cluster_profile.csv")
    return {
        "evaluation": _records(ev, {"inertia": 1, "silhouette": 4}),
        "profile": _records(prof, {c: 2 for c in prof.columns if c.startswith(("Mean_", "Pct_", "Revenue"))}),
    }


def export_clv() -> dict:
    val = pd.read_csv(OUT / "clv_validation_by_frequency.csv", dtype={"calibration_frequency": str})
    deciles = json.loads((OUT / "clv_metrics.json").read_text(encoding="utf-8"))["deciles"]
    return {
        "validation": _records(val, {"actual": 4, "predicted": 4}),
        "deciles": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()} for d in deciles],
    }


def export_actions() -> dict:
    plan = pd.read_csv(OUT / "segment_action_plan.csv")
    prio = pd.read_csv(OUT / "priority_retention_list.csv")
    return {
        "plan": _records(plan, {"Pct_Revenue": 1, "Avg_CLV_12m": 0, "Pct_CLV": 1, "Avg_P_Alive": 3}),
        "priority": _records(prio, {"Monetary": 2, "P_Alive": 4, "CLV_12m": 2, "CLV_if_Retained": 2}),
    }


def export_customers(scores: pd.DataFrame) -> dict:
    """{CustomerID: record}. Short keys keep the file small (~5.9k customers).

    The recommended action is NOT stored per customer (it would repeat the same
    11 sentences thousands of times): the site rebuilds it from ``seg`` and
    ``pri`` exactly as src/actions.assign_customer_actions does. We assert that
    rule here so the website can never disagree with customer_scores.csv.
    """
    expected = scores.apply(
        lambda r: PRIORITY_ACTION if r["Priority_Retention"] else SEGMENT_ACTIONS[r["Segment"]]["action"], axis=1)
    mismatch = (expected != scores["Recommended_Action"]).sum()
    if mismatch:
        raise ValueError(f"{mismatch} customers have an action that differs from the segment/priority rule")

    out = {}
    for r in scores.itertuples(index=False):
        out[str(int(r.CustomerID))] = {
            "seg": r.Segment,
            "cl": r.Cluster_Name,
            "r": int(r.Recency),
            "f": int(r.Frequency),
            "m": round(float(r.Monetary), 2),
            "rfm": str(r.RFM_Score),
            "pa": round(float(r.P_Alive), 4),
            "e90": round(float(r.Exp_Purchases_90d), 3),
            "e365": round(float(r.Exp_Purchases_365d), 3),
            "sp": round(float(r.Exp_Spend), 2),
            "clv": round(float(r.CLV_12m), 2),
            "dec": int(r.CLV_Decile),
            "pri": int(bool(r.Priority_Retention)),
            "out": int(bool(r.is_outlier)),
        }
    return out


def main() -> None:
    scores = pd.read_csv(OUT / "customer_scores.csv", dtype={"RFM_Score": str})
    written = [
        _write("summary.json", export_summary()),
        _write("overview.json", export_overview(scores)),
        _write("rfm.json", export_rfm()),
        _write("clusters.json", export_clusters()),
        _write("clv.json", export_clv()),
        _write("actions.json", export_actions()),
        _write("customers.json", export_customers(scores)),
    ]
    for p in written:
        print(f"{p.relative_to(ROOT).as_posix():32s} {p.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
