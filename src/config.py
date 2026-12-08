"""Central configuration for CohortIQ.

Every path, date and constant used anywhere in the project lives here, so that
changing (for example) the calibration cut-off only requires editing one line.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# config.py lives in <root>/src/, so the project root is two levels up.
ROOT_DIR: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"

REPORTS_DIR: Path = ROOT_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
OUTPUTS_DIR: Path = REPORTS_DIR / "outputs"
NOTEBOOKS_DIR: Path = ROOT_DIR / "notebooks"

# Raw / cached data files
DATA_URL: str = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
RAW_ZIP: Path = RAW_DIR / "online_retail_ii.zip"
RAW_XLSX: Path = RAW_DIR / "online_retail_II.xlsx"
RAW_PARQUET: Path = PROCESSED_DIR / "online_retail_raw.parquet"
CLEAN_PARQUET: Path = PROCESSED_DIR / "transactions_clean.parquet"
CANCELLATIONS_PARQUET: Path = PROCESSED_DIR / "cancellations.parquet"
CUSTOMER_FLAGS_PARQUET: Path = PROCESSED_DIR / "customer_flags.parquet"

# Output tables (small, committed to git so the Streamlit app works out of the box)
CLEANING_FUNNEL_CSV: Path = OUTPUTS_DIR / "cleaning_funnel.csv"
REMOVED_CODES_CSV: Path = OUTPUTS_DIR / "removed_stockcodes.csv"
RFM_CSV: Path = OUTPUTS_DIR / "rfm.csv"
RFM_SUMMARY_CSV: Path = OUTPUTS_DIR / "rfm_segment_summary.csv"
CLUSTER_EVAL_CSV: Path = OUTPUTS_DIR / "kmeans_evaluation.csv"
CLUSTER_PROFILE_CSV: Path = OUTPUTS_DIR / "cluster_profile.csv"
CLUSTERS_CSV: Path = OUTPUTS_DIR / "clusters.csv"
CLV_CSV: Path = OUTPUTS_DIR / "clv.csv"
CLV_VALIDATION_CSV: Path = OUTPUTS_DIR / "clv_validation_by_frequency.csv"
CLV_METRICS_JSON: Path = OUTPUTS_DIR / "clv_metrics.json"
MONTHLY_REVENUE_CSV: Path = OUTPUTS_DIR / "monthly_revenue.csv"
COUNTRY_REVENUE_CSV: Path = OUTPUTS_DIR / "country_revenue.csv"
ACTION_PLAN_CSV: Path = OUTPUTS_DIR / "segment_action_plan.csv"
PRIORITY_RETENTION_CSV: Path = OUTPUTS_DIR / "priority_retention_list.csv"
CUSTOMER_SCORES_CSV: Path = OUTPUTS_DIR / "customer_scores.csv"
HEADLINE_METRICS_JSON: Path = OUTPUTS_DIR / "headline_metrics.json"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Data / cleaning constants
# ---------------------------------------------------------------------------
EXCEL_SHEETS: tuple[str, str] = ("Year 2009-2010", "Year 2010-2011")

# Canonical column names used everywhere downstream
COLUMN_MAP: dict[str, str] = {
    "Invoice": "Invoice",
    "StockCode": "StockCode",
    "Description": "Description",
    "Quantity": "Quantity",
    "InvoiceDate": "InvoiceDate",
    "Price": "Price",
    "Customer ID": "CustomerID",
    "Country": "Country",
}

# Customers whose total revenue is above this percentile are flagged as
# "extreme wholesale". They stay in RFM/clustering but are excluded from the
# CLV model fit (they would distort the Gamma-Gamma spend distribution).
OUTLIER_REVENUE_PERCENTILE: float = 0.995

# ---------------------------------------------------------------------------
# CLV constants
# ---------------------------------------------------------------------------
# Calibration period ends here; the 6 months after it are the holdout.
CALIBRATION_END: pd.Timestamp = pd.Timestamp("2011-06-09")
OBSERVATION_END: pd.Timestamp = pd.Timestamp("2011-12-09")

CLV_HORIZON_MONTHS: int = 12
MONTHLY_DISCOUNT_RATE: float = 0.01
PREDICTION_HORIZONS_DAYS: tuple[int, int] = (90, 365)

# ---------------------------------------------------------------------------
# Plot style
# ---------------------------------------------------------------------------
FIG_DPI: int = 160
# Colour-blind-checked categorical palette (dark-surface steps), used in this
# FIXED order everywhere: slot 1 = blue, slot 2 = orange, slot 3 = aqua, ...
PALETTE: list[str] = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"]
ACCENT = PALETTE[0]
ACCENT_2 = PALETTE[1]
ACCENT_3 = PALETTE[2]
ACCENT_4 = PALETTE[3]
MUTED_BAR = "#4a4a46"   # de-emphasised bars next to a highlighted one
BG_COLOR = "#1a1a19"    # figure / chart surface
PANEL_COLOR = "#1a1a19"
TEXT_COLOR = "#f0efec"
TEXT_SECONDARY = "#c3c2b7"
GRID_COLOR = "#33332f"
# Sequential ramp for heatmaps on a dark surface: near-zero recedes into the
# background, large values are bright.
SEQUENTIAL: list[str] = ["#1f2a3a", "#104281", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb"]

# RFM segments are grouped into 4 "health families" so a chart with 11 segments
# needs only 4 colours (never more than the palette can keep apart). Shared by
# the matplotlib figures and the static web dashboard.
SEGMENT_FAMILY: dict[str, str] = {
    "Champions": "Best", "Loyal Customers": "Best",
    "Potential Loyalists": "Growing", "New Customers": "Growing", "Promising": "Growing",
    "Need Attention": "Slipping", "About to Sleep": "Slipping", "At Risk": "Slipping",
    "Can't Lose Them": "Slipping",
    "Hibernating": "Gone", "Lost": "Gone",
}
FAMILY_COLOR: dict[str, str] = {
    "Best": PALETTE[0], "Growing": PALETTE[2], "Slipping": PALETTE[1], "Gone": "#6b6a64",
}

# Static web dashboard (deployed on Vercel)
WEB_DIR: Path = ROOT_DIR / "web"
WEB_DATA_DIR: Path = WEB_DIR / "data"


def ensure_dirs() -> None:
    """Create every output directory the pipeline writes to (idempotent)."""
    for d in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR, OUTPUTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
