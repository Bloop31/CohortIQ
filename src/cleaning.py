"""Phase 1 — cleaning the raw Online Retail II transactions.

Design principles
-----------------
* Every step is a small pure function ``DataFrame -> DataFrame`` so it can be
  unit-tested on a tiny hand-made frame.
* Every step's row count is recorded in a :class:`CleaningFunnel`, which becomes
  the "cleaning funnel" table in the README. Nothing is dropped silently.
* Cancellations are not thrown away: they are kept in a separate frame and
  turned into a per-customer ``cancellation_rate`` feature.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import pandas as pd

from src import config

logger = logging.getLogger(__name__)

# Descriptions that identify a line as a service / accounting entry rather than
# a physical product. Used together with the StockCode pattern (see below).
NON_PRODUCT_DESCRIPTION_PATTERN = re.compile(
    r"POSTAGE|CARRIAGE|MANUAL|DISCOUNT|SAMPLES|BANK CHARGE|ADJUST|AMAZON FEE|"
    r"COMMISSION|TEST PRODUCT|GIFT VOUCHER|PADS TO MATCH|BAD DEBT|^EBAY$|^UPDATE$",
    flags=re.IGNORECASE,
)

# A "real" product StockCode starts with 5 digits, optionally followed by
# letters (e.g. 85123A, 79323P). Anything else is a *candidate* non-product.
PRODUCT_CODE_PATTERN = re.compile(r"^\d{5}")


# ---------------------------------------------------------------------------
# Funnel bookkeeping
# ---------------------------------------------------------------------------
@dataclass
class CleaningFunnel:
    """Collects (step name, row count, customer count) after each cleaning step."""

    steps: list[dict] = field(default_factory=list)

    def log(self, step: str, df: pd.DataFrame) -> None:
        """Record the state of ``df`` after ``step`` and log it."""
        n_rows = len(df)
        prev = self.steps[-1]["rows"] if self.steps else n_rows
        n_customers = int(df["CustomerID"].nunique()) if "CustomerID" in df else None
        self.steps.append(
            {
                "step": step,
                "rows": n_rows,
                "rows_removed": prev - n_rows,
                "pct_removed_vs_previous": round(100 * (prev - n_rows) / prev, 2) if prev else 0.0,
                "customers": n_customers,
            }
        )
        logger.info("%-45s rows=%10s  removed=%9s", step, f"{n_rows:,}", f"{prev - n_rows:,}")

    def to_frame(self) -> pd.DataFrame:
        """Return the funnel as a DataFrame (one row per step)."""
        df = pd.DataFrame(self.steps)
        df["pct_of_raw"] = (100 * df["rows"] / df["rows"].iloc[0]).round(2)
        return df


# ---------------------------------------------------------------------------
# Individual cleaning steps
# ---------------------------------------------------------------------------
def drop_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that are identical across every business column.

    ``SourceSheet`` is ignored because the two Excel sheets overlap by a few
    days (December 2010) and the same line can appear in both.
    """
    business_cols = [c for c in df.columns if c != "SourceSheet"]
    return df.drop_duplicates(subset=business_cols).reset_index(drop=True)


def drop_missing_customer(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with no CustomerID (guest checkouts cannot be segmented)."""
    return df[df["CustomerID"].notna()].reset_index(drop=True)


def is_cancellation(df: pd.DataFrame) -> pd.Series:
    """Boolean mask: invoice numbers starting with 'C' are cancellations."""
    return df["Invoice"].astype(str).str.upper().str.startswith("C")


def split_cancellations(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the frame into (purchases, cancellations).

    Returns:
        purchases: rows whose Invoice does NOT start with 'C'.
        cancellations: rows whose Invoice starts with 'C' (kept for features).
    """
    mask = is_cancellation(df)
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


def find_non_product_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Detect StockCodes that are services/fees/adjustments, not products.

    Two-stage rule (programmatic, not a hard-coded list):

    1. **Candidate**: the code does not start with 5 digits (``POST``, ``DOT``,
       ``M``, ``C2``, ``gift_0001_20``, ``DCGS0058`` ...).
    2. **Confirmed non-product** if the candidate's most common description
       matches a service keyword (postage, manual, discount, fee, test,
       voucher ...) **or** the code is 1–2 characters long (``M``, ``D``,
       ``S``, ``B``, ``C2``) **or** it has no description at all.

    Candidates that fail stage 2 (e.g. ``DCGS0076 SUNJAR LED NIGHT LIGHT``)
    are genuine products sold via a partner channel and are kept.

    Returns:
        One row per StockCode with columns StockCode, description, n_rows,
        is_non_product, reason — so the decision is auditable.
    """
    codes = df["StockCode"].astype(str)
    cand = df[~codes.str.match(PRODUCT_CODE_PATTERN)]
    if cand.empty:
        return pd.DataFrame(columns=["StockCode", "description", "n_rows", "is_non_product", "reason"])

    def _mode(s: pd.Series) -> str | None:
        s = s.dropna()
        return str(s.mode().iloc[0]) if not s.empty else None

    summary = (
        cand.groupby("StockCode")
        .agg(description=("Description", _mode), n_rows=("StockCode", "size"))
        .reset_index()
    )

    reasons = []
    for code, desc in zip(summary["StockCode"], summary["description"]):
        if desc is not None and NON_PRODUCT_DESCRIPTION_PATTERN.search(desc):
            reasons.append("service keyword in description")
        elif len(code) <= 2:
            reasons.append("very short code (manual/discount/sample)")
        elif desc is None:
            reasons.append("no description")
        else:
            reasons.append("")  # looks like a real product -> keep
    summary["reason"] = reasons
    summary["is_non_product"] = summary["reason"] != ""
    return summary.sort_values("n_rows", ascending=False).reset_index(drop=True)


def remove_non_product_codes(df: pd.DataFrame, non_product_codes: list[str] | set[str]) -> pd.DataFrame:
    """Remove rows whose StockCode is in ``non_product_codes``."""
    return df[~df["StockCode"].astype(str).isin(set(non_product_codes))].reset_index(drop=True)


def remove_non_positive(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows with Quantity > 0 AND Price > 0."""
    return df[(df["Quantity"] > 0) & (df["Price"] > 0)].reset_index(drop=True)


def add_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with ``Revenue = Quantity * Price``."""
    out = df.copy()
    out["Revenue"] = out["Quantity"] * out["Price"]
    return out


def cancellation_rate_per_customer(purchases: pd.DataFrame, cancellations: pd.DataFrame) -> pd.DataFrame:
    """Per-customer cancellation behaviour.

    ``cancellation_rate = cancelled invoices / (purchase invoices + cancelled invoices)``

    Counting *invoices* (not lines) avoids over-weighting customers who cancel
    one big basket.

    Returns:
        DataFrame indexed by CustomerID with n_purchase_invoices,
        n_cancel_invoices and cancellation_rate (0 for customers who never cancel).
    """
    n_buy = purchases.groupby("CustomerID")["Invoice"].nunique().rename("n_purchase_invoices")
    n_can = cancellations.groupby("CustomerID")["Invoice"].nunique().rename("n_cancel_invoices")
    out = pd.concat([n_buy, n_can], axis=1).fillna(0).astype(int)
    out["cancellation_rate"] = out["n_cancel_invoices"] / (out["n_purchase_invoices"] + out["n_cancel_invoices"])
    out.index.name = "CustomerID"
    return out


def flag_outlier_customers(
    transactions: pd.DataFrame, percentile: float = config.OUTLIER_REVENUE_PERCENTILE
) -> pd.DataFrame:
    """Flag extreme (wholesale-like) customers by total revenue.

    We *flag*, we do not drop: these customers are real and important for RFM,
    but their enormous order values would dominate the Gamma-Gamma spend model,
    so they are excluded from the CLV *fit* only.

    Returns:
        DataFrame indexed by CustomerID with total_revenue and is_outlier.
    """
    total = transactions.groupby("CustomerID")["Revenue"].sum().rename("total_revenue")
    threshold = total.quantile(percentile)
    out = total.to_frame()
    out["is_outlier"] = out["total_revenue"] > threshold
    out.attrs["threshold"] = float(threshold)
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
@dataclass
class CleaningResult:
    """Everything produced by :func:`clean_transactions`."""

    transactions: pd.DataFrame
    cancellations: pd.DataFrame
    funnel: pd.DataFrame
    removed_codes: pd.DataFrame
    customer_flags: pd.DataFrame
    missing_customer_pct: float
    outlier_threshold: float


def clean_transactions(raw: pd.DataFrame) -> CleaningResult:
    """Run the full Phase-1 cleaning pipeline on the raw, concatenated data.

    Order of operations matters:
    duplicates -> missing CustomerID -> split cancellations -> non-product codes
    -> non-positive quantity/price -> revenue -> outlier flags.
    """
    funnel = CleaningFunnel()
    df = raw.copy()
    funnel.log("0. Raw (both sheets concatenated)", df)

    df = drop_exact_duplicates(df)
    funnel.log("1. Drop exact duplicate rows", df)

    before = len(df)
    df = drop_missing_customer(df)
    missing_pct = 100 * (before - len(df)) / before
    funnel.log("2. Drop rows with missing CustomerID", df)
    logger.info("   -> %.2f%% of rows had no CustomerID", missing_pct)

    df, cancellations = split_cancellations(df)
    funnel.log("3. Remove cancellations (Invoice starts with 'C')", df)

    removed_codes = find_non_product_codes(pd.concat([df, cancellations]))
    non_product = set(removed_codes.loc[removed_codes["is_non_product"], "StockCode"])
    df = remove_non_product_codes(df, non_product)
    cancellations = remove_non_product_codes(cancellations, non_product)
    funnel.log("4. Remove non-product StockCodes", df)

    df = remove_non_positive(df)
    funnel.log("5. Remove Quantity <= 0 or Price <= 0", df)

    df = add_revenue(df)
    df["CustomerID"] = df["CustomerID"].astype("int64")
    cancellations["CustomerID"] = cancellations["CustomerID"].astype("int64")

    flags = flag_outlier_customers(df)
    threshold = flags.attrs["threshold"]
    flags = flags.join(cancellation_rate_per_customer(df, cancellations), how="left")
    flags[["n_purchase_invoices", "n_cancel_invoices"]] = flags[["n_purchase_invoices", "n_cancel_invoices"]].fillna(0)
    flags["cancellation_rate"] = flags["cancellation_rate"].fillna(0.0)

    funnel_df = funnel.to_frame()
    return CleaningResult(
        transactions=df,
        cancellations=cancellations,
        funnel=funnel_df,
        removed_codes=removed_codes,
        customer_flags=flags,
        missing_customer_pct=missing_pct,
        outlier_threshold=threshold,
    )


def load_clean_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the cached clean transactions and customer flags from Parquet."""
    return pd.read_parquet(config.CLEAN_PARQUET), pd.read_parquet(config.CUSTOMER_FLAGS_PARQUET)
