"""Phase 4 — Customer Lifetime Value with BG/NBD + Gamma-Gamma (pymc-marketing).

Vocabulary (the "CLV summary table", one row per customer)
-----------------------------------------------------------
All times are measured in **days** and transactions are first aggregated to
**one row per customer per day** (two invoices on the same day = one purchase
occasion).

* ``frequency``      – number of REPEAT purchase days = unique purchase days − 1.
* ``recency``        – days between the customer's FIRST and LAST purchase.
                       NB: this is *not* RFM recency! RFM recency is "days since
                       last purchase" (small = good). CLV recency is the age of
                       the customer at their last purchase (large = good,
                       because it means they were still buying late in their life).
* ``T``              – days between the first purchase and the end of the
                       observation period ("customer age").
* ``monetary_value`` – mean revenue of the REPEAT purchase days (the first
                       purchase is excluded, as Gamma-Gamma models repeat spend).

Models
------
* BG/NBD (``BetaGeoModel``) predicts *how many* purchases a customer will make
  and the probability they are still "alive".
* Gamma-Gamma (``GammaGammaModel``) predicts *how much* they spend per purchase.
* CLV = sum over future months of (expected purchases × expected spend), discounted.

Both models are fit with ``method="map"`` (maximum a-posteriori point
estimates). Full MCMC would give uncertainty intervals but takes many minutes
on a laptop without a C compiler for PyTensor; MAP gives the same point
estimates as the classic ``lifetimes`` MLE fit.
"""
from __future__ import annotations

import logging
import os
import warnings
from dataclasses import dataclass

# PyTensor (the engine under PyMC) tries to compile C code with g++. On many
# Windows machines there is no 64-bit compiler (or an old 32-bit MinGW, which
# crashes). An empty ``cxx`` makes PyTensor use its pure NumPy backend instead:
# slower for MCMC, but perfectly fast for the MAP fits used here, and portable.
# Must be set BEFORE pytensor/pymc is first imported. Override by setting
# PYTENSOR_FLAGS yourself.
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# 1. Input preparation (pure pandas — unit tested)
# ---------------------------------------------------------------------------
def daily_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate line items to one row per (customer, calendar day).

    Returns:
        DataFrame with columns CustomerID, date (datetime64, midnight), Revenue.
    """
    out = (
        transactions.assign(date=transactions["InvoiceDate"].dt.normalize())
        .groupby(["CustomerID", "date"], as_index=False)["Revenue"]
        .sum()
    )
    return out


def build_clv_summary(transactions: pd.DataFrame, observation_end: pd.Timestamp) -> pd.DataFrame:
    """Build the BG/NBD + Gamma-Gamma summary table from line-level transactions.

    Only purchases on or before ``observation_end`` are used.

    Args:
        transactions: clean line-level data with CustomerID, InvoiceDate, Revenue.
        observation_end: last day of the observation period (inclusive).

    Returns:
        DataFrame indexed by CustomerID with frequency, recency, T, monetary_value.
    """
    obs_end = pd.Timestamp(observation_end).normalize()
    daily = daily_transactions(transactions)
    daily = daily[daily["date"] <= obs_end]

    g = daily.groupby("CustomerID")
    first = g["date"].min()
    last = g["date"].max()
    n_days = g["date"].size()

    summary = pd.DataFrame(
        {
            "frequency": (n_days - 1).astype(int),
            "recency": (last - first).dt.days.astype(int),
            "T": (obs_end - first).dt.days.astype(int),
        }
    )

    # Mean revenue of REPEAT purchase days: drop each customer's first day.
    is_first_day = daily["date"].eq(daily["CustomerID"].map(first))
    repeat = daily[~is_first_day]
    summary["monetary_value"] = repeat.groupby("CustomerID")["Revenue"].mean()
    summary["monetary_value"] = summary["monetary_value"].fillna(0.0)
    summary.index.name = "CustomerID"
    return summary


def build_calibration_holdout(
    transactions: pd.DataFrame,
    calibration_end: pd.Timestamp = config.CALIBRATION_END,
    observation_end: pd.Timestamp = config.OBSERVATION_END,
) -> pd.DataFrame:
    """Calibration summary + what actually happened in the holdout window.

    Only customers whose first purchase is on/before ``calibration_end`` are
    included (we cannot evaluate a prediction for someone the model never saw).

    Returns:
        Calibration summary (frequency, recency, T, monetary_value) plus
        ``frequency_holdout`` (number of purchase days in the holdout) and
        ``duration_holdout`` (length of the holdout in days).
    """
    cal_end = pd.Timestamp(calibration_end).normalize()
    obs_end = pd.Timestamp(observation_end).normalize()

    cal = build_clv_summary(transactions[transactions["InvoiceDate"] < cal_end + pd.Timedelta(days=1)], cal_end)

    daily = daily_transactions(transactions)
    hold = daily[(daily["date"] > cal_end) & (daily["date"] <= obs_end)]
    hold_freq = hold.groupby("CustomerID")["date"].nunique()

    cal["frequency_holdout"] = hold_freq.reindex(cal.index).fillna(0).astype(int)
    cal["duration_holdout"] = int((obs_end - cal_end).days)
    return cal


def to_model_frame(summary: pd.DataFrame) -> pd.DataFrame:
    """Convert our summary (indexed by CustomerID) into pymc-marketing's format.

    pymc-marketing expects a ``customer_id`` column instead of an index.
    """
    cols = [c for c in ["frequency", "recency", "T", "monetary_value"] if c in summary.columns]
    out = summary[cols].reset_index().rename(columns={"CustomerID": "customer_id"})
    return out


# ---------------------------------------------------------------------------
# 2. Model fitting
# ---------------------------------------------------------------------------
def fit_bgnbd(summary: pd.DataFrame, random_seed: int = config.RANDOM_SEED):
    """Fit a BG/NBD (``BetaGeoModel``) by MAP on a summary table.

    Returns:
        Fitted ``pymc_marketing.clv.BetaGeoModel``.
    """
    from pymc_marketing.clv import BetaGeoModel

    data = to_model_frame(summary)[["customer_id", "frequency", "recency", "T"]]
    model = BetaGeoModel(data=data)
    model.fit(method="map", progressbar=False, seed=random_seed)
    return model


def fit_gamma_gamma(summary: pd.DataFrame, random_seed: int = config.RANDOM_SEED):
    """Fit the Gamma-Gamma spend model on REPEAT customers only (frequency > 0).

    One-time buyers have no repeat transactions, so their ``monetary_value`` is
    undefined (we stored 0) and must not enter the fit.
    """
    from pymc_marketing.clv import GammaGammaModel

    repeat = summary[(summary["frequency"] > 0) & (summary["monetary_value"] > 0)]
    data = to_model_frame(repeat)[["customer_id", "frequency", "monetary_value"]]
    model = GammaGammaModel(data=data)
    model.fit(method="map", progressbar=False, seed=random_seed)
    return model


def model_params(model) -> dict[str, float]:
    """Return a model's fitted parameters as a flat {name: value} dict."""
    post = model.fit_result
    return {name: float(post[name].mean()) for name in post.data_vars}


def _point(da) -> np.ndarray:
    """Collapse an xarray prediction over (chain, draw) to a numpy vector."""
    dims = [d for d in ("chain", "draw") if d in da.dims]
    return np.asarray(da.mean(dims).values)


# ---------------------------------------------------------------------------
# 3. Predictions
# ---------------------------------------------------------------------------
def expected_purchases(model, summary: pd.DataFrame, days: int | np.ndarray) -> pd.Series:
    """Expected number of purchases in the next ``days`` days for each customer."""
    data = to_model_frame(summary)[["customer_id", "frequency", "recency", "T"]]
    return pd.Series(_point(model.expected_purchases(data=data, future_t=days)), index=summary.index)


def probability_alive(model, summary: pd.DataFrame) -> pd.Series:
    """P(customer is still active) at the end of the observation period."""
    data = to_model_frame(summary)[["customer_id", "frequency", "recency", "T"]]
    return pd.Series(_point(model.expected_probability_alive(data=data)), index=summary.index)


def expected_spend(gg_model, summary: pd.DataFrame) -> pd.Series:
    """Gamma-Gamma conditional expected spend per purchase.

    For one-time buyers (frequency 0) this equals the population mean spend.
    """
    data = to_model_frame(summary)[["customer_id", "frequency", "monetary_value"]]
    return pd.Series(_point(gg_model.expected_customer_spend(data=data)), index=summary.index)


def predict_clv(
    bg_model,
    gg_model,
    summary: pd.DataFrame,
    months: int = config.CLV_HORIZON_MONTHS,
    monthly_discount_rate: float = config.MONTHLY_DISCOUNT_RATE,
) -> pd.Series:
    """Discounted CLV over ``months`` months (pymc-marketing implementation).

    Internally: for each month m = 1..months,
    ``value_m = (E[purchases by end of m] − E[purchases by end of m−1]) × E[spend]``
    and ``CLV = Σ value_m / (1 + d)^m``.
    """
    data = to_model_frame(summary)[["customer_id", "frequency", "recency", "T", "monetary_value"]].copy()
    clv = gg_model.expected_customer_lifetime_value(
        transaction_model=bg_model,
        data=data,
        future_t=months,
        discount_rate=monthly_discount_rate,
        time_unit="D",
    )
    return pd.Series(_point(clv), index=summary.index)


def manual_clv(
    bg_model,
    spend: pd.Series,
    summary: pd.DataFrame,
    months: int = config.CLV_HORIZON_MONTHS,
    monthly_discount_rate: float = config.MONTHLY_DISCOUNT_RATE,
    days_per_month: float = 30.0,
) -> pd.Series:
    """Re-implementation of the discounted CLV formula, for learning/checking.

    Matches :func:`predict_clv` (which uses 30-day months for ``time_unit='D'``).
    """
    clv = pd.Series(0.0, index=summary.index)
    prev = pd.Series(0.0, index=summary.index)
    for m in range(1, months + 1):
        cum = expected_purchases(bg_model, summary, int(m * days_per_month))
        clv += (cum - prev) * spend / (1 + monthly_discount_rate) ** m
        prev = cum
    return clv


# ---------------------------------------------------------------------------
# 4. Validation helpers
# ---------------------------------------------------------------------------
@dataclass
class HoldoutMetrics:
    """Summary statistics of the calibration/holdout test."""

    n_customers: int
    actual_total: float
    predicted_total: float
    pct_error_total: float
    mae: float
    rmse: float
    baseline_mae: float
    baseline_rmse: float

    def as_dict(self) -> dict[str, float]:
        """Plain-dict version for JSON export."""
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def holdout_metrics(cal: pd.DataFrame, predicted: pd.Series) -> HoldoutMetrics:
    """Compare predicted vs actual holdout purchases.

    The naive baseline assumes each customer keeps buying at their historical
    calibration rate ``frequency / T`` forever (no churn) — a useful yardstick
    that BG/NBD should beat because it models drop-out.
    """
    actual = cal["frequency_holdout"].astype(float)
    err = predicted - actual
    rate = (cal["frequency"] / cal["T"].replace(0, np.nan)).fillna(0)
    baseline = rate * cal["duration_holdout"]
    berr = baseline - actual
    return HoldoutMetrics(
        n_customers=int(len(cal)),
        actual_total=float(actual.sum()),
        predicted_total=float(predicted.sum()),
        pct_error_total=float(100 * (predicted.sum() - actual.sum()) / actual.sum()),
        mae=float(err.abs().mean()),
        rmse=float(np.sqrt((err**2).mean())),
        baseline_mae=float(berr.abs().mean()),
        baseline_rmse=float(np.sqrt((berr**2).mean())),
    )


def holdout_by_frequency(cal: pd.DataFrame, predicted: pd.Series, max_bucket: int = 10) -> pd.DataFrame:
    """Mean actual vs predicted holdout purchases grouped by calibration frequency.

    Frequencies above ``max_bucket`` are pooled into a single "max_bucket+" group.
    """
    bucket = cal["frequency"].clip(upper=max_bucket)
    df = pd.DataFrame({"bucket": bucket, "actual": cal["frequency_holdout"], "predicted": predicted})
    out = df.groupby("bucket").agg(
        n_customers=("actual", "size"), actual=("actual", "mean"), predicted=("predicted", "mean")
    )
    out.index = [f"{b}+" if b == max_bucket else str(b) for b in out.index]
    out.index.name = "calibration_frequency"
    return out.reset_index()


# ---------------------------------------------------------------------------
# 5. Matrices for the classic lifetimes-style heatmaps
# ---------------------------------------------------------------------------
def frequency_recency_matrices(
    bg_model, max_frequency: int, max_T: int, t: int = 90, n_recency_bins: int = 60
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expected purchases in ``t`` days and P(alive) over a frequency×recency grid.

    Every hypothetical customer on the grid has the same age ``T = max_T`` so the
    only things varying are how often (frequency) and how late (recency) they bought.

    Returns:
        (expected_purchases_matrix, p_alive_matrix), rows = frequency,
        columns = recency (both DataFrames).
    """
    freqs = np.arange(0, max_frequency + 1)
    recs = np.linspace(0, max_T, n_recency_bins).round().astype(int)
    F, R = np.meshgrid(freqs, recs, indexing="ij")
    grid = pd.DataFrame({"frequency": F.ravel(), "recency": R.ravel(), "T": max_T})
    # frequency 0 implies recency 0 by definition; frequency>0 requires recency>0
    grid.loc[grid["frequency"] == 0, "recency"] = 0
    grid.loc[(grid["frequency"] > 0) & (grid["recency"] == 0), "recency"] = 1
    grid.index = pd.RangeIndex(len(grid), name="CustomerID")

    ep = expected_purchases(bg_model, grid, t).to_numpy().reshape(F.shape)
    pa = probability_alive(bg_model, grid).to_numpy().reshape(F.shape)
    return (pd.DataFrame(ep, index=freqs, columns=recs), pd.DataFrame(pa, index=freqs, columns=recs))
