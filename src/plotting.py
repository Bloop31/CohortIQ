"""All project figures, in one consistent dark theme.

Every ``plot_*`` function takes tidy data, returns a matplotlib ``Figure`` and
(optionally) saves it to ``reports/figures/<name>.png`` at ``config.FIG_DPI``.
Titles state the insight (computed from the data), not just the chart type.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

# Inside Jupyter keep the inline backend so figures display; in scripts use the
# headless Agg backend (no window pops up, works on servers/CI).
IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import squarify  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from src import config  # noqa: E402

SEQ_CMAP = LinearSegmentedColormap.from_list("cohortiq_seq", config.SEQUENTIAL)

# RFM segments are grouped into 4 "health families" so a treemap with 11 boxes
# needs only 4 colours (never more than the palette can keep apart).
SEGMENT_FAMILY: dict[str, str] = {
    "Champions": "Best", "Loyal Customers": "Best",
    "Potential Loyalists": "Growing", "New Customers": "Growing", "Promising": "Growing",
    "Need Attention": "Slipping", "About to Sleep": "Slipping", "At Risk": "Slipping",
    "Can't Lose Them": "Slipping",
    "Hibernating": "Gone", "Lost": "Gone",
}
FAMILY_COLOR: dict[str, str] = {
    "Best": config.PALETTE[0], "Growing": config.PALETTE[2],
    "Slipping": config.PALETTE[1], "Gone": "#6b6a64",
}


def set_dark_theme() -> None:
    """Apply the project-wide dark matplotlib/seaborn style."""
    sns.set_theme(style="darkgrid")
    plt.rcParams.update({
        "figure.facecolor": config.BG_COLOR,
        "axes.facecolor": config.PANEL_COLOR,
        "savefig.facecolor": config.BG_COLOR,
        "axes.edgecolor": config.GRID_COLOR,
        "axes.labelcolor": config.TEXT_SECONDARY,
        "axes.titlecolor": config.TEXT_COLOR,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.grid": True,
        "grid.color": config.GRID_COLOR,
        "grid.linewidth": 0.6,
        "text.color": config.TEXT_COLOR,
        "xtick.color": config.TEXT_SECONDARY,
        "ytick.color": config.TEXT_SECONDARY,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.facecolor": config.PANEL_COLOR,
        "legend.edgecolor": config.GRID_COLOR,
        "legend.labelcolor": config.TEXT_COLOR,
        "legend.fontsize": 10,
        "font.family": "DejaVu Sans",
        "axes.prop_cycle": matplotlib.cycler(color=config.PALETTE),
        # thin surface-coloured gap between adjacent bars instead of white edges
        "patch.edgecolor": config.BG_COLOR,
        "patch.linewidth": 1.0,
        "figure.dpi": 100,
    })


set_dark_theme()


def save(fig: plt.Figure, name: str | None) -> plt.Figure:
    """Save ``fig`` as reports/figures/<name>.png (if name given) and return it."""
    if name:
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(config.FIGURES_DIR) / f"{name}.png", dpi=config.FIG_DPI, bbox_inches="tight")
    if not IN_NOTEBOOK:
        plt.close(fig)  # free memory in long scripts; notebooks display it instead
    return fig


def _gbp(x: float, _pos=None) -> str:
    """Format a number as compact pounds (£1.2M, £35k, £120)."""
    if abs(x) >= 1e6:
        return f"£{x / 1e6:.1f}M"
    if abs(x) >= 1e4:
        return f"£{x / 1e3:.0f}k"
    if abs(x) >= 1e3:
        return f"£{x / 1e3:.1f}k".replace(".0k", "k")
    return f"£{x:.0f}"


def _subtitle(ax: plt.Axes, text: str) -> None:
    """Small grey subtitle under the title."""
    ax.text(0, 1.01, text, transform=ax.transAxes, fontsize=10, color=config.TEXT_SECONDARY, va="bottom")


# ---------------------------------------------------------------------------
# Phase 1 — EDA
# ---------------------------------------------------------------------------
def plot_cleaning_funnel(funnel: pd.DataFrame, name: str | None = "01_cleaning_funnel") -> plt.Figure:
    """Horizontal bar chart of rows remaining after each cleaning step."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    labels = funnel["step"].str.replace(r"^\d+\.\s*", "", regex=True)
    y = np.arange(len(funnel))[::-1]
    ax.barh(y, funnel["rows"], color=config.ACCENT, height=0.6)
    for yi, rows, pct in zip(y, funnel["rows"], funnel["pct_of_raw"]):
        ax.text(rows, yi, f"  {rows:,} ({pct:.1f}%)", va="center", color=config.TEXT_COLOR, fontsize=9)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, funnel["rows"].max() * 1.3)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1e6:.1f}M"))
    kept = funnel["pct_of_raw"].iloc[-1]
    ax.set_title(f"Cleaning keeps {kept:.0f}% of raw rows — missing CustomerID is the biggest loss", loc="left", pad=22)
    _subtitle(ax, "Rows remaining after each cleaning step")
    ax.grid(axis="y", visible=False)
    return save(fig, name)


def plot_monthly_revenue(monthly: pd.DataFrame, name: str | None = "02_monthly_revenue") -> plt.Figure:
    """Monthly revenue line chart, highlighting the seasonal peak.

    Args:
        monthly: DataFrame with columns ``Month`` (Timestamp) and ``Revenue``.
    """
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(monthly["Month"], monthly["Revenue"], color=config.ACCENT, lw=2, marker="o", ms=5)
    peak = monthly.loc[monthly["Revenue"].idxmax()]
    full = monthly.iloc[:-1]  # last month (Dec 2011) only has 9 days
    nov_share = full.loc[full["Month"].dt.month.isin([9, 10, 11]), "Revenue"].sum() / full["Revenue"].sum()
    ax.annotate(f"Peak: {peak['Month']:%b %Y}\n{_gbp(peak['Revenue'])}", xy=(peak["Month"], peak["Revenue"]),
                xytext=(-110, -10), textcoords="offset points", color=config.TEXT_COLOR, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=config.TEXT_SECONDARY))
    last = monthly.iloc[-1]
    ax.annotate("Dec 2011: partial month\n(data ends 9 Dec)", xy=(last["Month"], last["Revenue"]), xytext=(-150, -45),
                textcoords="offset points", fontsize=8, color=config.TEXT_SECONDARY,
                arrowprops=dict(arrowstyle="-", color=config.TEXT_SECONDARY))
    ax.yaxis.set_major_formatter(FuncFormatter(_gbp))
    ax.set_ylim(0, monthly["Revenue"].max() * 1.15)
    ax.set_title(f"Autumn peak every year: Sep–Nov bring {100 * nov_share:.0f}% of revenue in 3 months of 12",
                 loc="left", pad=22)
    _subtitle(ax, "Monthly revenue, Dec 2009 – Dec 2011 (customers with an ID, cancellations removed)")
    ax.set_xlabel("")
    return save(fig, name)


def plot_top_countries(country_rev: pd.Series, name: str | None = "03_top_countries") -> plt.Figure:
    """Top-10 countries by revenue (horizontal bars, UK highlighted)."""
    top = country_rev.sort_values(ascending=False).head(10)
    share = 100 * top.iloc[0] / country_rev.sum()
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [config.ACCENT if i == 0 else config.MUTED_BAR for i in range(len(top))]
    y = np.arange(len(top))[::-1]
    ax.barh(y, top.values, color=colors, height=0.65)
    for yi, v in zip(y, top.values):
        ax.text(v, yi, f"  {_gbp(v)} ({100 * v / country_rev.sum():.1f}%)", va="center", fontsize=9)
    ax.set_yticks(y, top.index)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(_gbp))
    ax.set_xlim(top.min() * 0.5, top.max() * 8)
    ax.set_title(f"The UK alone generates {share:.0f}% of revenue", loc="left", pad=22)
    _subtitle(ax, "Top 10 countries by revenue (log scale so the export markets stay visible)")
    ax.grid(axis="y", visible=False)
    return save(fig, name)


def plot_orders_per_customer(orders: pd.Series, name: str | None = "04_orders_per_customer", cap: int = 20) -> plt.Figure:
    """Distribution of orders (unique invoices) per customer, one-timers highlighted."""
    one_time = 100 * (orders == 1).mean()
    clipped = orders.clip(upper=cap)
    counts = clipped.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = [config.ACCENT_2 if k == 1 else config.ACCENT for k in counts.index]
    ax.bar(counts.index, counts.values, color=colors, width=0.8)
    ax.set_xticks(counts.index, [f"{k}+" if k == cap else str(k) for k in counts.index])
    ax.text(1, counts.iloc[0], f"{one_time:.0f}% bought once", ha="left", va="bottom", fontsize=10,
            color=config.TEXT_COLOR, transform=ax.transData)
    ax.set_xlabel("Orders (unique invoices) per customer")
    ax.set_ylabel("Customers")
    ax.set_title(f"{one_time:.0f}% of customers are one-time buyers; median is {orders.median():.0f} orders",
                 loc="left", pad=22)
    _subtitle(ax, f"Customers by number of orders (values above {cap} pooled)")
    ax.grid(axis="x", visible=False)
    return save(fig, name)


def pareto_table(monetary: pd.Series) -> pd.DataFrame:
    """Cumulative % of revenue vs cumulative % of customers (sorted by spend)."""
    s = monetary.sort_values(ascending=False).to_numpy()
    return pd.DataFrame({
        "pct_customers": 100 * np.arange(1, len(s) + 1) / len(s),
        "pct_revenue": 100 * np.cumsum(s) / s.sum(),
    })


def plot_pareto(monetary: pd.Series, name: str | None = "05_revenue_pareto") -> plt.Figure:
    """Revenue Pareto (Lorenz-style) curve with the 20% and 50% markers."""
    p = pareto_table(monetary)
    at20 = float(np.interp(20, p["pct_customers"], p["pct_revenue"]))
    cust_for_80 = float(np.interp(80, p["pct_revenue"], p["pct_customers"]))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(p["pct_customers"], p["pct_revenue"], color=config.ACCENT, lw=2.2, label="Actual")
    ax.plot([0, 100], [0, 100], color=config.TEXT_SECONDARY, lw=1, ls="--", label="Perfect equality")
    for x, y, txt in [(20, at20, f"Top 20% of customers → {at20:.0f}% of revenue"),
                      (cust_for_80, 80, f"{cust_for_80:.0f}% of customers → 80% of revenue")]:
        ax.plot([x, x], [0, y], color=config.ACCENT_2, lw=1, ls=":")
        ax.plot([0, x], [y, y], color=config.ACCENT_2, lw=1, ls=":")
        ax.scatter([x], [y], color=config.ACCENT_2, s=40, zorder=3)
        ax.annotate(txt, (x, y), xytext=(10, -18), textcoords="offset points", fontsize=9)
    ax.set_xlim(0, 100), ax.set_ylim(0, 102)
    ax.xaxis.set_major_formatter(PercentFormatter())
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_xlabel("% of customers (sorted by total spend, high → low)")
    ax.set_ylabel("Cumulative % of revenue")
    ax.set_title(f"{20}% of customers generate {at20:.0f}% of revenue", loc="left", pad=22)
    _subtitle(ax, "Revenue concentration (Pareto curve)")
    ax.legend(loc="lower right")
    return save(fig, name)


# ---------------------------------------------------------------------------
# Phase 2 — RFM
# ---------------------------------------------------------------------------
def plot_segment_bars(summary: pd.DataFrame, name: str | None = "06_rfm_segments") -> plt.Figure:
    """% of customers vs % of revenue per RFM segment (grouped horizontal bars)."""
    s = summary.sort_values("Pct_Revenue")
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(10, 6.5))
    h = 0.38
    ax.barh(y + h / 2, s["Pct_Revenue"], height=h, color=config.ACCENT, label="% of revenue")
    ax.barh(y - h / 2, s["Pct_Customers"], height=h, color=config.ACCENT_2, label="% of customers")
    for yi, rv in zip(y, s["Pct_Revenue"]):
        ax.text(rv + 0.5, yi + h / 2, f"{rv:.1f}%", va="center", fontsize=8)
    ax.set_yticks(y, s.index.astype(str))
    ax.xaxis.set_major_formatter(PercentFormatter())
    top = summary.sort_values("Pct_Revenue").iloc[-1]
    ax.set_title(f"Champions: {top['Pct_Customers']:.0f}% of customers, {top['Pct_Revenue']:.0f}% of revenue",
                 loc="left", pad=22)
    _subtitle(ax, "Share of customers vs share of revenue by RFM segment")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    return save(fig, name)


def plot_segment_treemap(summary: pd.DataFrame, name: str | None = "07_rfm_treemap") -> plt.Figure:
    """Treemap of segment sizes, coloured by health family (Best/Growing/Slipping/Gone)."""
    s = summary.sort_values("Customers", ascending=False)
    colors = [FAMILY_COLOR[SEGMENT_FAMILY[str(seg)]] for seg in s.index]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    # Compute the rectangles ourselves so small boxes can get a smaller, shorter label.
    W, H = 100.0, 60.0
    rects = squarify.padded_squarify(squarify.normalize_sizes(s["Customers"].tolist(), W, H), 0, 0, W, H)
    tiny: list[str] = []
    for r, color, (seg, row) in zip(rects, colors, s.iterrows()):
        ax.add_patch(plt.Rectangle((r["x"], r["y"]), r["dx"], r["dy"], facecolor=color,
                                   edgecolor=config.BG_COLOR, linewidth=2))
        cx, cy, area = r["x"] + r["dx"] / 2, r["y"] + r["dy"] / 2, r["dx"] * r["dy"]
        n = int(row["Customers"])
        if area > 250:
            txt, fs = f"{seg}\n{n:,} cust.\n{row['Pct_Revenue']:.1f}% rev.", 9
        elif r["dx"] > 6:  # small box: name + count, wrapped, smaller font
            txt, fs = f"{str(seg).replace(' ', chr(10))}\n({n})", 7
        else:  # sliver too thin for any text -> footnote
            tiny.append(f"{seg} ({n})")
            continue
        ax.text(cx, cy, txt, ha="center", va="center", color="white", fontsize=fs)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    if tiny:
        ax.text(0, -0.02, "Thinnest box (top right, unlabelled): " + ", ".join(tiny), transform=ax.transAxes,
                fontsize=9, color=config.TEXT_SECONDARY, va="top")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=f) for f, c in FAMILY_COLOR.items()], loc="upper left",
              bbox_to_anchor=(1.0, 1.0), title="Family", title_fontsize=10)
    slipping = s[[SEGMENT_FAMILY[str(x)] == "Slipping" for x in s.index]]
    ax.set_title(f"{slipping['Pct_Customers'].sum():.0f}% of customers are slipping away, holding "
                 f"{slipping['Pct_Revenue'].sum():.0f}% of past revenue", loc="left", pad=10)
    return save(fig, name)


# ---------------------------------------------------------------------------
# Phase 3 — clustering
# ---------------------------------------------------------------------------
def plot_k_selection(evaluation: pd.DataFrame, chosen_k: int, name: str | None = "08_kmeans_k_selection") -> plt.Figure:
    """Elbow (inertia) and silhouette side by side — two panels, never a dual axis."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, col, title, color in [(axes[0], "inertia", "Inertia (elbow method)", config.ACCENT),
                                  (axes[1], "silhouette", "Silhouette score (higher = better)", config.ACCENT_2)]:
        ax.plot(evaluation["k"], evaluation[col], marker="o", color=color, lw=2)
        row = evaluation[evaluation["k"] == chosen_k].iloc[0]
        ax.scatter([chosen_k], [row[col]], s=160, facecolors="none", edgecolors=config.TEXT_COLOR, lw=2, zorder=3)
        ax.annotate(f"k={chosen_k}", (chosen_k, row[col]), xytext=(10, 10), textcoords="offset points")
        ax.set_xlabel("Number of clusters k")
        ax.set_title(title, fontsize=11)
        ax.set_xticks(evaluation["k"])
    sil = evaluation.set_index("k")["silhouette"]
    fig.suptitle(f"k={chosen_k}: elbow bend and best silhouette for k≥3 ({sil[chosen_k]:.3f})",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=config.TEXT_COLOR)
    fig.tight_layout()
    return save(fig, name)


def plot_snake(snake: pd.DataFrame, cluster_order: list[str], name: str | None = "09_snake_plot") -> plt.Figure:
    """Snake plot: mean standardised log-R/F/M per cluster, direct-labelled.

    ``cluster_order`` fixes each cluster's colour (palette slot i = cluster i),
    so a cluster has the same colour in every chart.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    order = ["Recency", "Frequency", "Monetary"]
    for i, c in enumerate(cluster_order):
        d = snake[snake["Cluster"] == c].set_index("Feature").loc[order]
        ax.plot(order, d["Standardised value"], marker="o", lw=2, ms=8, color=config.PALETTE[i], label=c)
        ax.annotate(c, (2, d["Standardised value"].iloc[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=config.TEXT_COLOR)
    ax.axhline(0, color=config.TEXT_SECONDARY, lw=0.8)
    ax.set_xlim(-0.2, 2.9)
    ax.set_ylabel("Mean standardised value (log scale)")
    ax.set_title(f"{cluster_order[0]} buy recently, often and big; {cluster_order[-1]} are the mirror image",
                 loc="left", pad=22)
    _subtitle(ax, "Snake plot — note: high Recency = long time since last order (bad)")
    ax.legend(loc="upper left", fontsize=8)
    return save(fig, name)


def plot_pca(coords: np.ndarray, labels: pd.Series, explained: np.ndarray, cluster_order: list[str],
             name: str | None = "10_pca_clusters") -> plt.Figure:
    """2-D PCA scatter coloured by cluster name (marker shape = secondary encoding)."""
    fig, ax = plt.subplots(figsize=(9, 6.5))
    markers = ["o", "s", "^", "D", "v", "P"]
    for i, c in enumerate(cluster_order):
        m = (labels == c).to_numpy()
        ax.scatter(coords[m, 0], coords[m, 1], s=10, alpha=0.55, color=config.PALETTE[i], marker=markers[i],
                   label=f"{c} (n={m.sum():,})", edgecolors="none")
    ax.set_xlabel(f"PC1 ({100 * explained[0]:.0f}% of variance)")
    ax.set_ylabel(f"PC2 ({100 * explained[1]:.0f}% of variance)")
    ax.set_title(f"PC1 ≈ overall value ({100 * explained[0]:.0f}% of variance): clusters are slices of one continuum",
                 loc="left", pad=22)
    _subtitle(ax, "Customers projected onto the first two principal components")
    ax.legend(markerscale=2.5, loc="best")
    return save(fig, name)


def plot_cluster_profile(profile: pd.DataFrame, name: str | None = "11_cluster_profile") -> plt.Figure:
    """% customers vs % revenue per cluster."""
    p = profile.sort_values("Pct_Revenue")
    y = np.arange(len(p))
    h = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.barh(y + h / 2, p["Pct_Revenue"], height=h, color=config.ACCENT, label="% of revenue")
    ax.barh(y - h / 2, p["Pct_Customers"], height=h, color=config.ACCENT_2, label="% of customers")
    for yi, rv, cu in zip(y, p["Pct_Revenue"], p["Pct_Customers"]):
        ax.text(rv + 0.5, yi + h / 2, f"{rv:.1f}%", va="center", fontsize=8)
        ax.text(cu + 0.5, yi - h / 2, f"{cu:.1f}%", va="center", fontsize=8)
    ax.set_yticks(y, p["Cluster_Name"])
    ax.xaxis.set_major_formatter(PercentFormatter())
    top = profile.sort_values("Pct_Revenue").iloc[-1]
    ax.set_title(f"{top['Cluster_Name']}: {top['Pct_Customers']:.0f}% of customers, {top['Pct_Revenue']:.0f}% of revenue",
                 loc="left", pad=22)
    _subtitle(ax, "K-Means clusters: share of customers vs share of revenue")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    return save(fig, name)


def plot_heatmap(table: pd.DataFrame, title: str, subtitle: str, name: str | None, fmt: str = ".0f",
                 cbar_label: str = "", figsize: tuple[float, float] = (10, 6.5)) -> plt.Figure:
    """Generic annotated heatmap with the sequential dark ramp."""
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(table, annot=True, fmt=fmt, cmap=SEQ_CMAP, linewidths=1, linecolor=config.BG_COLOR, ax=ax,
                cbar_kws={"label": cbar_label}, annot_kws={"fontsize": 9})
    ax.set_title(title, loc="left", pad=22)
    _subtitle(ax, subtitle)
    ax.set_xlabel(ax.get_xlabel())
    ax.tick_params(axis="x", rotation=20)
    return save(fig, name)


# ---------------------------------------------------------------------------
# Phase 4 — CLV
# ---------------------------------------------------------------------------
def plot_holdout_by_frequency(by_freq: pd.DataFrame, metrics: dict, name: str | None = "13_clv_holdout_validation") -> plt.Figure:
    """Actual vs predicted mean holdout purchases per calibration-frequency bucket."""
    x = np.arange(len(by_freq))
    w = 0.4
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - w / 2, by_freq["actual"], width=w, color=config.ACCENT_2, label="Actual")
    ax.bar(x + w / 2, by_freq["predicted"], width=w, color=config.ACCENT, label="Predicted (BG/NBD)")
    ax.set_xticks(x, by_freq["calibration_frequency"])
    ax.set_xlabel("Repeat purchases in calibration period (Dec 2009 – 9 Jun 2011)")
    ax.set_ylabel("Mean purchases in 6-month holdout")
    ax.set_title(f"BG/NBD predicts {metrics['predicted_total']:,.0f} holdout purchases vs {metrics['actual_total']:,.0f} actual "
                 f"({metrics['pct_error_total']:+.1f}%)", loc="left", pad=22)
    _subtitle(ax, f"Holdout 10 Jun – 9 Dec 2011 · per-customer MAE {metrics['mae']:.2f}, RMSE {metrics['rmse']:.2f} "
                  f"(naive rate baseline: MAE {metrics['baseline_mae']:.2f}, RMSE {metrics['baseline_rmse']:.2f})")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    return save(fig, name)


def plot_matrix(matrix: pd.DataFrame, title: str, subtitle: str, cbar_label: str, name: str | None) -> plt.Figure:
    """Frequency × recency heatmap (lifetimes-style), frequency on the y-axis."""
    fig, ax = plt.subplots(figsize=(10, 6.5))
    im = ax.imshow(matrix.to_numpy(), origin="lower", aspect="auto", cmap=SEQ_CMAP,
                   extent=[matrix.columns.min(), matrix.columns.max(), matrix.index.min() - 0.5, matrix.index.max() + 0.5])
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(cbar_label)
    ax.set_xlabel("Customer's recency (days between first and last purchase)")
    ax.set_ylabel("Customer's frequency (repeat purchase days)")
    ax.grid(False)
    ax.set_title(title, loc="left", pad=22)
    _subtitle(ax, subtitle)
    return save(fig, name)


def plot_freq_monetary(summary: pd.DataFrame, corr: float, name: str | None = "16_gg_frequency_vs_monetary") -> plt.Figure:
    """Scatter of frequency vs monetary_value for repeat customers (GG assumption check)."""
    rep = summary[summary["frequency"] > 0]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(rep["frequency"], rep["monetary_value"], s=10, alpha=0.4, color=config.ACCENT, edgecolors="none")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(_gbp))
    ax.set_xlabel("frequency (repeat purchase days, log scale)")
    ax.set_ylabel("monetary_value: mean repeat-day spend (log)")
    ax.set_title(f"Spend per purchase is ~independent of frequency (Pearson r = {corr:.3f})", loc="left", pad=22)
    _subtitle(ax, f"Gamma-Gamma assumption check on {len(rep):,} repeat customers")
    return save(fig, name)


def plot_clv_distribution(clv: pd.Series, name: str | None = "17_clv_distribution") -> plt.Figure:
    """Histogram of predicted 12-month CLV on a log x-axis, with median/mean lines."""
    v = clv[clv > 1]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    bins = np.logspace(np.log10(v.min()), np.log10(v.max()), 60)
    ax.hist(v, bins=bins, color=config.ACCENT, edgecolor=config.BG_COLOR, linewidth=0.5)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(_gbp))
    for val, lab, col, ha in [(clv.median(), "median", config.ACCENT_2, "right"),
                              (clv.mean(), "mean", config.ACCENT_3, "left")]:
        ax.axvline(val, color=col, lw=1.5, ls="--")
        ax.text(val, ax.get_ylim()[1] * 0.92, f" {lab} {_gbp(val)} ", color=config.TEXT_COLOR, fontsize=9, ha=ha)
    ax.set_xlabel("Predicted 12-month CLV (log scale)")
    ax.set_ylabel("Customers")
    ax.set_title(f"CLV is heavily skewed: mean {_gbp(clv.mean())} vs median {_gbp(clv.median())}", loc="left", pad=22)
    _subtitle(ax, "Distribution of predicted 12-month discounted CLV per customer")
    ax.grid(axis="x", visible=False)
    return save(fig, name)


def plot_clv_deciles(deciles: pd.DataFrame, name: str | None = "18_clv_deciles") -> plt.Figure:
    """Share of total predicted CLV by CLV decile (10 = top)."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    colors = [config.ACCENT_2 if d == 10 else config.ACCENT for d in deciles["CLV_Decile"]]
    ax.bar(deciles["CLV_Decile"].astype(str), deciles["Pct_CLV"], color=colors, width=0.7)
    for d, v in zip(deciles["CLV_Decile"].astype(str), deciles["Pct_CLV"]):
        ax.text(d, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_xlabel("CLV decile (1 = lowest, 10 = highest)")
    ax.set_ylabel("% of total predicted CLV")
    top = deciles.loc[deciles["CLV_Decile"] == 10, "Pct_CLV"].iloc[0]
    ax.set_title(f"The top CLV decile holds {top:.0f}% of next-year value", loc="left", pad=22)
    _subtitle(ax, "Share of total predicted 12-month CLV by decile")
    ax.grid(axis="x", visible=False)
    return save(fig, name)


def plot_top_decile_sources(by_segment: pd.Series, by_cluster: pd.Series, name: str | None = "19_top_decile_sources") -> plt.Figure:
    """Where the top-10% CLV customers come from: RFM segment and K-Means cluster."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    for ax, s, lab in [(axes[0], by_segment, "RFM segment"), (axes[1], by_cluster, "K-Means cluster")]:
        s = s[s > 0].sort_values()
        ax.barh(s.index.astype(str), s.values, color=config.ACCENT, height=0.6)
        for i, v in enumerate(s.values):
            ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
        ax.xaxis.set_major_formatter(PercentFormatter())
        ax.set_xlim(0, s.max() * 1.18)
        ax.set_title(f"by {lab}", fontsize=11)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"{by_segment.max():.0f}% of top-decile CLV customers are {by_segment.idxmax()}; "
                 f"{by_cluster.max():.0f}% are {by_cluster.idxmax()}",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=config.TEXT_COLOR)
    fig.tight_layout()
    return save(fig, name)


# ---------------------------------------------------------------------------
# Phase 5 — actions
# ---------------------------------------------------------------------------
def plot_segment_value_map(plan: pd.DataFrame, name: str | None = "20_segment_value_map") -> plt.Figure:
    """Bubble chart: avg P(alive) vs avg 12m CLV per segment (bubble = # customers)."""
    fig, ax = plt.subplots(figsize=(11, 6.5))
    sizes = 2000 * plan["Customers"] / plan["Customers"].max()
    colors = [FAMILY_COLOR[SEGMENT_FAMILY[s]] for s in plan["Segment"]]
    ax.scatter(plan["Avg_P_Alive"], plan["Avg_CLV_12m"], s=sizes, c=colors, alpha=0.8,
               edgecolors=config.BG_COLOR, linewidths=2)
    for _, r in plan.iterrows():
        if r["Avg_P_Alive"] > 0.995:  # one-time-buyer segments stacked at 100%: label to the right
            ax.annotate(r["Segment"], (r["Avg_P_Alive"], r["Avg_CLV_12m"]), xytext=(10, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=9)
        else:
            ax.annotate(r["Segment"], (r["Avg_P_Alive"], r["Avg_CLV_12m"]), xytext=(-12, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=9)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(_gbp))
    ax.yaxis.set_minor_formatter(FuncFormatter(_gbp))
    ax.tick_params(axis="y", which="minor", labelsize=8)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(plan["Avg_P_Alive"].min() - 0.2, 1.12)
    ax.set_xlabel("Average P(alive)  (one-time buyers always score 100% in BG/NBD)")
    ax.set_ylabel("Average predicted 12-month CLV (log)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=f) for f, c in FAMILY_COLOR.items()], loc="upper left", title="Family")
    ax.set_title("Where to spend retention budget: value vs. probability of still being active", loc="left", pad=22)
    _subtitle(ax, "One bubble per RFM segment; bubble area = number of customers")
    return save(fig, name)
