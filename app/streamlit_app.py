"""CohortIQ — Streamlit dashboard.

Run from the project root:

    streamlit run app/streamlit_app.py

The app only READS precomputed outputs in ``reports/outputs`` (produced by
``python run_all.py``), so it starts in a second and never re-fits a model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.actions import SEGMENT_ACTIONS  # noqa: E402
from src.rfm import SEGMENT_ORDER, segment_rules_table  # noqa: E402

st.set_page_config(page_title="CohortIQ", page_icon="📊", layout="wide")

TEMPLATE = "plotly_dark"
PALETTE = config.PALETTE
LAYOUT = dict(template=TEMPLATE, paper_bgcolor=config.BG_COLOR, plot_bgcolor=config.BG_COLOR,
              font=dict(color=config.TEXT_COLOR), margin=dict(l=10, r=10, t=60, b=10))


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data
def load_outputs() -> dict:
    """Load every precomputed table the app needs."""
    out = {
        "scores": pd.read_csv(config.CUSTOMER_SCORES_CSV),
        "plan": pd.read_csv(config.ACTION_PLAN_CSV),
        "rfm_summary": pd.read_csv(config.RFM_SUMMARY_CSV),
        "cluster_profile": pd.read_csv(config.CLUSTER_PROFILE_CSV),
        "clusters": pd.read_csv(config.CLUSTERS_CSV),
        "kmeans_eval": pd.read_csv(config.CLUSTER_EVAL_CSV),
        "monthly": pd.read_csv(config.MONTHLY_REVENUE_CSV, parse_dates=["Month"]),
        "countries": pd.read_csv(config.COUNTRY_REVENUE_CSV),
        "validation": pd.read_csv(config.CLV_VALIDATION_CSV),
        "priority": pd.read_csv(config.PRIORITY_RETENTION_CSV),
        "funnel": pd.read_csv(config.CLEANING_FUNNEL_CSV),
        "headline": json.loads(config.HEADLINE_METRICS_JSON.read_text(encoding="utf-8")),
        "clv_metrics": json.loads(config.CLV_METRICS_JSON.read_text(encoding="utf-8")),
    }
    out["scores"]["Segment"] = pd.Categorical(out["scores"]["Segment"], categories=SEGMENT_ORDER, ordered=True)
    return out


def gbp(x: float) -> str:
    """Compact pound formatting."""
    if abs(x) >= 1e6:
        return f"£{x / 1e6:.2f}M"
    if abs(x) >= 1e3:
        return f"£{x / 1e3:.1f}k"
    return f"£{x:,.0f}"


if not config.CUSTOMER_SCORES_CSV.exists():
    st.error("Outputs not found. Run `python run_all.py` from the project root first.")
    st.stop()

D = load_outputs()
H = D["headline"]
scores = D["scores"]
cluster_order = D["cluster_profile"].sort_values("Cluster")["Cluster_Name"].tolist()
cluster_colors = {name: PALETTE[i] for i, name in enumerate(cluster_order)}

st.title("CohortIQ")
st.caption("Customer segmentation & 12-month CLV prediction with RFM, K-Means and BG/NBD on UCI Online Retail II "
           f"· data {H['date_min']} → {H['date_max']}")

tabs = st.tabs(["Overview", "RFM Segments", "Clusters", "CLV", "Customer Lookup", "Action Plan"])

# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
with tabs[0]:
    c = st.columns(6)
    c[0].metric("Customers", f"{H['customers']:,}")
    c[1].metric("Revenue (2 yrs)", gbp(H["total_revenue"]))
    c[2].metric("One-time buyers", f"{H['one_time_buyer_pct']:.0f}%")
    c[3].metric("Revenue from top 20%", f"{H['top20_revenue_pct']:.0f}%")
    c[4].metric("Predicted 12m CLV (all)", gbp(H["total_clv_12m"]))
    c[5].metric("Holdout error (total)", f"{H['holdout_pct_error']:+.1f}%")

    left, right = st.columns([3, 2])
    with left:
        m = D["monthly"]
        fig = px.line(m, x="Month", y="Revenue", markers=True, title="Monthly revenue — autumn peak every year")
        fig.update_traces(line_color=PALETTE[0], line_width=2.5, hovertemplate="%{x|%b %Y}<br>£%{y:,.0f}")
        fig.update_layout(**LAYOUT, yaxis_tickprefix="£", yaxis_rangemode="tozero", xaxis_title=None)
        st.plotly_chart(fig, width="stretch")
    with right:
        s = np.sort(scores["Monetary"].to_numpy())[::-1]
        pareto = pd.DataFrame({"% customers": 100 * np.arange(1, len(s) + 1) / len(s),
                               "% revenue": 100 * np.cumsum(s) / s.sum()})
        fig = px.line(pareto, x="% customers", y="% revenue",
                      title=f"Top 20% of customers → {H['top20_revenue_pct']:.0f}% of revenue")
        fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(dash="dash", color="#888"), name="equality")
        fig.update_traces(selector=dict(name=None))
        fig.data[0].line.color = PALETTE[0]
        fig.update_layout(**LAYOUT, showlegend=False)
        st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        top = D["countries"].head(10)
        fig = px.bar(top[::-1], x="Revenue", y="Country", orientation="h", log_x=True,
                     title=f"UK = {H['uk_revenue_pct']:.0f}% of revenue (log scale)")
        fig.update_traces(marker_color=PALETTE[0])
        fig.update_layout(**LAYOUT, xaxis_tickprefix="£")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Cleaning funnel")
        st.dataframe(D["funnel"][["step", "rows", "rows_removed", "pct_of_raw", "customers"]], hide_index=True,
                     width="stretch")

# ---------------------------------------------------------------------------
# RFM
# ---------------------------------------------------------------------------
with tabs[1]:
    rs = D["rfm_summary"]
    st.subheader(f"Champions are {H['champions_pct_customers']:.0f}% of customers but "
                 f"{H['champions_pct_revenue']:.0f}% of revenue")
    left, right = st.columns(2)
    with left:
        long = rs.melt(id_vars="Segment", value_vars=["Pct_Customers", "Pct_Revenue"], var_name="Share", value_name="%")
        long["Share"] = long["Share"].map({"Pct_Customers": "% of customers", "Pct_Revenue": "% of revenue"})
        fig = px.bar(long, y="Segment", x="%", color="Share", barmode="group", orientation="h",
                     color_discrete_sequence=[PALETTE[1], PALETTE[0]], title="Share of customers vs revenue")
        fig.update_layout(**LAYOUT, yaxis=dict(categoryorder="array", categoryarray=rs.sort_values("Pct_Revenue")["Segment"]))
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.treemap(rs, path=["Segment"], values="Customers", color="Pct_Revenue",
                         color_continuous_scale=config.SEQUENTIAL, title="Segment size (colour = % of revenue)",
                         hover_data={"Pct_Revenue": ":.1f", "Mean_Monetary": ":,.0f"})
        fig.update_layout(**LAYOUT)
        st.plotly_chart(fig, width="stretch")
    st.dataframe(rs, hide_index=True, width="stretch")
    with st.expander("Segment rule table (R score × FM score)"):
        st.dataframe(segment_rules_table(), hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Clusters
# ---------------------------------------------------------------------------
with tabs[2]:
    cp = D["cluster_profile"]
    st.subheader(f"K-Means with k={H['k']} (silhouette {H['silhouette']:.3f}) on log-scaled R, F, M")
    st.dataframe(cp, hide_index=True, width="stretch")
    left, right = st.columns(2)
    with left:
        cl = D["clusters"]
        sample = cl.sample(min(len(cl), 4000), random_state=config.RANDOM_SEED)
        fig = px.scatter(sample, x="PC1", y="PC2", color="Cluster_Name", opacity=0.6,
                         category_orders={"Cluster_Name": cluster_order}, color_discrete_map=cluster_colors,
                         title="PCA projection of customers", hover_data=["CustomerID"])
        fig.update_traces(marker_size=5)
        fig.update_layout(**LAYOUT)
        st.plotly_chart(fig, width="stretch")
    with right:
        ev = D["kmeans_eval"]
        fig = px.line(ev, x="k", y="silhouette", markers=True, title="Silhouette score by k")
        fig.update_traces(line_color=PALETTE[1])
        fig.update_layout(**LAYOUT)
        st.plotly_chart(fig, width="stretch")
    ct = pd.crosstab(scores["Segment"], scores["Cluster_Name"], normalize="index").mul(100).round(1)[cluster_order]
    fig = px.imshow(ct, text_auto=True, color_continuous_scale=config.SEQUENTIAL, aspect="auto",
                    title="RFM segment × cluster (row %)")
    fig.update_layout(**LAYOUT)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# CLV
# ---------------------------------------------------------------------------
with tabs[3]:
    hm = D["clv_metrics"]["holdout"]
    c = st.columns(5)
    c[0].metric("Holdout purchases — actual", f"{hm['actual_total']:,.0f}")
    c[1].metric("Holdout purchases — predicted", f"{hm['predicted_total']:,.0f}", f"{hm['pct_error_total']:+.1f}%")
    c[2].metric("MAE per customer", f"{hm['mae']:.2f}", f"{hm['mae'] - hm['baseline_mae']:+.2f} vs naive",
                delta_color="inverse")
    c[3].metric("RMSE per customer", f"{hm['rmse']:.2f}", f"{hm['rmse'] - hm['baseline_rmse']:+.2f} vs naive",
                delta_color="inverse")
    c[4].metric("Gamma-Gamma r(freq, spend)", f"{D['clv_metrics']['freq_monetary_pearson_r']:.3f}")

    left, right = st.columns(2)
    with left:
        v = D["validation"].melt(id_vars="calibration_frequency", value_vars=["actual", "predicted"],
                                 var_name="Series", value_name="Mean holdout purchases")
        fig = px.bar(v, x="calibration_frequency", y="Mean holdout purchases", color="Series", barmode="group",
                     color_discrete_sequence=[PALETTE[1], PALETTE[0]],
                     title="Calibration/holdout validation (holdout = 10 Jun – 9 Dec 2011)")
        fig.update_layout(**LAYOUT, xaxis_title="Repeat purchases in calibration period")
        st.plotly_chart(fig, width="stretch")
    with right:
        pos = scores[scores["CLV_12m"] > 1]
        fig = px.histogram(pos, x=np.log10(pos["CLV_12m"]), nbins=60, title="Predicted 12-month CLV (log10 £)")
        fig.update_traces(marker_color=PALETTE[0])
        ticks = [1, 2, 3, 4, 5]
        fig.update_layout(**LAYOUT, xaxis=dict(tickvals=ticks, ticktext=[gbp(10 ** t) for t in ticks], title="CLV"),
                          yaxis_title="Customers")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Top 25 customers by predicted 12-month CLV")
    top_cols = ["CustomerID", "Segment", "Cluster_Name", "Frequency", "Monetary", "P_Alive",
                "Exp_Purchases_365d", "Exp_Spend", "CLV_12m", "is_outlier"]
    st.dataframe(scores.nlargest(25, "CLV_12m")[top_cols].round(2), hide_index=True, width="stretch")
    st.caption("is_outlier = extreme wholesale customer (top 0.5% revenue): excluded from model fitting, "
               "scored with the fitted model — treat their CLV as an extrapolation.")

# ---------------------------------------------------------------------------
# Customer lookup
# ---------------------------------------------------------------------------
with tabs[4]:
    ids = scores["CustomerID"].astype(int).tolist()
    default = int(scores.nlargest(1, "CLV_12m")["CustomerID"].iloc[0])
    cid = st.number_input("CustomerID", min_value=min(ids), max_value=max(ids), value=default, step=1)
    row = scores[scores["CustomerID"] == cid]
    if row.empty:
        st.warning(f"CustomerID {cid} not found (it may have had no valid purchases after cleaning).")
    else:
        r = row.iloc[0]
        st.subheader(f"Customer {cid} — {r['Segment']} · {r['Cluster_Name']}")
        c = st.columns(4)
        c[0].metric("Recency (days)", int(r["Recency"]))
        c[1].metric("Orders", int(r["Frequency"]))
        c[2].metric("Total spend", gbp(r["Monetary"]))
        c[3].metric("RFM score (R F M)", str(r["RFM_Score"]))
        c = st.columns(4)
        c[0].metric("P(alive)", f"{r['P_Alive']:.1%}")
        c[1].metric("Expected purchases (90d)", f"{r['Exp_Purchases_90d']:.2f}")
        c[2].metric("Expected purchases (365d)", f"{r['Exp_Purchases_365d']:.2f}")
        c[3].metric("Predicted 12m CLV", gbp(r["CLV_12m"]), f"decile {int(r['CLV_Decile'])}/10", delta_color="off")
        if r["Priority_Retention"]:
            st.error("On the PRIORITY RETENTION list (high value at stake, low P(alive)).")
        st.info(f"**Recommended action:** {r['Recommended_Action']}")
        st.caption(f"KPI to track: {SEGMENT_ACTIONS[str(r['Segment'])]['kpi']}")
        with st.expander("All fields"):
            st.dataframe(row.T.rename(columns={row.index[0]: "value"}).astype(str), width="stretch")

# ---------------------------------------------------------------------------
# Action plan
# ---------------------------------------------------------------------------
with tabs[5]:
    plan = D["plan"]
    st.subheader("One action per segment")
    st.dataframe(plan, hide_index=True, width="stretch",
                 column_config={"Action": st.column_config.TextColumn(width="large"),
                                "Avg_P_Alive": st.column_config.NumberColumn(format="%.3f"),
                                "Avg_CLV_12m": st.column_config.NumberColumn(format="£%.0f")})
    fig = px.scatter(plan, x="Avg_P_Alive", y="Avg_CLV_12m", size="Customers", text="Segment", log_y=True,
                     title="Segment value map: avg P(alive) vs avg 12m CLV (bubble = customers)")
    fig.update_traces(marker_color=PALETTE[0], textposition="top center")
    fig.update_layout(**LAYOUT, yaxis_tickprefix="£")
    st.plotly_chart(fig, width="stretch")

    pr = D["priority"]
    st.subheader(f"Priority retention list — {len(pr):,} customers")
    st.caption("Repeat customers in the top 40% by *CLV if retained* (CLV ÷ P(alive)) whose P(alive) < 50%.")
    st.dataframe(pr, hide_index=True, width="stretch")

    c = st.columns(3)
    c[0].download_button("Download customer_scores.csv", config.CUSTOMER_SCORES_CSV.read_bytes(),
                         file_name="customer_scores.csv", mime="text/csv")
    c[1].download_button("Download segment_action_plan.csv", plan.to_csv(index=False).encode(),
                         file_name="segment_action_plan.csv", mime="text/csv")
    c[2].download_button("Download priority_retention_list.csv", pr.to_csv(index=False).encode(),
                         file_name="priority_retention_list.csv", mime="text/csv")
