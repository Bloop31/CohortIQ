"""End-to-end pipeline: one function per phase, each reading its inputs from
disk and writing its outputs (tables to ``reports/outputs``, figures to
``reports/figures``). ``run_all.py`` simply calls these in order.

The notebooks walk through the same logic step by step (importing the same
``src`` functions), so the numbers in the notebooks and in the outputs match.
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd

from src import actions, clustering, clv, config, plotting, rfm
from src.cleaning import clean_transactions
from src.data_loader import load_raw_data

logger = logging.getLogger(__name__)


def _write_json(path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def _update_headline(**kwargs) -> None:
    """Merge key numbers into headline_metrics.json (used by README + app)."""
    data = {}
    if config.HEADLINE_METRICS_JSON.exists():
        data = json.loads(config.HEADLINE_METRICS_JSON.read_text(encoding="utf-8"))
    data.update(kwargs)
    _write_json(config.HEADLINE_METRICS_JSON, data)


# ---------------------------------------------------------------------------
def monthly_revenue(transactions: pd.DataFrame) -> pd.DataFrame:
    """Revenue, orders and active customers per calendar month."""
    m = transactions.assign(Month=transactions["InvoiceDate"].dt.to_period("M").dt.to_timestamp())
    return m.groupby("Month").agg(
        Revenue=("Revenue", "sum"), Orders=("Invoice", "nunique"), Customers=("CustomerID", "nunique")
    ).reset_index()


def run_cleaning() -> dict:
    """Phase 1: download/load raw data, clean it, save EDA tables and figures."""
    config.ensure_dirs()
    raw = load_raw_data()
    res = clean_transactions(raw)
    tx = res.transactions

    tx.to_parquet(config.CLEAN_PARQUET, index=False)
    res.cancellations.to_parquet(config.CANCELLATIONS_PARQUET, index=False)
    res.customer_flags.to_parquet(config.CUSTOMER_FLAGS_PARQUET)
    res.funnel.to_csv(config.CLEANING_FUNNEL_CSV, index=False)
    res.removed_codes.to_csv(config.REMOVED_CODES_CSV, index=False)

    monthly = monthly_revenue(tx)
    monthly.to_csv(config.MONTHLY_REVENUE_CSV, index=False)
    country = tx.groupby("Country")["Revenue"].sum().sort_values(ascending=False)
    country.rename("Revenue").to_csv(config.COUNTRY_REVENUE_CSV)
    orders = tx.groupby("CustomerID")["Invoice"].nunique()
    monetary = tx.groupby("CustomerID")["Revenue"].sum()

    plotting.plot_cleaning_funnel(res.funnel)
    plotting.plot_monthly_revenue(monthly)
    plotting.plot_top_countries(country)
    plotting.plot_orders_per_customer(orders)
    plotting.plot_pareto(monetary)

    p = plotting.pareto_table(monetary)
    flags = res.customer_flags
    _update_headline(
        raw_rows=int(len(raw)),
        clean_rows=int(len(tx)),
        customers=int(tx["CustomerID"].nunique()),
        total_revenue=float(tx["Revenue"].sum()),
        date_min=str(tx["InvoiceDate"].min().date()),
        date_max=str(tx["InvoiceDate"].max().date()),
        missing_customer_pct=round(res.missing_customer_pct, 2),
        one_time_buyer_pct=round(100 * float((orders == 1).mean()), 1),
        top20_revenue_pct=round(float(np.interp(20, p["pct_customers"], p["pct_revenue"])), 1),
        uk_revenue_pct=round(100 * float(country.iloc[0] / country.sum()), 1),
        outlier_threshold=round(res.outlier_threshold, 2),
        n_outliers=int(flags["is_outlier"].sum()),
        outlier_revenue_pct=round(100 * float(flags.loc[flags["is_outlier"], "total_revenue"].sum() / flags["total_revenue"].sum()), 1),
        mean_cancellation_rate=round(float(flags["cancellation_rate"].mean()), 3),
        non_product_codes_removed=sorted(res.removed_codes.loc[res.removed_codes["is_non_product"], "StockCode"].tolist()),
    )
    logger.info("Phase 1 done: %s clean rows, %s customers", f"{len(tx):,}", f"{tx['CustomerID'].nunique():,}")
    return {"transactions": tx, "result": res}


def run_rfm() -> pd.DataFrame:
    """Phase 2: RFM scores + segments, summary table and figures."""
    tx = pd.read_parquet(config.CLEAN_PARQUET)
    table = rfm.build_rfm(tx)
    table.to_csv(config.RFM_CSV)
    summary = rfm.segment_summary(table)
    summary.to_csv(config.RFM_SUMMARY_CSV)
    plotting.plot_segment_bars(summary)
    plotting.plot_segment_treemap(summary)
    champ = summary.loc["Champions"]
    _update_headline(
        snapshot_date=str(rfm.snapshot_date(tx).date()),
        champions_pct_customers=round(float(champ["Pct_Customers"]), 1),
        champions_pct_revenue=round(float(champ["Pct_Revenue"]), 1),
    )
    logger.info("Phase 2 done: %d segments", len(summary))
    return table


def load_rfm() -> pd.DataFrame:
    """Read rfm.csv back with the Segment column as an ordered categorical."""
    table = pd.read_csv(config.RFM_CSV, index_col="CustomerID")
    table["Segment"] = pd.Categorical(table["Segment"], categories=rfm.SEGMENT_ORDER, ordered=True)
    return table


def run_clustering() -> pd.DataFrame:
    """Phase 3: K-Means on log-scaled RFM, model selection, profiles, figures."""
    table = load_rfm()
    X, _ = clustering.prepare_features(table)
    evaluation = clustering.evaluate_k(X)
    evaluation.to_csv(config.CLUSTER_EVAL_CSV, index=False)
    k = clustering.choose_k(evaluation)
    km = clustering.fit_kmeans(X, k)
    labels = clustering.relabel_by_value(km.labels_, table)
    names = clustering.name_clusters(X, labels)
    profile = clustering.profile_clusters(table, labels, names)
    profile.to_csv(config.CLUSTER_PROFILE_CSV)

    clusters = pd.DataFrame({"Cluster": labels, "Cluster_Name": [names[l] for l in labels]}, index=table.index)
    coords, explained = clustering.pca_2d(X)
    clusters["PC1"], clusters["PC2"] = coords[:, 0], coords[:, 1]
    clusters.to_csv(config.CLUSTERS_CSV)

    plotting.plot_k_selection(evaluation, k)
    order = [names[i] for i in sorted(names)]  # cluster 0 (highest value) first -> palette slot 1
    plotting.plot_snake(clustering.snake_plot_data(X, labels, names), order)
    plotting.plot_pca(coords, clusters["Cluster_Name"], explained, order)
    plotting.plot_cluster_profile(profile)
    ct = clustering.segment_cluster_crosstab(table["Segment"], clusters["Cluster_Name"])
    ct = ct[[names[i] for i in sorted(names)]]
    plotting.plot_heatmap(
        ct, title="RFM segments map onto clusters: Champions ≈ VIP, Hibernating/Lost ≈ Dormant",
        subtitle="Row % — share of each RFM segment that falls into each K-Means cluster",
        name="12_segment_vs_cluster_heatmap", cbar_label="% of segment",
    )
    top = profile.sort_values("Pct_Revenue").iloc[-1]
    _update_headline(
        k=int(k),
        silhouette=round(float(evaluation.set_index("k").loc[k, "silhouette"]), 3),
        top_cluster_name=str(top["Cluster_Name"]),
        top_cluster_pct_customers=round(float(top["Pct_Customers"]), 1),
        top_cluster_pct_revenue=round(float(top["Pct_Revenue"]), 1),
    )
    logger.info("Phase 3 done: k=%d", k)
    return clusters


def run_clv() -> pd.DataFrame:
    """Phase 4: calibration/holdout validation, full BG/NBD + Gamma-Gamma fit, CLV."""
    tx = pd.read_parquet(config.CLEAN_PARQUET)
    flags = pd.read_parquet(config.CUSTOMER_FLAGS_PARQUET)
    fit_ids = flags.index[~flags["is_outlier"]]
    tx_fit = tx[tx["CustomerID"].isin(fit_ids)]

    # --- 1. calibration / holdout --------------------------------------------
    t0 = time.time()
    cal = clv.build_calibration_holdout(tx_fit)
    bg_cal = clv.fit_bgnbd(cal)
    horizon = int(cal["duration_holdout"].iloc[0])
    pred_hold = clv.expected_purchases(bg_cal, cal, horizon)
    metrics = clv.holdout_metrics(cal, pred_hold).as_dict()
    by_freq = clv.holdout_by_frequency(cal, pred_hold)
    by_freq.to_csv(config.CLV_VALIDATION_CSV, index=False)
    plotting.plot_holdout_by_frequency(by_freq, metrics)
    logger.info("Holdout validation done in %.0fs: %s", time.time() - t0, metrics)

    # --- 2. full-period fit ----------------------------------------------------
    summary_fit = clv.build_clv_summary(tx_fit, config.OBSERVATION_END)
    bg = clv.fit_bgnbd(summary_fit)
    repeat = summary_fit[summary_fit["frequency"] > 0]
    corr = float(repeat[["frequency", "monetary_value"]].corr().iloc[0, 1])
    gg = clv.fit_gamma_gamma(summary_fit)

    # --- 3. predict for EVERY customer (outliers scored with the same model) ---
    summary_all = clv.build_clv_summary(tx, config.OBSERVATION_END)
    out = summary_all.copy()
    out["Exp_Purchases_90d"] = clv.expected_purchases(bg, summary_all, 90)
    out["Exp_Purchases_365d"] = clv.expected_purchases(bg, summary_all, 365)
    out["P_Alive"] = clv.probability_alive(bg, summary_all)
    out["Exp_Spend"] = clv.expected_spend(gg, summary_all)
    out["CLV_12m"] = clv.predict_clv(bg, gg, summary_all)
    out["CLV_Decile"] = pd.qcut(out["CLV_12m"].rank(method="first"), 10, labels=range(1, 11)).astype(int)
    out["is_outlier"] = flags["is_outlier"].reindex(out.index).fillna(False).astype(bool)
    out.to_csv(config.CLV_CSV)

    # --- 4. figures --------------------------------------------------------------
    max_f = int(summary_fit["frequency"].quantile(0.99))
    max_T = int(summary_fit["T"].max())
    ep_mat, pa_mat = clv.frequency_recency_matrices(bg, max_f, max_T, t=90)
    plotting.plot_matrix(ep_mat, "Frequent buyers who bought recently are expected to buy most",
                         f"BG/NBD expected purchases in the next 90 days for a customer aged T={max_T} days",
                         "Expected purchases (90 days)", "14_frequency_recency_matrix")
    plotting.plot_matrix(pa_mat, "A frequent buyer who stopped long ago is probably gone",
                         f"BG/NBD probability that a customer aged T={max_T} days is still alive",
                         "P(alive)", "15_p_alive_matrix")
    plotting.plot_freq_monetary(summary_fit, corr)
    plotting.plot_clv_distribution(out["CLV_12m"])

    deciles = out.groupby("CLV_Decile").agg(Customers=("CLV_12m", "size"), Total_CLV=("CLV_12m", "sum"),
                                            Mean_CLV=("CLV_12m", "mean")).reset_index()
    deciles["Pct_CLV"] = 100 * deciles["Total_CLV"] / deciles["Total_CLV"].sum()
    plotting.plot_clv_deciles(deciles)

    params_bg = clv.model_params(bg)
    params_gg = clv.model_params(gg)
    _write_json(config.CLV_METRICS_JSON, {
        "holdout": metrics,
        "calibration_end": str(config.CALIBRATION_END.date()),
        "observation_end": str(config.OBSERVATION_END.date()),
        "holdout_days": horizon,
        "bgnbd_params_full": params_bg,
        "bgnbd_params_calibration": clv.model_params(bg_cal),
        "gamma_gamma_params": params_gg,
        "freq_monetary_pearson_r": corr,
        "n_fit_customers": int(len(summary_fit)),
        "n_gg_fit_customers": int((summary_fit["frequency"] > 0).sum()),
        "deciles": deciles.round(2).to_dict(orient="records"),
    })
    _update_headline(
        holdout_actual=metrics["actual_total"], holdout_predicted=round(metrics["predicted_total"], 0),
        holdout_pct_error=round(metrics["pct_error_total"], 2), holdout_mae=round(metrics["mae"], 3),
        holdout_rmse=round(metrics["rmse"], 3), baseline_mae=round(metrics["baseline_mae"], 3),
        baseline_rmse=round(metrics["baseline_rmse"], 3), gg_corr=round(corr, 3),
        total_clv_12m=round(float(out["CLV_12m"].sum()), 0), mean_clv_12m=round(float(out["CLV_12m"].mean()), 1),
        median_clv_12m=round(float(out["CLV_12m"].median()), 1),
        top_decile_clv_pct=round(float(deciles.loc[deciles["CLV_Decile"] == 10, "Pct_CLV"].iloc[0]), 1),
        expected_purchases_90d=round(float(out["Exp_Purchases_90d"].sum()), 0),
    )
    logger.info("Phase 4 done")
    return out


def run_actions() -> pd.DataFrame:
    """Phase 5: merge everything into customer_scores.csv + segment action plan."""
    table = load_rfm()
    clusters = pd.read_csv(config.CLUSTERS_CSV, index_col="CustomerID")
    clv_df = pd.read_csv(config.CLV_CSV, index_col="CustomerID")
    flags = pd.read_parquet(config.CUSTOMER_FLAGS_PARQUET)

    scores = table.join(clusters[["Cluster", "Cluster_Name"]]).join(clv_df).join(flags[["cancellation_rate"]])
    assert scores.index.is_unique and len(scores) == len(table), "customer_scores must be one row per customer"

    priority = actions.priority_retention_list(scores)
    scores["Priority_Retention"] = scores.index.isin(priority.index)
    scores["Recommended_Action"] = actions.assign_customer_actions(scores, priority.index)

    plan = actions.segment_action_plan(scores)
    plan.to_csv(config.ACTION_PLAN_CSV, index=False)
    plotting.plot_segment_value_map(plan)
    plotting.plot_heatmap(
        pd.crosstab(scores["Segment"], scores["CLV_Decile"], normalize="columns").mul(100).round(0),
        title="Top-decile CLV customers come overwhelmingly from Champions",
        subtitle="Column % — composition of each CLV decile by RFM segment",
        name="21_segment_by_clv_decile", cbar_label="% of decile", figsize=(12, 6.5),
    )

    top = scores[scores["CLV_Decile"] == 10]
    plotting.plot_top_decile_sources(
        top["Segment"].astype(str).value_counts(normalize=True).mul(100),
        top["Cluster_Name"].value_counts(normalize=True).mul(100),
    )

    cols = ["Recency", "Frequency", "Monetary", "R_Score", "F_Score", "M_Score", "RFM_Score", "FM_Score",
            "Segment", "Cluster", "Cluster_Name", "frequency", "recency", "T", "monetary_value",
            "Exp_Purchases_90d", "Exp_Purchases_365d", "P_Alive", "Exp_Spend", "CLV_12m", "CLV_Decile",
            "is_outlier", "cancellation_rate", "Priority_Retention", "Recommended_Action"]
    out = scores[cols].rename(columns={
        "frequency": "BG_frequency", "recency": "BG_recency", "T": "BG_T", "monetary_value": "BG_monetary_value",
    })
    out.reset_index().to_csv(config.CUSTOMER_SCORES_CSV, index=False, float_format="%.4f")

    prio_cols = ["Segment", "Cluster_Name", "Monetary", "Frequency", "Recency", "P_Alive", "CLV_12m", "CLV_if_Retained"]
    priority[prio_cols].reset_index().to_csv(config.PRIORITY_RETENTION_CSV, index=False, float_format="%.2f")

    _update_headline(
        n_priority_retention=int(len(priority)),
        priority_clv_if_retained=round(float(priority["CLV_if_Retained"].sum()), 0),
        priority_past_revenue=round(float(priority["Monetary"].sum()), 0),
        priority_threshold_clv_if_retained=round(priority.attrs["clv_if_retained_threshold"], 2),
        top_decile_from_champions_pct=round(float(100 * (top["Segment"] == "Champions").mean()), 1),
        top_decile_from_top_cluster_pct=round(float(100 * (top["Cluster"] == 0).mean()), 1),
    )
    logger.info("Phase 5 done: %d customers scored, %d on priority list", len(out), len(priority))
    return out
