"""Phase 5 — turning scores into ONE concrete marketing action per segment.

The rule book below is deliberately specific (channel, offer, timing) and each
action comes with the single KPI that tells you whether it worked.
"""
from __future__ import annotations

import pandas as pd

# One action + one KPI per RFM segment.
SEGMENT_ACTIONS: dict[str, dict[str, str]] = {
    "Champions": {
        "action": "VIP early access: preview the Christmas/seasonal range 6 weeks before launch with a named "
                  "account contact — no discounts (they buy anyway; protect margin).",
        "kpi": "Revenue per customer next 90 days vs. last year (target: +10%)",
    },
    "Loyal Customers": {
        "action": "Tiered loyalty points with double points on orders above £500 plus a monthly personalised "
                  "'buy again' email built from their past baskets.",
        "kpi": "Orders per customer per quarter",
    },
    "Potential Loyalists": {
        "action": "Enrol in the loyalty programme and send a 10%-off code valid 30 days on their next order, "
                  "with a bundle of products complementary to what they bought.",
        "kpi": "30-day next-order conversion rate",
    },
    "New Customers": {
        "action": "3-email welcome series over 14 days (brand story, best-sellers, free shipping on 2nd order).",
        "kpi": "% placing a 2nd order within 60 days",
    },
    "Promising": {
        "action": "Free shipping on the next order over £100 + recommendations based on their first basket.",
        "kpi": "2nd-purchase conversion within 45 days",
    },
    "Need Attention": {
        "action": "7-day limited-time 10% offer on their top two product categories (urgency + relevance).",
        "kpi": "Offer redemption rate within 7 days",
    },
    "About to Sleep": {
        "action": "'New arrivals' re-engagement email with a £10 voucher on orders over £50, sent once.",
        "kpi": "Click-to-purchase rate within 30 days",
    },
    "At Risk": {
        "action": "Personalised win-back email with a 15% voucher sent in August, before the autumn gift-buying peak; phone follow-up for the "
                  "highest-CLV ones.",
        "kpi": "60-day reactivation rate",
    },
    "Can't Lose Them": {
        "action": "Account-manager phone call + 20% win-back offer and a 2-question 'why did you stop?' survey.",
        "kpi": "90-day reactivation rate and revenue recovered",
    },
    "Hibernating": {
        "action": "One low-cost seasonal catalogue email (no discount) and exclude from paid retargeting.",
        "kpi": "Reactivation rate per £ of marketing cost",
    },
    "Lost": {
        "action": "Single 'last chance' 25% offer, then move to a low-frequency list and reallocate the budget.",
        "kpi": "Final-offer response rate; marketing cost saved",
    },
}

PRIORITY_ACTION = (
    "PRIORITY RETENTION: high predicted value but P(alive) is low — personal outreach from an account "
    "manager within 7 days, with a tailored 15–20% reactivation offer."
)


def priority_retention_list(
    scores: pd.DataFrame, clv_quantile: float = 0.60, p_alive_max: float = 0.5
) -> pd.DataFrame:
    """Customers with HIGH value at stake but LOW probability of still being active.

    BG/NBD's CLV already multiplies by P(alive), so a customer who is probably
    gone automatically gets a small CLV. To find valuable customers who are
    slipping away we use **CLV if retained** = CLV / P(alive), i.e. the value
    they would bring if they are in fact still a customer.

    Args:
        scores: customer table with ``CLV_12m``, ``P_Alive`` and ``frequency``.
        clv_quantile: "high value" = CLV-if-retained above this quantile
            (computed among repeat customers).
        p_alive_max: "low P(alive)" threshold.

    Returns:
        The qualifying customers sorted by CLV-if-retained, descending.
    """
    s = scores.copy()
    s["CLV_if_Retained"] = s["CLV_12m"] / s["P_Alive"].clip(lower=1e-3)
    # One-time buyers always have P(alive)=1 in BG/NBD, so restrict to repeat buyers.
    repeat = s[s["frequency"] > 0]
    threshold = repeat["CLV_if_Retained"].quantile(clv_quantile)
    out = repeat[(repeat["CLV_if_Retained"] >= threshold) & (repeat["P_Alive"] < p_alive_max)]
    out = out.sort_values("CLV_if_Retained", ascending=False)
    out.attrs["clv_if_retained_threshold"] = float(threshold)
    return out


def segment_action_plan(scores: pd.DataFrame) -> pd.DataFrame:
    """Final table: Segment | # customers | % revenue | avg CLV | avg P(alive) | action | KPI.

    Args:
        scores: customer table with Segment, Monetary, CLV_12m, P_Alive.
    """
    total_rev = scores["Monetary"].sum()
    plan = scores.groupby("Segment", observed=True).agg(
        Customers=("Monetary", "size"),
        Revenue=("Monetary", "sum"),
        Avg_CLV_12m=("CLV_12m", "mean"),
        Total_CLV_12m=("CLV_12m", "sum"),
        Avg_P_Alive=("P_Alive", "mean"),
    )
    plan["Pct_Revenue"] = 100 * plan["Revenue"] / total_rev
    plan["Pct_CLV"] = 100 * plan["Total_CLV_12m"] / scores["CLV_12m"].sum()
    plan = plan.reset_index()
    plan["Segment"] = plan["Segment"].astype(str)
    plan["Action"] = plan["Segment"].map(lambda s: SEGMENT_ACTIONS[s]["action"])
    plan["KPI"] = plan["Segment"].map(lambda s: SEGMENT_ACTIONS[s]["kpi"])
    cols = ["Segment", "Customers", "Pct_Revenue", "Avg_CLV_12m", "Pct_CLV", "Avg_P_Alive", "Action", "KPI"]
    return plan[cols].sort_values("Avg_CLV_12m", ascending=False).round(
        {"Pct_Revenue": 1, "Avg_CLV_12m": 0, "Pct_CLV": 1, "Avg_P_Alive": 3}
    ).reset_index(drop=True)


def assign_customer_actions(scores: pd.DataFrame, priority_ids: pd.Index) -> pd.Series:
    """Recommended action per customer: segment action, overridden for the priority list."""
    action = scores["Segment"].astype(str).map(lambda s: SEGMENT_ACTIONS[s]["action"])
    action.loc[action.index.isin(priority_ids)] = PRIORITY_ACTION
    return action
