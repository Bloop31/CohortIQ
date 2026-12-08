"""Phase 3 — K-Means clustering on RFM features.

Why log1p + StandardScaler?
---------------------------
K-Means assigns points to the nearest centroid by *Euclidean distance*, so:

1. **Skew.** Frequency and Monetary are extremely right-skewed (a handful of
   customers spend 100x the median). On the raw scale those few points would
   dominate the distances and get their own clusters, while 95% of customers
   would be squashed into one blob. ``log1p`` (= log(1 + x), safe for zeros)
   compresses the long tail so differences are *relative* (2 vs 4 orders
   matters as much as 50 vs 100).
2. **Units.** Recency is in days (0–740), Frequency in orders (1–400),
   Monetary in pounds (up to ~£600k). Without scaling, the feature with the
   biggest numbers decides everything. ``StandardScaler`` gives each feature
   mean 0 and std 1 so all three count equally.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src import config

FEATURES: list[str] = ["Recency", "Frequency", "Monetary"]


def prepare_features(rfm: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """log1p-transform then standardise R, F, M.

    Returns:
        (X, scaler): X has shape (n_customers, 3) and the fitted scaler.
    """
    logged = np.log1p(rfm[FEATURES].astype(float))
    scaler = StandardScaler()
    X = scaler.fit_transform(logged)
    return X, scaler


def evaluate_k(
    X: np.ndarray, k_values: range = range(2, 11), random_state: int = config.RANDOM_SEED
) -> pd.DataFrame:
    """Fit K-Means for each k and record inertia and silhouette score.

    * **Inertia** (within-cluster sum of squared distances) always falls as k
      grows; we look for the "elbow" where extra clusters stop paying off.
    * **Silhouette** (−1..1) measures how much closer a point is to its own
      cluster than to the next-nearest one; higher = better separated.
    """
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, labels)})
    return pd.DataFrame(rows)


def choose_k(evaluation: pd.DataFrame, preferred: tuple[int, ...] = (4, 5, 6)) -> int:
    """Pick k with the highest silhouette among business-friendly values (4–6 default).

    Silhouette is almost always highest at k=2 on RFM data, but two clusters
    ("good" vs "bad" customers) are too coarse to drive different marketing
    actions. So we restrict the search to ``preferred`` and take the best
    silhouette there; the elbow plot is used as a visual cross-check.
    """
    pref = evaluation[evaluation["k"].isin(preferred)]
    return int(pref.loc[pref["silhouette"].idxmax(), "k"])


def fit_kmeans(X: np.ndarray, k: int, random_state: int = config.RANDOM_SEED) -> KMeans:
    """Fit the final K-Means model (n_init=10 restarts, fixed seed)."""
    return KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)


def relabel_by_value(labels: np.ndarray, rfm: pd.DataFrame) -> np.ndarray:
    """Renumber clusters so 0 = highest mean Monetary, 1 = next, ...

    K-Means label numbers are arbitrary; ordering them by value makes plots
    and tables easier to read and stable across runs.
    """
    means = pd.Series(rfm["Monetary"].to_numpy()).groupby(labels).mean().sort_values(ascending=False)
    mapping = {old: new for new, old in enumerate(means.index)}
    return np.array([mapping[l] for l in labels])


def name_clusters(X: np.ndarray, labels: np.ndarray) -> dict[int, str]:
    """Give each cluster a business name from its *standardised* centroid.

    ``r`` = mean standardised log-recency (positive = long time since purchase)
    ``v`` = mean of standardised log-frequency and log-monetary (positive = valuable)

    =================  ===========================
    condition          name
    =================  ===========================
    v > 0.8, r < 0     VIP Champions
    v > 0,   r < 0     Engaged Regulars
    v > 0,   r >= 0    Lapsing Mid-Value
    v <= 0,  r < 0     Recent Low-Spenders
    v <= 0,  r >= 0    Dormant Low-Value
    =================  ===========================
    """
    df = pd.DataFrame(X, columns=FEATURES)
    df["cluster"] = labels
    cent = df.groupby("cluster").mean()
    names: dict[int, str] = {}
    for c, row in cent.iterrows():
        r = row["Recency"]
        v = (row["Frequency"] + row["Monetary"]) / 2
        if v > 0.8 and r < 0:
            name = "VIP Champions"
        elif v > 0 and r < 0:
            name = "Engaged Regulars"
        elif v > 0:
            name = "Lapsing Mid-Value"
        elif r < 0:
            name = "Recent Low-Spenders"
        else:
            name = "Dormant Low-Value"
        # make names unique if two clusters land in the same bucket
        if name in names.values():  # k > 5 can create duplicates
            name = f"{name} {sum(n.startswith(name) for n in names.values()) + 1}"
        names[int(c)] = name
    return names


def profile_clusters(rfm: pd.DataFrame, labels: np.ndarray, names: dict[int, str]) -> pd.DataFrame:
    """Size, revenue share and mean R/F/M for each cluster."""
    df = rfm[FEATURES].copy()
    df["Cluster"] = labels
    prof = df.groupby("Cluster").agg(
        Customers=("Recency", "size"),
        Mean_Recency=("Recency", "mean"),
        Mean_Frequency=("Frequency", "mean"),
        Mean_Monetary=("Monetary", "mean"),
        Revenue=("Monetary", "sum"),
    )
    prof["Pct_Customers"] = 100 * prof["Customers"] / prof["Customers"].sum()
    prof["Pct_Revenue"] = 100 * prof["Revenue"] / prof["Revenue"].sum()
    prof.insert(0, "Cluster_Name", [names[c] for c in prof.index])
    return prof.round(2)


def snake_plot_data(X: np.ndarray, labels: np.ndarray, names: dict[int, str]) -> pd.DataFrame:
    """Long-format mean standardised feature value per cluster (for a snake plot)."""
    df = pd.DataFrame(X, columns=FEATURES)
    df["Cluster"] = [names[l] for l in labels]
    return df.groupby("Cluster")[FEATURES].mean().reset_index().melt(
        id_vars="Cluster", var_name="Feature", value_name="Standardised value"
    )


def pca_2d(X: np.ndarray, random_state: int = config.RANDOM_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Project the 3 standardised features to 2 principal components.

    Returns:
        (coords, explained_variance_ratio)
    """
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X)
    return coords, pca.explained_variance_ratio_


def segment_cluster_crosstab(segments: pd.Series, cluster_names: pd.Series, normalize: str | bool = "index") -> pd.DataFrame:
    """RFM segment × cluster crosstab (row-normalised % by default)."""
    ct = pd.crosstab(segments, cluster_names, normalize=normalize)
    return (100 * ct).round(1) if normalize else ct
