"""Compare where customers land against where the general population lands."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def cluster_shares(labels: Sequence[int], n_clusters: int) -> pd.Series:
    """Percentage of rows in each cluster (clusters with no rows show 0)."""
    labels = pd.Series(np.asarray(labels))
    counts = labels.value_counts().reindex(range(n_clusters), fill_value=0)
    shares = counts * 100 / len(labels)
    shares.index.name = "cluster"
    return shares


def compare_segments(
    population_labels: Sequence[int], customer_labels: Sequence[int], n_clusters: int
) -> pd.DataFrame:
    """Customer share vs population share per cluster, most over-represented first."""
    table = pd.DataFrame(
        {
            "population_pct": cluster_shares(population_labels, n_clusters),
            "customer_pct": cluster_shares(customer_labels, n_clusters),
        }
    )
    table["difference_pp"] = table["customer_pct"] - table["population_pct"]
    with np.errstate(divide="ignore", invalid="ignore"):
        table["ratio"] = table["customer_pct"] / table["population_pct"]
    table["representation"] = np.where(table["difference_pp"] > 0, "over", "under")
    return table.sort_values("ratio", ascending=False)


def cluster_profiles(scaled: pd.DataFrame, labels: Sequence[int], columns: Sequence[str]) -> pd.DataFrame:
    """Mean standardized value of each scaled feature per cluster.

    The scaler was fitted on the general population, so 0 is the population average
    and +1 means one standard deviation above it.
    """
    frame = scaled[list(columns)].copy()
    frame["cluster"] = np.asarray(labels)
    return frame.groupby("cluster").mean().T


def top_traits(profiles: pd.DataFrame, cluster: int, n: int = 4) -> tuple[pd.Series, pd.Series]:
    """The n highest and n lowest features for one cluster."""
    column = profiles[cluster].sort_values(ascending=False)
    return column.head(n), column.tail(n).iloc[::-1]
