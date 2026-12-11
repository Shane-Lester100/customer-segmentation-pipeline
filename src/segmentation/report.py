"""Run the whole analysis, then summarize and save it."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .compare import cluster_profiles, compare_segments, top_traits
from .config import PipelineConfig
from .memory import MemoryUsage, track_memory
from .pipeline import Assignment, SegmentationPipeline, elbow_curve
from .spec import FeatureSpec


@dataclass
class AnalysisResult:
    pipeline: SegmentationPipeline
    population: Assignment
    customers: Assignment
    comparison: pd.DataFrame
    elbow: pd.DataFrame
    variance: pd.DataFrame
    profiles: pd.DataFrame
    memory: MemoryUsage
    seconds: float
    shape: dict[str, tuple[int, int]]


def run_analysis(
    population: pd.DataFrame,
    customers: pd.DataFrame,
    spec: FeatureSpec,
    config: PipelineConfig,
    track: bool = True,
) -> AnalysisResult:
    """Fit on the population, apply to customers, compare, and profile the clusters."""
    start = time.perf_counter()
    with track_memory(track) as memory:
        pipeline = SegmentationPipeline(spec, config).fit(population)
        customer_assignment = pipeline.predict(customers)
        elbow = elbow_curve(
            pipeline.population_scores_, range(1, config.elbow_max_k + 1), config.random_state
        )
    comparison = compare_segments(
        pipeline.population_.labels, customer_assignment.labels, config.n_clusters
    )
    profiles = cluster_profiles(
        pipeline.population_scaled_, pipeline.population_.labels, pipeline.scaler_.columns
    )
    return AnalysisResult(
        pipeline=pipeline,
        population=pipeline.population_,
        customers=customer_assignment,
        comparison=comparison,
        elbow=elbow,
        variance=pipeline.explained_variance(),
        profiles=profiles,
        memory=memory,
        seconds=time.perf_counter() - start,
        shape={"population": population.shape, "customers": customers.shape},
    )


def planted_alignment(labels: np.ndarray, index: pd.Index, segments: np.ndarray) -> pd.DataFrame:
    """For each cluster, the planted segment most of its rows came from."""
    table = pd.crosstab(pd.Series(labels, name="cluster"), pd.Series(segments[index], name="segment"))
    shares = table.div(table.sum(axis=1), axis=0)
    return pd.DataFrame({"segment": shares.idxmax(axis=1), "share_pct": shares.max(axis=1) * 100})


def summarize(result: AnalysisResult, truth: dict[str, np.ndarray] | None = None) -> dict:
    p = result.pipeline
    cfg = p.config
    variance = result.variance
    over = int(result.comparison.index[0])
    under = int(result.comparison.index[-1])
    summary: dict = {
        "rows": {
            "population": result.shape["population"][0],
            "customers": result.shape["customers"][0],
            "input_columns": result.shape["population"][1],
        },
        "sparse_columns": {"fence_missing_count": p.column_fence_, "dropped": p.sparse_columns_},
        "configured_drops": list(cfg.drop_features),
        "row_filter": {
            name: {
                "fence_missing_values": rows.fence,
                "rows_dropped": rows.rows_dropped,
                "dropped_pct": rows.dropped_share * 100,
            }
            for name, rows in (("population", result.population.rows), ("customers", result.customers.rows))
        },
        "features": {
            "total": len(p.feature_names),
            "scaled": len(p.scaler_.columns),
            "two_level_unscaled": len(p.feature_names) - len(p.scaler_.columns),
            "one_hot_sources": p.categorical_.columns,
            "binary_recoded": sorted(p.binary_.recode),
        },
        "pca": {
            "components": int(p.pca_.n_components_),
            "cumulative_variance_pct": float(variance["cumulative_pct"].iloc[-1]),
        },
        "kmeans": {"k": cfg.n_clusters},
        "elbow": _records(result.elbow),
        "comparison": result.comparison.reset_index().round(4).to_dict(orient="records"),
        "most_over_represented": {"cluster": over, **_traits(result.profiles, over)},
        "most_under_represented": {"cluster": under, **_traits(result.profiles, under)},
        "peak_memory_mb": result.memory.peak_mb,
        "seconds": result.seconds,
    }
    if truth is not None:
        summary["planted_alignment"] = {
            name: planted_alignment(assign.labels, assign.index, truth[name])
            .reset_index()
            .round(2)
            .to_dict(orient="records")
            for name, assign in (("population", result.population), ("customers", result.customers))
        }
    return summary


def _records(frame: pd.DataFrame) -> list[dict]:
    rounded = frame.round(4)
    return rounded.astype(object).where(rounded.notna(), None).to_dict(orient="records")


def _traits(profiles: pd.DataFrame, cluster: int) -> dict:
    high, low = top_traits(profiles, cluster)
    return {"highest": high.round(2).to_dict(), "lowest": low.round(2).to_dict()}


def write_outputs(result: AnalysisResult, summary: dict, folder: str | Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, default=_jsonable), encoding="utf-8")
    result.comparison.to_csv(folder / "cluster_comparison.csv")
    result.elbow.to_csv(folder / "elbow.csv", index=False)
    result.variance.to_csv(folder / "explained_variance.csv", index=False)
    result.profiles.to_csv(folder / "cluster_profiles.csv")
    pd.concat(
        [
            pd.DataFrame({"dataset": name, "row": assign.index, "cluster": assign.labels})
            for name, assign in (("population", result.population), ("customers", result.customers))
        ]
    ).to_csv(folder / "assignments.csv", index=False)
    return folder


def _jsonable(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value)}")


def render(summary: dict) -> str:
    rows, pop_f, cust_f = summary["rows"], summary["row_filter"]["population"], summary["row_filter"]["customers"]
    lines = [
        f"Population {rows['population']:,} rows x {rows['input_columns']} columns; "
        f"customers {rows['customers']:,} rows",
        f"Sparse columns dropped (Tukey fence {summary['sparse_columns']['fence_missing_count']:,.1f} missing): "
        + ", ".join(summary["sparse_columns"]["dropped"]),
        f"Row fence, population: more than {pop_f['fence_missing_values']:g} missing -> "
        f"{pop_f['rows_dropped']:,} rows dropped ({pop_f['dropped_pct']:.1f}%)",
        f"Row fence, customers:  more than {cust_f['fence_missing_values']:g} missing -> "
        f"{cust_f['rows_dropped']:,} rows dropped ({cust_f['dropped_pct']:.1f}%)",
        f"Features: {summary['features']['total']} ({summary['features']['scaled']} scaled, "
        f"{summary['features']['two_level_unscaled']} two-level left as 0/1)",
        f"PCA: {summary['pca']['components']} components explain "
        f"{summary['pca']['cumulative_variance_pct']:.1f}% of variance",
        "",
        "Elbow (mean squared distance to nearest centroid):",
    ]
    for row in summary["elbow"]:
        change = "" if row["pct_change"] is None else f"  ({row['pct_change']:+.1f}%)"
        lines.append(f"  k={row['k']:<2} {row['mean_sq_distance']:8.3f}{change}")
    lines += ["", f"k-means with k = {summary['kmeans']['k']}. Share of rows per cluster:",
              "  cluster  population  customers  ratio  representation"]
    for row in summary["comparison"]:
        lines.append(
            f"  {row['cluster']:>7}  {row['population_pct']:9.1f}%  {row['customer_pct']:8.1f}%  "
            f"{row['ratio']:5.2f}  {row['representation']}"
        )
    for key, label in (
        ("most_over_represented", "Most over-represented"),
        ("most_under_represented", "Most under-represented"),
    ):
        info = summary[key]
        high = ", ".join(f"{k} {v:+.2f}" for k, v in info["highest"].items())
        low = ", ".join(f"{k} {v:+.2f}" for k, v in info["lowest"].items())
        lines.append(f"{label} cluster {info['cluster']}: highest {high}; lowest {low}")
    if "planted_alignment" in summary:
        lines.append("Planted segment behind each cluster (population rows kept):")
        for row in summary["planted_alignment"]["population"]:
            lines.append(f"  cluster {row['cluster']}: {row['share_pct']:.1f}% {row['segment']}")
    if summary["peak_memory_mb"] is not None:
        lines.append(f"Peak traced memory: {summary['peak_memory_mb']:,.1f} MB")
    lines.append(f"Run time: {summary['seconds']:.1f} s")
    return "\n".join(lines)
