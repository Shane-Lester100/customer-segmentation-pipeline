"""End-to-end pipeline: fit on the general population, then apply to any other dataset."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from .cleaning import RowFilterReport, convert_missing_codes, drop_sparse_rows, find_sparse_columns
from .config import PipelineConfig
from .features import (
    BinaryRecoder,
    CategoricalEncoder,
    FeatureScaler,
    MixedFeatureEngineer,
    StageHook,
    binary_columns,
    onehot_columns,
)
from .spec import FeatureSpec


@dataclass(frozen=True)
class Assignment:
    """Cluster labels for the rows that survived cleaning."""

    labels: np.ndarray
    index: pd.Index
    rows: RowFilterReport


class SegmentationPipeline:
    """Clean, encode, scale, reduce with PCA and cluster with k-means.

    ``fit`` learns everything from the general population. ``predict`` reuses those
    fitted pieces on another dataset without refitting any of them. The one thing it
    recomputes is the row-missingness fence, which is a deliberate choice: the
    dropped columns stay fixed so the model always sees the same features.
    """

    def __init__(self, spec: FeatureSpec, config: PipelineConfig) -> None:
        self.spec = spec
        self.config = config
        self.sparse_columns_: list[str] | None = None

    # ------------------------------------------------------------------ fitting
    def fit(self, population: pd.DataFrame, on_stage: StageHook = None) -> SegmentationPipeline:
        cfg = self.config
        emit = on_stage or (lambda name, value: None)
        self.spec.check_columns(population)

        df = convert_missing_codes(population, self.spec)
        emit("missing_codes", df)

        self.sparse_columns_, self.column_fence_ = find_sparse_columns(df, cfg.fence_multiplier)
        df = df.drop(columns=self.sparse_columns_)
        emit("drop_columns", df)

        df, self.population_rows_ = drop_sparse_rows(df, cfg.fence_multiplier)
        emit("drop_rows", df)

        df = df.drop(columns=list(cfg.drop_features))
        emit("drop_features", df)

        categorical = self.spec.of_type("categorical")
        self.categorical_ = CategoricalEncoder(onehot_columns(df, categorical))
        df = self.categorical_.fit_transform(df)
        emit("encode_categoricals", df)

        self.mixed_ = MixedFeatureEngineer(cfg.decade_movement, cfg.wealth_life_stage)
        df = self.mixed_.fit_transform(df)
        emit("engineer_mixed", df)

        self.binary_ = BinaryRecoder(binary_columns(df, categorical))
        df = self.binary_.fit_transform(df)
        emit("recode_binary", df)

        self.scaler_ = FeatureScaler()
        scaled = self.scaler_.fit_transform(df, on_stage=on_stage)
        emit("scale", scaled)

        self.pca_ = PCA(n_components=cfg.n_components, random_state=cfg.random_state)
        scores = self.pca_.fit_transform(scaled)
        emit("pca", scores)

        self.kmeans_ = KMeans(n_clusters=cfg.n_clusters, random_state=cfg.random_state, n_init="auto")
        self.kmeans_.fit(scores)
        self.population_ = Assignment(self.kmeans_.predict(scores), scaled.index, self.population_rows_)
        self.population_scores_ = scores
        self.population_scaled_ = scaled
        return self

    # ------------------------------------------------------------------ applying
    def clean(
        self, df: pd.DataFrame, on_stage: StageHook = None
    ) -> tuple[pd.DataFrame, RowFilterReport]:
        """Run the fitted cleaning and encoding steps on a new dataset."""
        self._check_fitted()
        emit = on_stage or (lambda name, value: None)
        self.spec.check_columns(df)

        out = convert_missing_codes(df, self.spec)
        emit("missing_codes", out)
        out = out.drop(columns=self.sparse_columns_)
        emit("drop_columns", out)
        out, rows = drop_sparse_rows(out, self.config.fence_multiplier)
        emit("drop_rows", out)
        out = out.drop(columns=list(self.config.drop_features))
        emit("drop_features", out)
        out = self.categorical_.transform(out)
        emit("encode_categoricals", out)
        out = self.mixed_.transform(out)
        emit("engineer_mixed", out)
        out = self.binary_.transform(out)
        emit("recode_binary", out)
        return out, rows

    def transform(
        self, df: pd.DataFrame, on_stage: StageHook = None
    ) -> tuple[pd.DataFrame, np.ndarray, RowFilterReport]:
        """Cleaned-and-scaled features plus PCA scores for a new dataset."""
        emit = on_stage or (lambda name, value: None)
        cleaned, rows = self.clean(df, on_stage)
        scaled = self.scaler_.transform(cleaned, on_stage=on_stage)
        emit("scale", scaled)
        scores = self.pca_.transform(scaled)
        emit("pca", scores)
        return scaled, scores, rows

    def predict(self, df: pd.DataFrame, on_stage: StageHook = None) -> Assignment:
        scaled, scores, rows = self.transform(df, on_stage)
        return Assignment(self.kmeans_.predict(scores), scaled.index, rows)

    # ------------------------------------------------------------------ helpers
    @property
    def feature_names(self) -> list[str]:
        self._check_fitted()
        return list(self.pca_.feature_names_in_)

    def explained_variance(self) -> pd.DataFrame:
        self._check_fitted()
        ratio = self.pca_.explained_variance_ratio_
        return pd.DataFrame(
            {
                "component": np.arange(1, len(ratio) + 1),
                "variance_pct": ratio * 100,
                "cumulative_pct": np.cumsum(ratio) * 100,
            }
        )

    def component_weights(self, component: int) -> pd.Series:
        """Feature weights of one principal component (0-based), largest first."""
        self._check_fitted()
        weights = pd.Series(self.pca_.components_[component], index=self.feature_names)
        return weights.sort_values(ascending=False)

    def _check_fitted(self) -> None:
        if self.sparse_columns_ is None:
            raise RuntimeError("call fit() before applying the pipeline")


def elbow_curve(scores: np.ndarray, k_values: range, random_state: int) -> pd.DataFrame:
    """Sum of squared distances to the nearest centroid for each candidate k.

    One random generator is shared across the fits so the whole curve is reproducible
    from a single seed.
    """
    rng = np.random.RandomState(random_state)
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=rng, n_init="auto").fit(scores)
        sse = float(np.abs(model.score(scores)))
        rows.append({"k": k, "sse": sse, "mean_sq_distance": sse / scores.shape[0]})
    table = pd.DataFrame(rows)
    table["pct_change"] = table["mean_sq_distance"].pct_change() * 100
    return table
