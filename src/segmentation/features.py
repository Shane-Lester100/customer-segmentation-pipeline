"""Feature preparation: one-hot categoricals, split mixed codes, 0/1 binaries, scaling.

Each step is fitted once on the general population and then only applied, so the
customer data goes through exactly the same transformation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DecadeMovementRule, WealthLifeStageRule

StageHook = Callable[[str, object], None] | None


def onehot_columns(df: pd.DataFrame, categorical: Sequence[str]) -> list[str]:
    """Categoricals to one-hot encode, in a fixed order.

    Two-level text columns come first, then every column with three or more levels,
    sorted by number of levels (most first; ties keep the spec order). Two-level
    numeric columns are left to :class:`BinaryRecoder`.
    """
    present = [c for c in categorical if c in df.columns]
    levels = df[present].nunique()
    text_binary = [c for c in present if levels[c] == 2 and not is_numeric_dtype(df[c])]
    multi = levels[levels > 2]
    order = np.argsort(-multi.to_numpy(), kind="stable")
    return text_binary + multi.index[order].tolist()


def binary_columns(df: pd.DataFrame, categorical: Sequence[str]) -> list[str]:
    """Two-level numeric categoricals that are still in the frame."""
    present = [c for c in categorical if c in df.columns]
    levels = df[present].nunique()
    return [c for c in present if levels[c] == 2 and is_numeric_dtype(df[c])]


class CategoricalEncoder:
    """Fill gaps with each column's most common level, then one-hot encode."""

    def __init__(self, columns: Sequence[str]) -> None:
        self.columns = list(columns)
        self.imputer = SimpleImputer(strategy="most_frequent")
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._apply(df, fit=True)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._apply(df, fit=False)

    def _apply(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        df = df.copy()
        if not self.columns:
            return df
        block = df[self.columns]
        df[self.columns] = self.imputer.fit_transform(block) if fit else self.imputer.transform(block)
        filled = df[self.columns]
        encoded = self.encoder.fit_transform(filled) if fit else self.encoder.transform(filled)
        encoded = pd.DataFrame(
            encoded, columns=self.encoder.get_feature_names_out(self.columns), index=df.index
        )
        return pd.concat([df.drop(columns=self.columns), encoded], axis=1)


class MixedFeatureEngineer:
    """Split the two packed codes into four model-ready columns.

    decade_movement -> decade (interval) and movement (0/1)
    wealth_life_stage -> wealth band (tens digit) and life stage (ones digit)

    Gaps are filled with the most common code first. A code missing from the lookup
    gets no decade (the median imputer fills it later) and movement 0.
    """

    def __init__(self, decade_rule: DecadeMovementRule, wealth_rule: WealthLifeStageRule) -> None:
        self.decade_rule = decade_rule
        self.wealth_rule = wealth_rule
        self.imputer = SimpleImputer(strategy="most_frequent")

    @property
    def sources(self) -> list[str]:
        return [self.decade_rule.column, self.wealth_rule.column]

    @property
    def outputs(self) -> list[str]:
        return [*self.decade_rule.outputs, *self.wealth_rule.outputs]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._apply(df, fit=True)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._apply(df, fit=False)

    def _apply(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        df = df.copy()
        block = df[self.sources]
        df[self.sources] = self.imputer.fit_transform(block) if fit else self.imputer.transform(block)

        codes = pd.to_numeric(df[self.decade_rule.column])
        lookup = self.decade_rule.codes
        decade = codes.map({float(k): v[0] for k, v in lookup.items()})
        movement = codes.map({float(k): v[1] for k, v in lookup.items()}).fillna(0).astype("int64")

        digits = df[self.wealth_rule.column].astype(str)
        wealth = pd.to_numeric(digits.str[0])
        life_stage = pd.to_numeric(digits.str[1])

        df = df.drop(columns=self.sources)
        for name, values in zip(self.outputs, (decade, movement, wealth, life_stage), strict=True):
            df[name] = values
        return df


class BinaryRecoder:
    """Fill gaps with the most common value, then map two-level codes onto 0/1.

    Columns already coded 0/1 are left alone; anything else maps low -> 0, high -> 1.
    """

    def __init__(self, columns: Sequence[str]) -> None:
        self.columns = list(columns)
        self.imputer = SimpleImputer(strategy="most_frequent")
        self.recode: dict[str, dict[float, int]] = {}

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._impute(df, fit=True)
        self.recode = {}
        for column in self.columns:
            levels = sorted(df[column].dropna().unique())
            if len(levels) == 2 and set(levels) != {0, 1}:
                self.recode[column] = {levels[0]: 0, levels[1]: 1}
        return self._map(df)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._map(self._impute(df, fit=False))

    def _impute(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        df = df.copy()
        if self.columns:
            block = df[self.columns]
            df[self.columns] = (
                self.imputer.fit_transform(block) if fit else self.imputer.transform(block)
            )
        return df

    def _map(self, df: pd.DataFrame) -> pd.DataFrame:
        for column, mapping in self.recode.items():
            df[column] = df[column].map(mapping)
        return df


class FeatureScaler:
    """Median-impute and standardize every column that isn't two-level.

    Two-level columns (one-hot dummies and 0/1 flags) pass through unscaled.
    """

    def __init__(self) -> None:
        self.columns: list[str] = []
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()

    def fit_transform(self, df: pd.DataFrame, on_stage: StageHook = None) -> pd.DataFrame:
        self.columns = df.columns[df.nunique() != 2].tolist()
        return self._apply(df, fit=True, on_stage=on_stage)

    def transform(self, df: pd.DataFrame, on_stage: StageHook = None) -> pd.DataFrame:
        return self._apply(df, fit=False, on_stage=on_stage)

    def _apply(self, df: pd.DataFrame, fit: bool, on_stage: StageHook) -> pd.DataFrame:
        df = df.copy()
        block = df[self.columns]
        imputed = self.imputer.fit_transform(block) if fit else self.imputer.transform(block)
        if on_stage is not None:
            on_stage("impute", pd.DataFrame(imputed, columns=self.columns, index=df.index))
        df[self.columns] = self.scaler.fit_transform(imputed) if fit else self.scaler.transform(imputed)
        unfilled = df.columns[df.isna().any()].tolist()
        if unfilled:
            raise ValueError(
                f"two-level columns still have gaps and would reach PCA unfilled: {unfilled[:10]}"
            )
        return df
