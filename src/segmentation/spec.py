"""Feature spec: the per-column contract the pipeline relies on.

The spec is a small CSV with one row per input column:

    feature,group,type,missing_codes,description
    age_band,person,ordinal,-1|0|9,"Age band, 1 = youngest to 4 = oldest"

``type`` is one of categorical, ordinal, numeric, interval or mixed.
``missing_codes`` lists the values that mean "unknown", separated by ``|``.
"""

from __future__ import annotations

import math
from importlib import resources
from pathlib import Path

import pandas as pd

FEATURE_TYPES = frozenset({"categorical", "ordinal", "numeric", "interval", "mixed"})
REQUIRED_COLUMNS = ("feature", "group", "type", "missing_codes")

Code = int | float | str


def parse_missing_codes(text: object) -> tuple[Code, ...]:
    """Parse ``"-1|0"`` into ``(-1, 0)`` and ``"-1|XX"`` into ``(-1, "XX")``.

    Numeric tokens become numbers and anything else stays text. Blank means no codes.
    """
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ()
    codes: list[Code] = []
    for token in str(text).split("|"):
        token = token.strip()
        if not token:
            continue
        try:
            codes.append(int(token))
        except ValueError:
            try:
                codes.append(float(token))
            except ValueError:
                codes.append(token)
    return tuple(codes)


class FeatureSpec:
    """Column types and missing-value codes for one dataset."""

    def __init__(self, table: pd.DataFrame) -> None:
        absent = [c for c in REQUIRED_COLUMNS if c not in table.columns]
        if absent:
            raise ValueError(f"spec is missing required columns: {absent}")
        table = table.copy()
        table["missing_codes"] = table["missing_codes"].fillna("")
        unknown_types = sorted(set(table["type"]) - FEATURE_TYPES)
        if unknown_types:
            raise ValueError(f"unknown feature types in spec: {unknown_types}")
        duplicated = table.loc[table["feature"].duplicated(), "feature"].tolist()
        if duplicated:
            raise ValueError(f"features listed more than once: {duplicated}")
        self.table = table.reset_index(drop=True)

    @classmethod
    def from_csv(cls, path: str | Path) -> FeatureSpec:
        return cls(pd.read_csv(path, dtype=str, keep_default_na=False))

    @classmethod
    def default(cls) -> FeatureSpec:
        """The spec for the bundled synthetic dataset."""
        source = resources.files("segmentation").joinpath("config/feature_spec.csv")
        with source.open("r", encoding="utf-8") as handle:
            return cls(pd.read_csv(handle, dtype=str, keep_default_na=False))

    @property
    def features(self) -> list[str]:
        return self.table["feature"].tolist()

    def of_type(self, kind: str) -> list[str]:
        if kind not in FEATURE_TYPES:
            raise ValueError(f"unknown feature type: {kind}")
        return self.table.loc[self.table["type"] == kind, "feature"].tolist()

    def type_of(self, feature: str) -> str:
        return str(self.table.loc[self.table["feature"] == feature, "type"].iloc[0])

    def missing_codes(self) -> dict[str, tuple[Code, ...]]:
        return {
            row.feature: parse_missing_codes(row.missing_codes)
            for row in self.table.itertuples(index=False)
        }

    def check_columns(self, df: pd.DataFrame) -> None:
        """Raise if the data's columns don't match the spec."""
        expected, actual = set(self.features), set(df.columns)
        if expected != actual:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"columns don't match the spec: missing {missing[:10]}, unexpected {extra[:10]}"
            )
