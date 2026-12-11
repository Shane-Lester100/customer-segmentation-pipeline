"""Missing-data handling: unknown codes to NaN, then Tukey-fence column and row filters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from .spec import FeatureSpec


def convert_missing_codes(df: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """Replace every feature's "unknown" codes with NaN.

    Numbers are matched against numeric columns and the text form of each code is
    matched against text columns, so a code of -1 also catches the string "-1" in a
    column that holds values such as "XX".
    """
    out = df.copy()
    for feature, codes in spec.missing_codes().items():
        if not codes:
            continue
        column = out[feature]
        if is_numeric_dtype(column):
            targets: list = [c for c in codes if not isinstance(c, str)]
        else:
            targets = [str(c) for c in codes]
        if targets:
            out[feature] = column.replace(targets, np.nan)
    return out


def tukey_upper_fence(values: pd.Series, multiplier: float = 1.5) -> float:
    """Q3 + multiplier * IQR, with pandas' default (linear) quantiles."""
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    return float(q3 + multiplier * (q3 - q1))


def find_sparse_columns(df: pd.DataFrame, multiplier: float = 1.5) -> tuple[list[str], float]:
    """Columns whose missing count sits above the Tukey upper fence."""
    counts = df.isna().sum()
    fence = tukey_upper_fence(counts, multiplier)
    return counts.index[counts > fence].tolist(), fence


@dataclass(frozen=True)
class RowFilterReport:
    rows_in: int
    rows_dropped: int
    fence: float

    @property
    def rows_kept(self) -> int:
        return self.rows_in - self.rows_dropped

    @property
    def dropped_share(self) -> float:
        return self.rows_dropped / self.rows_in if self.rows_in else 0.0


def drop_sparse_rows(
    df: pd.DataFrame, multiplier: float = 1.5
) -> tuple[pd.DataFrame, RowFilterReport]:
    """Drop rows whose missing count sits above this frame's own Tukey fence.

    The fence is recomputed for every dataset on purpose: row positions can't carry
    over from one dataset to another, so the method is reused rather than the cut-off.
    """
    counts = df.isna().sum(axis=1)
    fence = tukey_upper_fence(counts, multiplier)
    keep = counts <= fence
    report = RowFilterReport(rows_in=len(df), rows_dropped=int((~keep).sum()), fence=fence)
    return df.loc[keep], report
