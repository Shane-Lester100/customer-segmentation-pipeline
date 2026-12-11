"""Reading input tables consistently."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .spec import FeatureSpec


def load_table(path: str | Path, spec: FeatureSpec | None = None) -> pd.DataFrame:
    """Read a CSV with one dtype per column.

    ``low_memory=False`` stops pandas from guessing types chunk by chunk, which can
    leave one column holding both numbers and strings. Columns whose missing codes
    include text (such as ``XX``) are always read as text.
    """
    dtype = None
    if spec is not None:
        dtype = {
            feature: str
            for feature, codes in spec.missing_codes().items()
            if any(isinstance(code, str) for code in codes)
        }
    return pd.read_csv(path, low_memory=False, dtype=dtype)
