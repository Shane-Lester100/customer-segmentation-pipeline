import numpy as np
import pandas as pd
import pytest

from segmentation import FeatureSpec
from segmentation.cleaning import (
    convert_missing_codes,
    drop_sparse_rows,
    find_sparse_columns,
    tukey_upper_fence,
)
from segmentation.synthetic import SPARSE_COLUMNS


def small_spec(rows):
    return FeatureSpec(pd.DataFrame(rows, columns=["feature", "group", "type", "missing_codes"]))


def test_unknown_codes_become_nan_in_numeric_and_text_columns():
    spec = small_spec(
        [
            ("score", "g", "ordinal", "-1|0"),
            ("code", "g", "mixed", "-1|XX"),
            ("region", "g", "categorical", "-1"),
            ("count", "g", "numeric", ""),
        ]
    )
    df = pd.DataFrame(
        {
            "score": [1, -1, 0, 3],
            "code": ["51", "XX", "-1", "24"],
            "region": ["E", "W", "-1", "E"],
            "count": [0, -1, 2, 3],
        }
    )
    out = convert_missing_codes(df, spec)
    assert out["score"].isna().tolist() == [False, True, True, False]
    assert out["code"].isna().tolist() == [False, True, True, False]
    assert out["region"].isna().tolist() == [False, False, True, False]  # "-1" text matches code -1
    assert out["count"].tolist() == [0, -1, 2, 3]  # no codes, untouched
    assert df["score"].tolist() == [1, -1, 0, 3]  # input not modified


def test_tukey_fence_matches_hand_calculation():
    # Q1 = 1.25, Q3 = 3.75, IQR = 2.5, fence = 3.75 + 1.5 * 2.5
    assert tukey_upper_fence(pd.Series([0, 1, 2, 3, 4, 100])) == pytest.approx(7.5)


def test_only_outlier_columns_are_flagged():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(1000, 12)), columns=[f"c{i}" for i in range(12)])
    for i, share in enumerate([0.02, 0.03, 0.04, 0.05, 0.03, 0.02, 0.04, 0.05, 0.03, 0.04]):
        df.loc[: int(share * 1000), f"c{i}"] = np.nan
    df.loc[:600, "c10"] = np.nan
    df.loc[:900, "c11"] = np.nan
    columns, fence = find_sparse_columns(df)
    assert columns == ["c10", "c11"]
    assert 50 < fence < 600


def test_row_fence_is_recomputed_for_each_dataset():
    tidy = pd.DataFrame(np.ones((100, 10)))
    tidy.iloc[:5, :8] = np.nan
    messy = pd.DataFrame(np.ones((100, 10)))
    messy.iloc[:, :2] = np.nan
    messy.iloc[:10, 2:9] = np.nan
    kept_tidy, tidy_report = drop_sparse_rows(tidy)
    kept_messy, messy_report = drop_sparse_rows(messy)
    assert tidy_report.fence == 0 and tidy_report.rows_dropped == 5
    assert messy_report.fence == 2 and messy_report.rows_dropped == 10
    assert len(kept_tidy) == 95 and len(kept_messy) == 90


def test_planted_sparse_columns_are_the_ones_dropped(data, spec):
    columns, _ = find_sparse_columns(convert_missing_codes(data.population, spec))
    assert set(columns) == set(SPARSE_COLUMNS)
