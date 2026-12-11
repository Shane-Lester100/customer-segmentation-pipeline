import numpy as np
import pandas as pd
import pytest

from segmentation.config import DecadeMovementRule, WealthLifeStageRule
from segmentation.features import (
    BinaryRecoder,
    CategoricalEncoder,
    FeatureScaler,
    MixedFeatureEngineer,
    binary_columns,
    onehot_columns,
)


def test_onehot_order_puts_text_binaries_first_then_most_levels():
    df = pd.DataFrame(
        {
            "three_a": [1, 2, 3, 1, 2, 3],
            "region": ["E", "W", "E", "W", "E", "E"],
            "five": [1, 2, 3, 4, 5, 1],
            "flag": [0, 1, 0, 1, 0, 1],
            "three_b": [7, 8, 9, 7, 8, 9],
        }
    )
    order = onehot_columns(df, ["three_a", "region", "five", "flag", "three_b"])
    assert order == ["region", "five", "three_a", "three_b"]  # ties keep spec order
    assert binary_columns(df, ["three_a", "region", "five", "flag", "three_b"]) == ["flag"]


@pytest.mark.filterwarnings("ignore:Found unknown categories")
def test_categorical_encoder_fills_with_mode_and_reuses_fit():
    train = pd.DataFrame({"kind": [1.0, 1.0, 2.0, np.nan], "keep": [5, 6, 7, 8]})
    encoder = CategoricalEncoder(["kind"])
    out = encoder.fit_transform(train)
    assert list(out.columns) == ["keep", "kind_1.0", "kind_2.0"]
    assert out["kind_1.0"].tolist() == [1, 1, 0, 1]  # the gap took the most common level
    unseen = encoder.transform(pd.DataFrame({"kind": [3.0, np.nan], "keep": [1, 2]}))
    assert unseen[["kind_1.0", "kind_2.0"]].to_numpy().tolist() == [[0, 0], [1, 0]]


def test_mixed_codes_split_into_four_columns():
    rule = DecadeMovementRule("dm", {1: (1, 0), 2: (1, 1), 3: (2, 0), 4: (2, 1)})
    df = pd.DataFrame(
        {
            "other": [0, 0, 0, 0, 0],
            "dm": [1.0, 4.0, np.nan, 4.0, 9.0],
            "wl": ["51", "24", "24", np.nan, "13"],
        }
    )
    out = MixedFeatureEngineer(rule, WealthLifeStageRule("wl")).fit_transform(df)
    assert list(out.columns) == ["other", "decade", "movement", "wealth", "life_stage"]
    assert out["movement"].tolist() == [0, 1, 1, 1, 0]  # gap -> most common code (4); 9 unknown -> 0
    assert out["decade"].tolist()[:4] == [1, 2, 2, 2]
    assert np.isnan(out["decade"].iloc[4])  # unknown code: no decade, filled later by the median
    assert out["wealth"].tolist() == [5, 2, 2, 2, 1]
    assert out["life_stage"].tolist() == [1, 4, 4, 4, 3]


def test_binary_recoder_maps_one_two_codes_and_keeps_zero_one():
    train = pd.DataFrame({"sex": [1.0, 2.0, 2.0, np.nan], "flag": [0.0, 1.0, np.nan, 0.0]})
    recoder = BinaryRecoder(["sex", "flag"])
    out = recoder.fit_transform(train)
    assert out["sex"].tolist() == [0, 1, 1, 1]
    assert out["flag"].tolist() == [0, 1, 0, 0]
    assert recoder.transform(pd.DataFrame({"sex": [np.nan, 1.0], "flag": [1.0, np.nan]}))["sex"].tolist() == [1, 0]


def test_scaler_standardizes_only_multi_level_columns():
    df = pd.DataFrame({"score": [1.0, 2.0, np.nan, 4.0, 5.0], "flag": [0, 1, 0, 1, 1]})
    scaler = FeatureScaler()
    out = scaler.fit_transform(df)
    assert scaler.columns == ["score"]
    assert out["flag"].tolist() == [0, 1, 0, 1, 1]
    assert out["score"].mean() == pytest.approx(0.0)
    assert out["score"].std(ddof=0) == pytest.approx(1.0)


def test_scaler_refuses_gaps_in_unscaled_columns():
    df = pd.DataFrame({"score": [1.0, 2.0, 3.0, 4.0], "flag": [0.0, 1.0, np.nan, 1.0]})
    with pytest.raises(ValueError, match="still have gaps"):
        FeatureScaler().fit_transform(df)
