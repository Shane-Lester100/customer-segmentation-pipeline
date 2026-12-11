import pandas as pd
import pytest

from segmentation import FeatureSpec, PipelineConfig
from segmentation.spec import FEATURE_TYPES, parse_missing_codes


@pytest.mark.parametrize(
    "text, expected",
    [
        ("-1|0", (-1, 0)),
        ("-1|0|9", (-1, 0, 9)),
        ("-1|XX", (-1, "XX")),
        ("XX", ("XX",)),
        ("", ()),
        (None, ()),
        (" -1 | 0 ", (-1, 0)),
    ],
)
def test_parse_missing_codes(text, expected):
    assert parse_missing_codes(text) == expected


def test_bundled_spec_is_valid(spec):
    assert len(spec.features) == 75
    assert set(spec.table["type"]) <= FEATURE_TYPES
    assert spec.table["feature"].is_unique
    assert spec.missing_codes()["wealth_life_stage"] == (-1, "XX")


def test_spec_rejects_unknown_type():
    table = pd.DataFrame({"feature": ["a"], "group": ["g"], "type": ["weird"], "missing_codes": [""]})
    with pytest.raises(ValueError, match="unknown feature types"):
        FeatureSpec(table)


def test_check_columns_reports_mismatch(spec, data):
    with pytest.raises(ValueError, match="missing"):
        spec.check_columns(data.population.drop(columns=["age_band"]))


def test_config_round_trip(config):
    assert PipelineConfig.from_dict(config.to_dict()) == config


def test_config_rejects_unknown_setting(config):
    raw = config.to_dict() | {"n_component": 10}
    with pytest.raises(ValueError, match="unknown pipeline settings"):
        PipelineConfig.from_dict(raw)
