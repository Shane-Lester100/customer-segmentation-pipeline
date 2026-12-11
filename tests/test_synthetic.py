import numpy as np
import pandas as pd

from segmentation.cleaning import convert_missing_codes
from segmentation.datasets import load_table
from segmentation.synthetic import SEGMENTS, SPARSE_COLUMNS, build_rules, generate, write_dataset


def test_same_seed_same_data_and_new_seed_new_data(spec, config):
    a = generate(seed=11, n_population=1_500, n_customers=500, spec=spec, config=config)
    b = generate(seed=11, n_population=1_500, n_customers=500, spec=spec, config=config)
    c = generate(seed=12, n_population=1_500, n_customers=500, spec=spec, config=config)
    pd.testing.assert_frame_equal(a.population, b.population)
    pd.testing.assert_frame_equal(a.customers, b.customers)
    np.testing.assert_array_equal(a.population_segments, b.population_segments)
    assert not a.population.equals(c.population)


def test_csv_round_trip_is_lossless(tmp_path, spec, config):
    data = generate(seed=3, n_population=1_500, n_customers=500, spec=spec, config=config)
    paths = write_dataset(data, tmp_path)
    pd.testing.assert_frame_equal(load_table(paths["population"], spec), data.population)
    pd.testing.assert_frame_equal(load_table(paths["customers"], spec), data.customers)


def test_every_spec_column_has_a_generation_rule(spec, config):
    assert set(build_rules(config)) == set(spec.features)


def test_planted_missing_data_patterns(data, spec):
    converted = convert_missing_codes(data.population, spec)
    share = converted.isna().mean()
    assert (share[list(SPARSE_COLUMNS)] > 0.30).all()
    assert share.drop(list(SPARSE_COLUMNS)).max() < 0.20
    per_row = converted.drop(columns=list(SPARSE_COLUMNS)).isna().sum(axis=1)
    heavy = (per_row > 10).mean()
    assert 0.10 < heavy < 0.25  # the block of careless or unmatched rows
    assert per_row.median() <= 2


def test_careless_rows_favour_the_middle_of_the_scale(data, spec):
    converted = convert_missing_codes(data.population, spec)
    per_row = converted.drop(columns=list(SPARSE_COLUMNS)).isna().sum(axis=1)
    traits = [c for c in converted.columns if c.startswith("trait_")]
    middle_share = (converted.loc[per_row > 10, traits] == 4).mean().mean()
    normal_share = (converted.loc[per_row <= 2, traits] == 4).mean().mean()
    assert middle_share > normal_share + 0.15


def test_customers_over_sample_one_segment(data):
    target = SEGMENTS.index("affluent_event_seekers")
    population_share = (data.population_segments == target).mean()
    customer_share = (data.customer_segments == target).mean()
    assert customer_share > 2.5 * population_share


def test_feature_types_cover_every_kind(spec, data):
    kinds = set(spec.table["type"])
    assert kinds == {"categorical", "ordinal", "numeric", "interval", "mixed"}
    assert data.population["wealth_life_stage"].dropna().str.fullmatch(r"\d\d|XX|-1").all()
    assert set(data.population["region_flag"].dropna()) == {"E", "W"}
