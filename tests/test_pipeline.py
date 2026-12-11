import copy

import numpy as np
import pytest

from segmentation import SegmentationPipeline, compare_segments, elbow_curve
from segmentation.cleaning import convert_missing_codes, tukey_upper_fence
from segmentation.synthetic import SEGMENTS, SPARSE_COLUMNS


def test_fit_learns_expected_structure(fitted, data):
    assert set(fitted.sparse_columns_) == set(SPARSE_COLUMNS)
    assert len(fitted.feature_names) == 90
    assert len(fitted.scaler_.columns) == 50
    assert fitted.pca_.n_components_ == 40
    assert len(fitted.population_.labels) == fitted.population_rows_.rows_kept
    assert 0.10 < fitted.population_rows_.dropped_share < 0.25
    assert sorted(fitted.binary_.recode) == ["gender", "insurance_type"]
    ratios = fitted.pca_.explained_variance_ratio_
    assert np.all(np.diff(ratios) <= 0) and 0.7 < ratios.sum() < 1.0


def test_customers_are_transformed_without_refitting(fitted, data):
    pipe = copy.deepcopy(fitted)
    before = {
        "sparse": list(pipe.sparse_columns_),
        "scale_mean": pipe.scaler_.scaler.mean_.copy(),
        "median": pipe.scaler_.imputer.statistics_.copy(),
        "components": pipe.pca_.components_.copy(),
        "centers": pipe.kmeans_.cluster_centers_.copy(),
        "categories": [c.copy() for c in pipe.categorical_.encoder.categories_],
        "mixed_modes": pipe.mixed_.imputer.statistics_.copy(),
    }
    assignment = pipe.predict(data.customers)
    assert pipe.sparse_columns_ == before["sparse"]
    np.testing.assert_array_equal(pipe.scaler_.scaler.mean_, before["scale_mean"])
    np.testing.assert_array_equal(pipe.scaler_.imputer.statistics_, before["median"])
    np.testing.assert_array_equal(pipe.pca_.components_, before["components"])
    np.testing.assert_array_equal(pipe.kmeans_.cluster_centers_, before["centers"])
    for now, then in zip(pipe.categorical_.encoder.categories_, before["categories"], strict=True):
        np.testing.assert_array_equal(now, then)
    assert list(pipe.mixed_.imputer.statistics_) == list(before["mixed_modes"])
    assert len(assignment.labels) == assignment.rows.rows_kept


def test_customer_row_fence_comes_from_customer_data(fitted, data, spec):
    assignment = fitted.predict(data.customers)
    converted = convert_missing_codes(data.customers, spec).drop(columns=fitted.sparse_columns_)
    assert assignment.rows.fence == tukey_upper_fence(converted.isna().sum(axis=1))


def test_same_seed_gives_identical_results(data, spec, config):
    first = SegmentationPipeline(spec, config).fit(data.population)
    second = SegmentationPipeline(spec, config).fit(data.population)
    np.testing.assert_array_equal(first.population_.labels, second.population_.labels)
    np.testing.assert_allclose(first.kmeans_.cluster_centers_, second.kmeans_.cluster_centers_, atol=1e-12)
    np.testing.assert_array_equal(first.pca_.explained_variance_ratio_, second.pca_.explained_variance_ratio_)


def test_over_represented_cluster_is_the_planted_customer_segment(fitted, data):
    customers = fitted.predict(data.customers)
    table = compare_segments(fitted.population_.labels, customers.labels, 4)
    assert table["population_pct"].sum() == pytest.approx(100)
    assert table["customer_pct"].sum() == pytest.approx(100)
    top = table.index[0]
    assert table.loc[top, "ratio"] > 1.5 and table.loc[top, "representation"] == "over"
    planted = data.population_segments[fitted.population_.index[fitted.population_.labels == top]]
    assert SEGMENTS[np.bincount(planted).argmax()] == "affluent_event_seekers"


def test_elbow_curve_is_reproducible_and_decreasing(fitted):
    scores = fitted.population_scores_[:2000]
    first = elbow_curve(scores, range(1, 7), random_state=0)
    second = elbow_curve(scores, range(1, 7), random_state=0)
    np.testing.assert_allclose(first["sse"], second["sse"], rtol=1e-12)
    assert (np.diff(first["sse"]) < 0).all()


def test_predict_before_fit_raises(spec, config, data):
    with pytest.raises(RuntimeError, match="fit"):
        SegmentationPipeline(spec, config).predict(data.customers)
