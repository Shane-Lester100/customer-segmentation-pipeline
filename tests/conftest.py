import pytest

from segmentation import FeatureSpec, PipelineConfig, SegmentationPipeline
from segmentation.synthetic import generate


@pytest.fixture(scope="session")
def spec() -> FeatureSpec:
    return FeatureSpec.default()


@pytest.fixture(scope="session")
def config() -> PipelineConfig:
    return PipelineConfig.default()


@pytest.fixture(scope="session")
def data(spec, config):
    return generate(seed=7, n_population=6_000, n_customers=2_000, spec=spec, config=config)


@pytest.fixture(scope="session")
def fitted(data, spec, config) -> SegmentationPipeline:
    return SegmentationPipeline(spec, config).fit(data.population)
