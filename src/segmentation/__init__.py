"""Customer segmentation: clean survey-style data, reduce with PCA, cluster with k-means,
and compare where customers land against the general population."""

from .compare import cluster_shares, compare_segments
from .config import PipelineConfig
from .pipeline import SegmentationPipeline, elbow_curve
from .spec import FeatureSpec

__all__ = [
    "FeatureSpec",
    "PipelineConfig",
    "SegmentationPipeline",
    "cluster_shares",
    "compare_segments",
    "elbow_curve",
]
__version__ = "1.0.0"
