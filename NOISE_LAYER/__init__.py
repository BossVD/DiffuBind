"""Unified degradation layers used by watermark training and evaluation."""

from .build_noise_layer import MixedNoiseLayer, build_noise_layer, get_noise_layer_type
from .branches import (
    OrderedDegradationBranch, BRANCH_ORDER, canonical_noise_name,
    normalize_noise_config, force_branch_probability,
)
from .operators import DegradationOperator

__all__ = [
    "MixedNoiseLayer",
    "build_noise_layer",
    "get_noise_layer_type",
    "OrderedDegradationBranch",
    "DegradationOperator",
    "BRANCH_ORDER",
    "canonical_noise_name",
    "normalize_noise_config",
    "force_branch_probability",
]
