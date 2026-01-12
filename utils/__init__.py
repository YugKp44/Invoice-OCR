"""
Utility modules for the OCR Pipeline.

- geometry: Bounding box operations, spatial calculations
- text: Text normalization, pattern matching helpers
- debug: Logging, tracing, intermediate output dumping
"""

from .geometry import (
    BoundingBox,
    compute_union_bbox,
    compute_horizontal_overlap,
    compute_distance,
    get_vertical_zone,
    get_horizontal_zone,
    is_spatially_near,
)
from .text import (
    normalize_text,
    clean_candidate_value,
    is_alpha_dominant,
    extract_tokens_from_text,
)
from .debug import (
    PipelineLogger,
    StageStats,
    dump_intermediate,
)

__all__ = [
    "BoundingBox",
    "compute_union_bbox",
    "compute_horizontal_overlap",
    "compute_distance",
    "get_vertical_zone",
    "get_horizontal_zone",
    "is_spatially_near",
    "normalize_text",
    "clean_candidate_value",
    "is_alpha_dominant",
    "extract_tokens_from_text",
    "PipelineLogger",
    "StageStats",
    "dump_intermediate",
]
