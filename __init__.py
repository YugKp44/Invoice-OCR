"""
OCR Pipeline - Modular Function-Based Document Processing

A deterministic, rule-based OCR pipeline for document processing.
Refactored from microservices into a single, debuggable codebase.

Architecture:
    - Pure functions at each stage
    - In-memory data flow (no JSON file handoffs)
    - Full debug tracing support
    - Missing > Wrong principle throughout

Stages:
    1. OCR: Raw text extraction + tokenization
    2. Layout: Geometric block detection
    3. Sections: Document section classification
    4. Candidates: Rule-based field extraction
    5. Scoring: Candidate ranking (advisory)
    6. Validation: Constraint checking (authoritative)
    7. Semantics: Business role attribution
    8. Assembly: Final document reconstruction
"""

__version__ = "1.0.0"

from .pipeline import run_pipeline, PipelineConfig
from .ocr import run_ocr
from .layout import detect_layout
from .sections import detect_sections
from .candidates import extract_candidates
from .scoring import score_candidates
from .validation import validate_candidates
from .selection import select_best_candidates, SelectionResult, FieldSelection
from .semantics import assign_semantics
from .assembly import assemble_document

__all__ = [
    "run_pipeline",
    "PipelineConfig",
    "run_ocr",
    "detect_layout",
    "detect_sections",
    "extract_candidates",
    "score_candidates",
    "validate_candidates",
    "select_best_candidates",
    "SelectionResult",
    "FieldSelection",
    "assign_semantics",
    "assemble_document",
]
