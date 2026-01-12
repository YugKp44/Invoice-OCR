"""
Pipeline Orchestrator - Main Entry Point

Orchestrates the complete OCR pipeline execution.
All stages run in-memory with no intermediate file I/O.

Pipeline Flow:
    1. OCR: Extract tokens from document
    2. Layout: Detect document layout blocks
    3. Sections: Identify document sections
    4. Candidates: Extract field candidates
    5. Scoring: Rank candidates
    6. Validation: Validate and filter candidates
    7. Semantics: Assign business roles
    8. Assembly: Build final output

Usage:
    from ocr_pipeline import run_pipeline, PipelineConfig
    
    config = PipelineConfig(debug=True)
    result = run_pipeline("invoice.pdf", config)
    print(result.to_json())
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any

from .types import (
    OCRResult, LayoutResult, SectionResult,
    CandidateResult, FinalDocument
)
from .ocr import run_ocr
from .layout import detect_layout
from .sections import detect_sections
from .candidates import extract_candidates
from .scoring import score_candidates
from .validation import validate_candidates
from .selection import select_best_candidates, SelectionResult
from .semantics import assign_semantics
from .assembly import assemble_document, format_output, validate_output
from .utils.debug import (
    PipelineLogger, StageStats, dump_intermediate, set_logger
)


@dataclass
class PipelineConfig:
    """
    Configuration for pipeline execution.
    
    Attributes:
        debug: Enable debug mode with verbose logging
        dump_intermediates: Save intermediate outputs to disk
        trace_rejections: Log each rejection with details
        trace_decisions: Log decision paths
        output_dir: Directory for debug outputs
        min_confidence: Minimum OCR confidence threshold
        language: OCR language code
        dpi: DPI for PDF rendering
    """
    debug: bool = False
    dump_intermediates: bool = False
    trace_rejections: bool = False
    trace_decisions: bool = False
    output_dir: str = "./debug_output"
    min_confidence: float = 0.3
    language: str = "eng"
    dpi: int = 300


@dataclass
class PipelineResult:
    """
    Complete pipeline execution result.
    
    Attributes:
        document: Final assembled document
        execution_time_ms: Total processing time
        stage_stats: Statistics for each stage
        validation_report: Output validation report
    """
    document: FinalDocument
    execution_time_ms: float
    stage_stats: Dict[str, StageStats] = field(default_factory=dict)
    validation_report: Dict[str, Any] = field(default_factory=dict)


def run_pipeline(
    input_file: str,
    config: Optional[PipelineConfig] = None
) -> PipelineResult:
    """
    Run the complete OCR pipeline on an input file.
    
    This is the main entry point for document processing.
    
    Args:
        input_file: Path to PDF or image file
        config: Pipeline configuration (uses defaults if None)
        
    Returns:
        PipelineResult with final document and statistics
        
    Raises:
        FileNotFoundError: If input file doesn't exist
        ValueError: If file type is not supported
    """
    config = config or PipelineConfig()
    start_time = time.time()
    
    # Set up logging
    logger = PipelineLogger(
        verbose=config.debug,
        trace_rejections=config.trace_rejections,
        trace_decisions=config.trace_decisions
    )
    set_logger(logger)
    
    logger.info(f"Starting pipeline: {input_file}")
    
    # Stage 1: OCR
    tokens = run_ocr(
        input_file,
        logger=logger,
        dpi=config.dpi,
        language=config.language
    )
    
    if config.dump_intermediates:
        dump_intermediate(tokens, "01_ocr", config.output_dir, tokens.job_id)
    
    # Stage 2: Layout Detection
    layout = detect_layout(tokens, logger=logger)
    
    if config.dump_intermediates:
        dump_intermediate(layout, "02_layout", config.output_dir, tokens.job_id)
    
    # Stage 3: Section Detection
    sections = detect_sections(layout, logger=logger)
    
    if config.dump_intermediates:
        dump_intermediate(sections, "03_sections", config.output_dir, tokens.job_id)
    
    # Stage 4: Candidate Extraction
    candidates = extract_candidates(
        tokens,
        layout,
        logger=logger,
        min_confidence=config.min_confidence
    )
    
    if config.dump_intermediates:
        dump_intermediate(candidates, "04_candidates", config.output_dir, tokens.job_id)
    
    # Stage 5: Scoring
    ranked = score_candidates(candidates, logger=logger)
    
    if config.dump_intermediates:
        dump_intermediate(
            {"candidates": [c.to_dict() for c in ranked]},
            "05_scored",
            config.output_dir,
            tokens.job_id
        )
    
    # Stage 6: Validation
    validated = validate_candidates(ranked, logger=logger)
    
    if config.dump_intermediates:
        dump_intermediate(
            {"candidates": [c.to_dict() for c in validated]},
            "06_validated",
            config.output_dir,
            tokens.job_id
        )
    
    # Stage 6.5: Ranking-Based Selection (NEW)
    # This replaces hard rejection with soft ranking
    selection_result = select_best_candidates(
        validated,
        sections,
        layout,
        logger=logger
    )
    
    if config.dump_intermediates:
        dump_intermediate(
            selection_result.to_dict(),
            "06b_selection",
            config.output_dir,
            tokens.job_id
        )
    
    # Stage 7: Semantic Attribution
    semantic_entities = assign_semantics(
        validated,
        sections,
        layout,
        logger=logger
    )
    
    if config.dump_intermediates:
        dump_intermediate(semantic_entities, "07_semantics", config.output_dir, tokens.job_id)
    
    # Stage 8: Assembly
    final_document = assemble_document(
        semantic_entities,
        layout,
        job_id=tokens.job_id,
        source_file=input_file,
        logger=logger
    )
    
    if config.dump_intermediates:
        dump_intermediate(final_document, "08_final", config.output_dir, tokens.job_id)
    
    # Complete
    execution_time = (time.time() - start_time) * 1000
    logger.info(f"Pipeline complete: {len(final_document.entities)} entities in {execution_time:.0f}ms")
    
    # Validate output
    validation_report = validate_output(final_document)
    
    if validation_report["warnings"]:
        logger.warning(f"Validation warnings: {validation_report['warnings']}")
    
    # Collect stage stats
    stage_stats = {}
    for stat in logger.stage_stats:
        stage_stats[stat.stage_name] = stat
    
    return PipelineResult(
        document=final_document,
        execution_time_ms=execution_time,
        stage_stats=stage_stats,
        validation_report=validation_report
    )


def run_pipeline_json(
    input_file: str,
    config: Optional[PipelineConfig] = None
) -> str:
    """
    Run pipeline and return JSON string output.
    
    Convenience function for CLI and API usage.
    
    Args:
        input_file: Path to PDF or image file
        config: Pipeline configuration
        
    Returns:
        JSON string of formatted output
    """
    result = run_pipeline(input_file, config)
    output = format_output(result.document)
    return json.dumps(output, indent=2, ensure_ascii=False)


def main():
    """
    CLI entry point for running the pipeline.
    
    Usage:
        python -m ocr_pipeline.pipeline <input_file> [--debug]
    """
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run OCR pipeline on a document"
    )
    parser.add_argument(
        "input_file",
        help="Path to PDF or image file"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode"
    )
    parser.add_argument(
        "--dump",
        action="store_true",
        help="Dump intermediate outputs"
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Output file path (default: stdout)"
    )
    parser.add_argument(
        "--trace-rejections",
        action="store_true",
        help="Trace rejection reasons"
    )
    parser.add_argument(
        "--trace-decisions",
        action="store_true",
        help="Trace decision paths"
    )
    
    args = parser.parse_args()
    
    # Build config
    config = PipelineConfig(
        debug=args.debug,
        dump_intermediates=args.dump,
        trace_rejections=args.trace_rejections,
        trace_decisions=args.trace_decisions
    )
    
    try:
        result = run_pipeline(args.input_file, config)
        output = format_output(result.document)
        output_json = json.dumps(output, indent=2, ensure_ascii=False)
        
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(output_json)
            print(f"Output written to: {args.output}")
        else:
            print(output_json)
        
        # Print summary to stderr
        print(f"\nSummary: {len(result.document.entities)} entities, {len(result.document.tables)} tables in {result.execution_time_ms:.0f}ms", file=sys.stderr)
        
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
