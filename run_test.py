"""Run OCR pipeline on a test PDF and save JSON output."""
import sys
import os

# Add the parent directory to path so we can import the package
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Now change imports to absolute
import json
import time
from pathlib import Path

# Import modules directly (avoiding relative imports issue)
import types as ocr_types
import ocr
import layout
import sections
import candidates
import scoring
import validation
import semantics
import assembly
from utils.debug import PipelineLogger, set_logger

def run_test():
    input_file = "tests/invoice_1813663.pdf"
    output_file = "output/invoice_1813663.json"
    
    # Ensure output directory exists
    os.makedirs("output", exist_ok=True)
    
    # Set up logging
    logger = PipelineLogger(verbose=True, trace_rejections=True, trace_decisions=True)
    set_logger(logger)
    
    print(f"Processing: {input_file}")
    start_time = time.time()
    
    # Stage 1: OCR
    print("Stage 1: OCR...")
    tokens = ocr.run_ocr(input_file, logger=logger, dpi=300, language="eng")
    
    # Stage 2: Layout Detection
    print("Stage 2: Layout Detection...")
    layout_result = layout.detect_layout(tokens, logger=logger)
    
    # Stage 3: Section Detection
    print("Stage 3: Section Detection...")
    sections_result = sections.detect_sections(layout_result, logger=logger)
    
    # Stage 4: Candidate Extraction
    print("Stage 4: Candidate Extraction...")
    candidates_result = candidates.extract_candidates(tokens, layout_result, logger=logger, min_confidence=0.3)
    
    # Stage 5: Scoring
    print("Stage 5: Scoring...")
    ranked = scoring.score_candidates(candidates_result, logger=logger)
    
    # Stage 6: Validation
    print("Stage 6: Validation...")
    validated = validation.validate_candidates(ranked, logger=logger)
    
    # Stage 7: Semantic Attribution
    print("Stage 7: Semantic Attribution...")
    semantic_entities = semantics.assign_semantics(validated, sections_result, layout_result, logger=logger)
    
    # Stage 8: Assembly
    print("Stage 8: Assembly...")
    final_document = assembly.assemble_document(
        semantic_entities, layout_result, 
        job_id=tokens.job_id, source_file=input_file, logger=logger
    )
    
    # Format output
    output = assembly.format_output(final_document)
    output_json = json.dumps(output, indent=2, ensure_ascii=False)
    
    # Save to file
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(output_json)
    
    execution_time = (time.time() - start_time) * 1000
    print(f"\nPipeline complete!")
    print(f"Entities: {len(final_document.entities)}")
    print(f"Tables: {len(final_document.tables)}")
    print(f"Time: {execution_time:.0f}ms")
    print(f"Output saved to: {output_file}")

if __name__ == "__main__":
    run_test()
