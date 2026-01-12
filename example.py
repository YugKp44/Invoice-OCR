"""
Example: Running the OCR Pipeline
"""

from ocr_pipeline import run_pipeline, PipelineConfig


def main():
    """Run pipeline on a document."""
    # Basic usage
    # result = run_pipeline("invoice.pdf")
    
    # With debug options
    config = PipelineConfig(
        debug=True,
        trace_rejections=True,
        trace_decisions=True
    )
    
    # result = run_pipeline("invoice.pdf", config)
    # print(result.document.to_json())
    
    print("Usage: python -m ocr_pipeline.pipeline <file.pdf> --debug")


if __name__ == "__main__":
    main()
