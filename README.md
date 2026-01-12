# OCR Pipeline - Modular Function-Based Implementation

A refactored, single-codebase OCR pipeline that replaces the microservices architecture.

## Overview

This pipeline processes documents (PDFs, images) to extract structured data using:
- **Rule-based extraction** (no ML)
- **Deterministic processing** (reproducible results)
- **In-memory execution** (no intermediate file I/O)

## Prerequisites

### Tesseract OCR

This pipeline requires **Tesseract OCR** to be installed on your system.

**Windows:**
```bash
# Using winget
winget install UB-Mannheim.TesseractOCR

# Or download from: https://github.com/UB-Mannheim/tesseract/wiki
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt install tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

After installation, ensure Tesseract is in your PATH:
```bash
tesseract --version
```

If not in PATH (Windows), add `C:\Program Files\Tesseract-OCR` to your system PATH, or set it temporarily:
```powershell
$env:PATH = "C:\Program Files\Tesseract-OCR;$env:PATH"
```

## Directory Structure

```
ocr_pipeline/
│
├── __init__.py          # Package exports
├── pipeline.py          # Main orchestrator
├── types.py             # Data type definitions
│
├── ocr.py               # OCR + tokenization
├── layout.py            # Layout block detection
├── sections.py          # Document section detection
├── candidates.py        # Rule-based field extraction
├── scoring.py           # Candidate ranking
├── validation.py        # Constraint validation
├── semantics.py         # Business role attribution
├── assembly.py          # Final document construction
│
├── example.py           # Usage examples
│
├── tests/               # Test PDF files
│
├── output/              # JSON output directory
│
└── utils/
    ├── __init__.py
    ├── geometry.py      # Bounding box operations
    ├── text.py          # Text normalization
    └── debug.py         # Logging and tracing
```

## Quick Start

### Important: Package Structure

This package uses relative imports, so it must be run as a Python module from the **parent directory** of the `ocr_pipeline` folder.

**Setup:**
```bash
# Create proper package structure
mkdir my_project
cd my_project
# Clone or copy this repository as 'ocr_pipeline' folder
git clone <repo-url> ocr_pipeline
```

### Command Line Usage

```bash
# Run from the PARENT directory of ocr_pipeline
cd my_project

# Basic usage
python -m ocr_pipeline.pipeline path/to/invoice.pdf

# With debug output
python -m ocr_pipeline.pipeline path/to/invoice.pdf --debug

# Save to file
python -m ocr_pipeline.pipeline path/to/invoice.pdf -o output/result.json

# Full tracing
python -m ocr_pipeline.pipeline path/to/invoice.pdf --debug --trace-rejections --trace-decisions

# Example with test files
python -m ocr_pipeline.pipeline ocr_pipeline/tests/invoice_1813663.pdf -o ocr_pipeline/output/invoice_1813663.json --debug
```

### Python API Usage

```python
from ocr_pipeline import run_pipeline

result = run_pipeline("invoice.pdf")
print(result.document.to_json())
```

### With Configuration

```python
from ocr_pipeline import run_pipeline, PipelineConfig

config = PipelineConfig(
    debug=True,                # Verbose logging
    dump_intermediates=True,   # Save intermediate outputs
    trace_rejections=True,     # Log rejection reasons
    trace_decisions=True       # Log decision paths
)

result = run_pipeline("invoice.pdf", config)
```

## Pipeline Flow

```
INPUT FILE (PDF/Image)
        │
        ▼
┌───────────────────┐
│    1. OCR         │  Extract raw text tokens with bounding boxes
│    (ocr.py)       │  Output: OCRResult
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  2. LAYOUT        │  Group tokens into layout blocks
│  (layout.py)      │  Output: LayoutResult
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  3. SECTIONS      │  Detect document sections (header, party info, etc.)
│  (sections.py)    │  Output: SectionResult
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  4. CANDIDATES    │  Extract field candidates using regex patterns
│  (candidates.py)  │  Output: CandidateResult
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  5. SCORING       │  Compute base scores (advisory only)
│  (scoring.py)     │  Output: List[ScoredCandidate]
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  6. VALIDATION    │  Apply SOFT constraints (no hard rejection)
│  (validation.py)  │  Output: List[ValidatedCandidate]
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  6.5 SELECTION    │  Ranking-based field selection (NEW)
│  (selection.py)   │  Output: SelectionResult
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  7. SEMANTICS     │  Assign business roles (seller/buyer, etc.)
│  (semantics.py)   │  Output: SemanticResult
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  8. ASSEMBLY      │  Build final document output
│  (assembly.py)    │  Output: FinalDocument
└───────────────────┘
        │
        ▼
    JSON OUTPUT
```

## Output Format

```json
{
  "job_id": "abc123",
  "source_file": "invoice.pdf",
  "parties": {
    "SELLER": {
      "name": "ABC Company Ltd",
      "gstin": "29AABCU9603R1ZM",
      "address": "123 Main St, City"
    },
    "BUYER": {
      "name": "XYZ Corp",
      "gstin": "27AABCT1234D1ZM"
    },
    "INVOICE": {
      "invoice_number": "INV-2024-001",
      "invoice_date": "15/01/2024"
    },
    "TOTALS": {
      "subtotal": "10,000.00",
      "cgst": "900.00",
      "sgst": "900.00",
      "grand_total": "11,800.00"
    }
  },
  "entities": [...],
  "tables": [...],
  "metadata": {
    "pipeline_version": "1.0.0",
    "processing_timestamp": "2024-01-15T10:30:00"
  }
}
```

## Candidate Types

The pipeline extracts these candidate types:

| Type | Examples | Patterns |
|------|----------|----------|
| DATE | 15/01/2024, Jan 15, 2024 | DD/MM/YYYY, Mon DD, YYYY, etc. |
| AMOUNT | Rs. 10,000.00, $500.00 | Currency prefixes, comma formatting |
| IDENTIFIER | INV-001, GSTIN, PAN, IFSC | Invoice numbers, tax IDs |
| PERCENTAGE | 18%, 5.0% | Tax rates |
| QUANTITY | 10 Nos, Qty: 5 | Item counts |

## Semantic Roles

Validated candidates are assigned semantic roles:

### Party Roles
- SELLER_NAME, SELLER_ADDRESS, SELLER_GSTIN, SELLER_PAN
- BUYER_NAME, BUYER_ADDRESS, BUYER_GSTIN, BUYER_PAN

### Document Fields
- INVOICE_NUMBER, INVOICE_DATE, DUE_DATE, PO_NUMBER

### Financial Fields
- SUBTOTAL, TAX_AMOUNT, CGST, SGST, IGST, TOTAL, GRAND_TOTAL

## Debug Features

### Rejection Tracing
See why fields were rejected:

```
[validation] REJECTED: format_invalid | Item: "ABC"
  Reason: too_short (length < 3)
```

### Decision Tracing
See how party roles are assigned:

```
[semantics] DECISION: party_role -> SELLER
  Factors: {"spatial": "left_upper", "anchor": "seller_keyword"}
```

### Intermediate Dumps
With `dump_intermediates=True`, files are saved:
- `01_ocr_*.json` - Raw OCR tokens
- `02_layout_*.json` - Layout blocks
- `03_sections_*.json` - Document sections
- `04_candidates_*.json` - Raw candidates
- `05_scored_*.json` - Scored candidates
- `06_validated_*.json` - Validated candidates
- `06b_selection_*.json` - Ranking-based selection results (NEW)
- `07_semantics_*.json` - Semantic entities
- `08_final_*.json` - Final output

## Selection Module (NEW)

The selection module (`selection.py`) implements ranking-based field selection that replaces hard rejection with soft ranking.

### Design Philosophy

- **Never hard-reject header lines**: Candidates from header regions are preserved
- **Maintain Top-K candidates (K=3)**: Always keep at least 3 candidates per field
- **Gating happens AFTER ranking**: Only catastrophic scores trigger rejection
- **Missing > Wrong at FINAL selection only**: Allow competing hypotheses until the end
- **Ambiguity detection**: Flag fields where multiple candidates have similar scores

### Scoring Features

| Feature | Description | Weight Range |
|---------|-------------|--------------|
| Visual prominence | Position (top=better), size, isolation | -0.02 to +0.15 |
| Anchor proximity | Keywords like "Invoice", "Total" nearby | 0 to +0.15 |
| Structural position | Outside tables preferred for headers | -0.08 to +0.05 |
| Linguistic penalties | Line-item words, verbs reduce score | -0.15 to 0 |
| Token cohesion | Clean formatting, good OCR confidence | -0.05 to +0.05 |
| Cross-field consistency | Amount arithmetic, date sequences | 0 to +0.08 |

### Output Format

```json
{
  "selections": {
    "INVOICE_DATE": {
      "value": "15/01/2024",
      "confidence": 0.87,
      "is_ambiguous": false,
      "alternatives": [...],
      "reasoning_trace": [
        "base_confidence: 0.85",
        "visual_prominence: +0.05",
        "anchor_proximity: +0.05"
      ]
    }
  }
}
```

### Thresholds

- `AMBIGUITY_THRESHOLD = 0.15`: Score gap below this marks field as ambiguous
- `CATASTROPHIC_THRESHOLD = 0.25`: Only reject if best score is below this
- `TOP_K = 3`: Minimum candidates maintained per field

## Dependencies

```
pytesseract>=0.3.10
Pillow>=9.0.0
pymupdf>=1.21.0  # or pdf2image
```

**Install Python dependencies:**
```bash
pip install pytesseract Pillow pymupdf
```

## Principles

1. **Missing > Wrong**: Better to not extract than extract incorrectly (at final selection only)
2. **Rank, don't reject**: Use soft scores instead of hard rejections
3. **Deterministic**: Same input always produces same output
4. **Rule-based**: No ML, no templates, no document-specific logic
5. **Debuggable**: Full tracing of all decisions with reasoning traces

## Migration from Microservices

This package replaces the following microservices:
- ingestion-service → `run_pipeline()` entry point
- preprocessing-service → (integrated into OCR)
- ocr-service → `ocr.py`
- layout-detection-service → `layout.py`
- table-extraction-service → (integrated into layout/assembly)
- rule-engine-service → `candidates.py`
- candidate-scoring-service → `scoring.py`
- validation-service → `validation.py`
- semantic-attribution-service → `semantics.py`
- json-formatter-service → `assembly.py`
