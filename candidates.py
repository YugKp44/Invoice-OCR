"""
Candidates Module - Rule-Based Field Extraction

Extracts candidate field values using deterministic regex patterns.
This module generates CANDIDATES (potential values) - not final values.

Pattern families:
    - DATE: Various date formats (DD/MM/YYYY, ISO, etc.)
    - AMOUNT: Currency values with various formats
    - IDENTIFIER: Invoice numbers, GSTIN, PAN, IFSC, etc.
    - PERCENTAGE: Tax rates, discounts
    - QUANTITY: Item counts

All patterns are document-agnostic - NO invoice-specific assumptions.
"""

import re
import uuid
from typing import List, Optional, Dict, Any, Tuple, Pattern
from dataclasses import dataclass
import time

from .types import (
    OCRResult, Token, LayoutResult, LayoutBlock,
    Candidate, CandidateResult, CandidateType
)
from .utils.geometry import BoundingBox, compute_distance
from .utils.text import clean_candidate_value, normalize_text
from .utils.debug import PipelineLogger, StageStats, get_logger


# =============================================================================
# PATTERN DEFINITIONS
# =============================================================================

@dataclass
class PatternDefinition:
    """A regex pattern with metadata."""
    name: str
    pattern: Pattern
    candidate_type: CandidateType
    priority: int = 0  # Higher = more specific


# DATE PATTERNS
DATE_PATTERNS: List[PatternDefinition] = [
    PatternDefinition("DD/MM/YYYY", re.compile(r'\b\d{1,2}/\d{1,2}/\d{4}\b'), CandidateType.DATE, 10),
    PatternDefinition("DD-MM-YYYY", re.compile(r'\b\d{1,2}-\d{1,2}-\d{4}\b'), CandidateType.DATE, 10),
    PatternDefinition("YYYY-MM-DD", re.compile(r'\b\d{4}-\d{1,2}-\d{1,2}\b'), CandidateType.DATE, 10),
    PatternDefinition("DD.MM.YYYY", re.compile(r'\b\d{1,2}\.\d{1,2}\.\d{4}\b'), CandidateType.DATE, 10),
    PatternDefinition("DD-Mon-YYYY", re.compile(r'\b\d{1,2}[-\s](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-\s]\d{4}\b', re.IGNORECASE), CandidateType.DATE, 8),
    PatternDefinition("Mon DD, YYYY", re.compile(r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,]+\d{1,2}[\s,]+\d{4}\b', re.IGNORECASE), CandidateType.DATE, 8),
    PatternDefinition("DD Month YYYY", re.compile(r'\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b', re.IGNORECASE), CandidateType.DATE, 8),
    PatternDefinition("DDMMYYYY", re.compile(r'\b\d{8}\b'), CandidateType.DATE, 2),  # Low priority - ambiguous
    PatternDefinition("Year", re.compile(r'\b(?:19|20)\d{2}\b'), CandidateType.DATE, 1),  # Very low - just year
]

# AMOUNT PATTERNS
AMOUNT_PATTERNS: List[PatternDefinition] = [
    PatternDefinition("Comma_Decimal", re.compile(r'\b\d{1,3}(?:,\d{3})*\.\d{2}\b'), CandidateType.AMOUNT, 10),
    PatternDefinition("INR_Prefix", re.compile(r'(?:Rs\.?|INR|₹)\s*\d{1,3}(?:,\d{3})*(?:\.\d{2})?\b', re.IGNORECASE), CandidateType.AMOUNT, 12),
    PatternDefinition("USD_Prefix", re.compile(r'(?:\$|USD)\s*\d{1,3}(?:,\d{3})*(?:\.\d{2})?\b'), CandidateType.AMOUNT, 12),
    PatternDefinition("EUR_Prefix", re.compile(r'(?:€|EUR)\s*\d{1,3}(?:,\d{3})*(?:\.\d{2})?\b'), CandidateType.AMOUNT, 12),
    PatternDefinition("Simple_Decimal", re.compile(r'\b\d+\.\d{2}\b'), CandidateType.AMOUNT, 5),
    PatternDefinition("Large_Number", re.compile(r'\b\d{1,3}(?:,\d{3})+\b'), CandidateType.AMOUNT, 4),
    PatternDefinition("Number_Suffix", re.compile(r'\b\d+(?:\.\d{2})?\s*(?:/-|/-)\b'), CandidateType.AMOUNT, 6),
    PatternDefinition("Lakhs_Crores", re.compile(r'\b\d+(?:\.\d+)?\s*(?:lakh|crore)s?\b', re.IGNORECASE), CandidateType.AMOUNT, 8),
    PatternDefinition("Plain_Decimal", re.compile(r'\b\d{4,}\.\d{2}\b'), CandidateType.AMOUNT, 3),
]

# IDENTIFIER PATTERNS
IDENTIFIER_PATTERNS: List[PatternDefinition] = [
    PatternDefinition("GSTIN", re.compile(r'\b\d{2}[A-Z]{5}\d{4}[A-Z]\d[A-Z\d]{2}\b'), CandidateType.IDENTIFIER, 15),
    PatternDefinition("PAN", re.compile(r'\b[A-Z]{5}\d{4}[A-Z]\b'), CandidateType.IDENTIFIER, 14),
    PatternDefinition("IFSC", re.compile(r'\b[A-Z]{4}0[A-Z0-9]{6}\b'), CandidateType.IDENTIFIER, 14),
    PatternDefinition("Invoice_INV", re.compile(r'\b(?:INV|Invoice)[#\-:\s]*[A-Z0-9\-]+\b', re.IGNORECASE), CandidateType.IDENTIFIER, 10),
    PatternDefinition("Invoice_PO", re.compile(r'\b(?:PO|P\.O\.)[#\-:\s]*[A-Z0-9\-]+\b', re.IGNORECASE), CandidateType.IDENTIFIER, 10),
    PatternDefinition("Reference_Num", re.compile(r'\b(?:Ref|Reference)[#\-:\s]*[A-Z0-9\-]+\b', re.IGNORECASE), CandidateType.IDENTIFIER, 8),
    PatternDefinition("Alphanumeric_ID", re.compile(r'\b[A-Z]{2,4}[-/]?\d{4,}\b'), CandidateType.IDENTIFIER, 5),
    PatternDefinition("Numeric_ID", re.compile(r'\b\d{6,15}\b'), CandidateType.IDENTIFIER, 3),
    PatternDefinition("Email", re.compile(r'\b[\w\.-]+@[\w\.-]+\.\w{2,}\b'), CandidateType.IDENTIFIER, 12),
    PatternDefinition("Phone_10", re.compile(r'\b[6-9]\d{9}\b'), CandidateType.IDENTIFIER, 8),
    PatternDefinition("Phone_Country", re.compile(r'\b\+?\d{1,3}[-\s]?\d{10}\b'), CandidateType.IDENTIFIER, 9),
]

# PERCENTAGE PATTERNS
PERCENTAGE_PATTERNS: List[PatternDefinition] = [
    PatternDefinition("Percent_Symbol", re.compile(r'\b\d+(?:\.\d+)?%'), CandidateType.PERCENTAGE, 10),
    PatternDefinition("Percent_Parens", re.compile(r'\(\s*\d+(?:\.\d+)?%\s*\)'), CandidateType.PERCENTAGE, 10),
    PatternDefinition("Tax_Rate_5", re.compile(r'\b5(?:\.0+)?%?\b'), CandidateType.PERCENTAGE, 5),
    PatternDefinition("Tax_Rate_12", re.compile(r'\b12(?:\.0+)?%?\b'), CandidateType.PERCENTAGE, 5),
    PatternDefinition("Tax_Rate_18", re.compile(r'\b18(?:\.0+)?%?\b'), CandidateType.PERCENTAGE, 5),
    PatternDefinition("Tax_Rate_28", re.compile(r'\b28(?:\.0+)?%?\b'), CandidateType.PERCENTAGE, 5),
]

# QUANTITY PATTERNS
QUANTITY_PATTERNS: List[PatternDefinition] = [
    PatternDefinition("Qty_Prefix", re.compile(r'\b(?:Qty|Quantity)[:\s]*\d+\b', re.IGNORECASE), CandidateType.QUANTITY, 10),
    PatternDefinition("Nos_Suffix", re.compile(r'\b\d+\s*(?:Nos?\.?|Pcs?\.?|Units?)\b', re.IGNORECASE), CandidateType.QUANTITY, 8),
    PatternDefinition("Single_Digit", re.compile(r'\b[1-9]\b'), CandidateType.QUANTITY, 2),
    PatternDefinition("Double_Digit", re.compile(r'\b\d{2}\b'), CandidateType.QUANTITY, 3),
    PatternDefinition("Triple_Digit", re.compile(r'\b\d{3}\b'), CandidateType.QUANTITY, 3),
]

# Combined pattern list
ALL_PATTERNS = (
    DATE_PATTERNS +
    AMOUNT_PATTERNS +
    IDENTIFIER_PATTERNS +
    PERCENTAGE_PATTERNS +
    QUANTITY_PATTERNS
)


# =============================================================================
# MAIN EXTRACTION FUNCTION
# =============================================================================

def extract_candidates(
    ocr_result: OCRResult,
    layout: LayoutResult,
    logger: Optional[PipelineLogger] = None,
    min_confidence: float = 0.3,
    dedupe_threshold: float = 0.02
) -> CandidateResult:
    """
    Extract candidate field values from OCR tokens using regex patterns.
    
    Process:
        1. Build searchable text from tokens
        2. Apply all regex patterns
        3. Map matches back to token positions
        4. Normalize and deduplicate candidates
        5. Add contextual information
    
    Args:
        ocr_result: OCR output with tokens
        layout: Layout detection result
        logger: Optional pipeline logger
        min_confidence: Minimum OCR confidence for tokens
        dedupe_threshold: Spatial threshold for deduplication
        
    Returns:
        CandidateResult with extracted candidates
    """
    logger = logger or get_logger()
    start_time = time.time()
    
    total_tokens = sum(len(p.tokens) for p in ocr_result.pages)
    stats = logger.stage_start("candidate_extraction", total_tokens)
    
    all_candidates = []
    
    for page in ocr_result.pages:
        # Extract candidates from page
        page_candidates = _extract_from_page(
            page.tokens,
            page.page_number,
            page.width,
            page.height,
            min_confidence,
            logger
        )
        
        all_candidates.extend(page_candidates)
        
        logger.debug(
            f"[Candidates] Page {page.page_number}: "
            f"{len(page_candidates)} raw candidates"
        )
    
    # Normalize values
    normalized = [_normalize_candidate(c) for c in all_candidates]
    
    # Deduplicate spatially-near duplicates
    deduplicated = _deduplicate_candidates(normalized, dedupe_threshold)
    
    # Add context from nearby tokens
    contextualized = _add_context(deduplicated, ocr_result)
    
    # Track stats
    stats.items_output = len(contextualized)
    stats.items_accepted = len(contextualized)
    stats.items_rejected = len(all_candidates) - len(deduplicated)
    stats.add_rejection("duplicate", len(all_candidates) - len(deduplicated))
    stats.processing_time_ms = (time.time() - start_time) * 1000
    
    # Breakdown by type
    type_counts = {}
    for c in contextualized:
        type_name = c.candidate_type.value
        type_counts[type_name] = type_counts.get(type_name, 0) + 1
    stats.metadata["by_type"] = type_counts
    
    logger.stage_end(stats)
    
    return CandidateResult(candidates=contextualized)


def _extract_from_page(
    tokens: List[Token],
    page_num: int,
    page_width: float,
    page_height: float,
    min_confidence: float,
    logger: PipelineLogger
) -> List[Candidate]:
    """
    Extract candidates from a single page.
    
    Args:
        tokens: Page tokens
        page_num: Page number
        page_width: Page width
        page_height: Page height
        min_confidence: Minimum token confidence
        logger: Pipeline logger
        
    Returns:
        List of candidates found on this page
    """
    candidates = []
    
    # Filter low-confidence tokens
    valid_tokens = [t for t in tokens if t.confidence >= min_confidence]
    
    # Build full page text with position tracking
    text_parts = []
    token_positions = []  # (start_pos, end_pos, token)
    current_pos = 0
    
    for token in valid_tokens:
        start = current_pos
        text_parts.append(token.text)
        end = current_pos + len(token.text)
        token_positions.append((start, end, token))
        current_pos = end + 1  # +1 for space
    
    full_text = " ".join(text_parts)
    
    # Apply each pattern
    for pattern_def in ALL_PATTERNS:
        for match in pattern_def.pattern.finditer(full_text):
            match_start = match.start()
            match_end = match.end()
            matched_text = match.group()
            
            # Find tokens that contributed to this match
            contributing_tokens = _find_contributing_tokens(
                match_start, match_end, token_positions
            )
            
            if not contributing_tokens:
                continue
            
            # Compute bounding box from contributing tokens
            bbox = _compute_match_bbox(contributing_tokens, page_num)
            
            # Compute confidence (average of token confidences)
            avg_conf = sum(t.confidence for t in contributing_tokens) / len(contributing_tokens)
            
            # Clamp confidence to reasonable range
            confidence = max(0.3, min(0.9, avg_conf))
            
            candidate = Candidate(
                candidate_id=str(uuid.uuid4()),
                candidate_type=pattern_def.candidate_type,
                value=matched_text,
                raw_text=matched_text,
                bounding_box=bbox,
                confidence=confidence,
                pattern_name=pattern_def.name,
                page=page_num,
                metadata={"priority": pattern_def.priority}
            )
            
            candidates.append(candidate)
    
    return candidates


def _find_contributing_tokens(
    start: int,
    end: int,
    token_positions: List[Tuple[int, int, Token]]
) -> List[Token]:
    """
    Find tokens that contributed to a match.
    
    Args:
        start: Match start position
        end: Match end position
        token_positions: List of (start, end, token) tuples
        
    Returns:
        List of contributing tokens
    """
    contributing = []
    
    for tok_start, tok_end, token in token_positions:
        # Token overlaps with match
        if tok_start < end and tok_end > start:
            contributing.append(token)
    
    return contributing


def _compute_match_bbox(
    tokens: List[Token],
    page_num: int
) -> BoundingBox:
    """
    Compute bounding box from contributing tokens.
    
    Args:
        tokens: List of tokens
        page_num: Page number
        
    Returns:
        Union bounding box
    """
    from .utils.geometry import compute_union_bbox
    
    bboxes = [t.bounding_box for t in tokens]
    union = compute_union_bbox(bboxes)
    
    if union is None:
        # Fallback
        return BoundingBox(0, 0, 0, 0, page_num)
    
    return union


def _normalize_candidate(candidate: Candidate) -> Candidate:
    """
    Normalize candidate value.
    
    Operations:
        - Trim whitespace
        - Remove trailing punctuation
        - Standardize format
    
    Args:
        candidate: Candidate to normalize
        
    Returns:
        Normalized candidate
    """
    cleaned = clean_candidate_value(candidate.value)
    
    # Create new candidate with cleaned value
    return Candidate(
        candidate_id=candidate.candidate_id,
        candidate_type=candidate.candidate_type,
        value=cleaned,
        raw_text=candidate.raw_text,
        bounding_box=candidate.bounding_box,
        confidence=candidate.confidence,
        pattern_name=candidate.pattern_name,
        page=candidate.page,
        context=candidate.context,
        metadata=candidate.metadata
    )


def _deduplicate_candidates(
    candidates: List[Candidate],
    spatial_threshold: float
) -> List[Candidate]:
    """
    Remove spatially-near duplicate candidates.
    
    Keeps the candidate with higher priority/confidence.
    
    Args:
        candidates: List of candidates
        spatial_threshold: Max distance for duplicates
        
    Returns:
        Deduplicated list
    """
    if not candidates:
        return []
    
    # Group by type and value
    groups: Dict[Tuple[str, str], List[Candidate]] = {}
    
    for c in candidates:
        key = (c.candidate_type.value, c.value)
        if key not in groups:
            groups[key] = []
        groups[key].append(c)
    
    result = []
    
    for (ctype, value), group in groups.items():
        if len(group) == 1:
            result.append(group[0])
            continue
        
        # Keep candidates that are spatially distinct
        kept = []
        for candidate in group:
            is_duplicate = False
            
            for kept_candidate in kept:
                dist = compute_distance(
                    candidate.bounding_box,
                    kept_candidate.bounding_box
                )
                
                if dist <= spatial_threshold:
                    # Same location - keep higher priority
                    if candidate.metadata.get("priority", 0) > kept_candidate.metadata.get("priority", 0):
                        kept.remove(kept_candidate)
                        kept.append(candidate)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                kept.append(candidate)
        
        result.extend(kept)
    
    return result


def _add_context(
    candidates: List[Candidate],
    ocr_result: OCRResult
) -> List[Candidate]:
    """
    Add contextual tokens to candidates.
    
    Context includes nearby tokens that may help with semantic attribution.
    
    Args:
        candidates: List of candidates
        ocr_result: OCR result with all tokens
        
    Returns:
        Candidates with context added
    """
    result = []
    
    # Build token index by page
    tokens_by_page: Dict[int, List[Token]] = {}
    for page in ocr_result.pages:
        tokens_by_page[page.page_number] = page.tokens
    
    for candidate in candidates:
        page_tokens = tokens_by_page.get(candidate.page, [])
        
        # Find nearby tokens
        context_tokens = []
        for token in page_tokens:
            dist = compute_distance(candidate.bounding_box, token.bounding_box)
            if dist <= 0.1:  # Within 10% of page
                context_tokens.append(token.text)
        
        # Limit context size
        context = context_tokens[:10]
        
        result.append(Candidate(
            candidate_id=candidate.candidate_id,
            candidate_type=candidate.candidate_type,
            value=candidate.value,
            raw_text=candidate.raw_text,
            bounding_box=candidate.bounding_box,
            confidence=candidate.confidence,
            pattern_name=candidate.pattern_name,
            page=candidate.page,
            context=context,
            metadata=candidate.metadata
        ))
    
    return result


# =============================================================================
# HELPER FUNCTIONS FOR SPECIFIC PATTERNS
# =============================================================================

def validate_gstin(value: str) -> bool:
    """
    Validate GSTIN format.
    
    Format: 2 digits + 5 letters + 4 digits + 1 letter + 1 digit + 2 chars
    
    Args:
        value: Potential GSTIN
        
    Returns:
        True if valid format
    """
    pattern = re.compile(r'^\d{2}[A-Z]{5}\d{4}[A-Z]\d[A-Z\d]{2}$')
    return bool(pattern.match(value.upper()))


def validate_pan(value: str) -> bool:
    """
    Validate PAN format.
    
    Format: 5 letters + 4 digits + 1 letter
    
    Args:
        value: Potential PAN
        
    Returns:
        True if valid format
    """
    pattern = re.compile(r'^[A-Z]{5}\d{4}[A-Z]$')
    return bool(pattern.match(value.upper()))


def validate_ifsc(value: str) -> bool:
    """
    Validate IFSC code format.
    
    Format: 4 letters + '0' + 6 alphanumeric
    
    Args:
        value: Potential IFSC
        
    Returns:
        True if valid format
    """
    pattern = re.compile(r'^[A-Z]{4}0[A-Z0-9]{6}$')
    return bool(pattern.match(value.upper()))


def is_valid_date_year(value: str, min_year: int = 1990, max_year: int = 2100) -> bool:
    """
    Check if a date value has a valid year.
    
    Args:
        value: Date string
        min_year: Minimum valid year
        max_year: Maximum valid year
        
    Returns:
        True if year is in valid range
    """
    # Extract 4-digit year
    year_match = re.search(r'\b(19|20)\d{2}\b', value)
    if not year_match:
        return False
    
    year = int(year_match.group())
    return min_year <= year <= max_year
