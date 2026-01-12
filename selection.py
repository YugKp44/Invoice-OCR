"""
Selection Module - Ranking-Based Field Selection

Implements proper ranking with:
    - Normalized feature contributions (max 20-25% each)
    - Pre-ranking hygiene filters (physics rejections)
    - Field-adaptive ambiguity detection
    - Conditional linguistic penalties
    - Natural language justifications
    - Validation-influenced scoring
"""

import math
import re
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import time

from .types import (
    ValidatedCandidate, CandidateType, SemanticRole,
    SectionResult, LayoutResult, BlockType
)
from .utils.geometry import (
    BoundingBox, compute_distance, get_vertical_zone, get_horizontal_zone
)
from .utils.debug import PipelineLogger, get_logger


# =============================================================================
# CONFIGURATION - NORMALIZED WEIGHTS (must sum to ~1.0)
# =============================================================================

# Feature weight caps - NO single feature > 25% of total
WEIGHT_BASE_CONFIDENCE = 0.25      # 25% - OCR/validation confidence
WEIGHT_VISUAL_PROMINENCE = 0.15   # 15% - position, size
WEIGHT_ANCHOR_PROXIMITY = 0.20    # 20% - keyword proximity  
WEIGHT_STRUCTURAL = 0.15          # 15% - table vs header context
WEIGHT_LINGUISTIC = 0.10          # 10% - language pattern penalties
WEIGHT_COHESION = 0.10            # 10% - formatting quality
WEIGHT_CROSS_FIELD = 0.05         # 5%  - arithmetic/date consistency

# Sanity thresholds for pre-ranking hygiene
MIN_OCR_CONFIDENCE = 0.15         # Below this = OCR garbage
MIN_BBOX_AREA = 50                # Pixels - below = noise
MIN_VALUE_LENGTH = 1              # At least 1 char
MAX_VALUE_LENGTH = 500            # Absurdly long = OCR error

# Field-specific ambiguity thresholds (relative gap %)
FIELD_AMBIGUITY_THRESHOLDS = {
    SemanticRole.INVOICE_NUMBER: 0.10,   # Low tolerance - should be unique
    SemanticRole.INVOICE_DATE: 0.15,     # Medium - few dates expected
    SemanticRole.DUE_DATE: 0.20,         # Higher - often missing
    SemanticRole.TOTAL: 0.25,            # High - many amount candidates
    SemanticRole.GRAND_TOTAL: 0.25,
    SemanticRole.SUBTOTAL: 0.25,
    SemanticRole.TAX_AMOUNT: 0.30,       # Very high - tax fields are noisy
    SemanticRole.SELLER_GSTIN: 0.10,     # Low - structured format
    SemanticRole.BUYER_GSTIN: 0.10,
    SemanticRole.PO_NUMBER: 0.15,
}
DEFAULT_AMBIGUITY_THRESHOLD = 0.20

# Catastrophic threshold - field specific
CATASTROPHIC_THRESHOLD = 0.15     # Absolute minimum to emit

TOP_K = 3  # Candidates to preserve per field


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class RankedCandidate:
    """Candidate with normalized ranking scores and natural justification."""
    candidate: ValidatedCandidate
    field_type: SemanticRole
    rank_score: float                                    # Normalized 0-1
    raw_components: Dict[str, float] = field(default_factory=dict)  # Before normalization
    normalized_components: Dict[str, float] = field(default_factory=dict)  # After weighting
    rank_position: int = 0
    is_ambiguous: bool = False
    reasoning_trace: List[str] = field(default_factory=list)  # Debug trace
    justification: str = ""                              # Human-readable explanation
    uncertainty_flags: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate.candidate_id,
            "value": self.candidate.value,
            "field_type": self.field_type.value,
            "rank_score": round(self.rank_score, 4),
            "normalized_components": {k: round(v, 4) for k, v in self.normalized_components.items()},
            "rank_position": self.rank_position,
            "is_ambiguous": self.is_ambiguous,
            "justification": self.justification,
            "uncertainty_flags": self.uncertainty_flags,
            "reasoning_trace": self.reasoning_trace
        }


@dataclass
class FieldSelection:
    """Final selection with natural language explanation."""
    field_type: SemanticRole
    selected_value: Optional[str]
    confidence: float
    is_ambiguous: bool = False
    alternatives: List[RankedCandidate] = field(default_factory=list)
    justification: str = ""                              # Why this was chosen
    why_not_alternatives: List[str] = field(default_factory=list)  # Why others rejected
    uncertainty_flags: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "field_type": self.field_type.value,
            "value": self.selected_value,
            "confidence": round(self.confidence, 4),
            "is_ambiguous": self.is_ambiguous,
            "justification": self.justification,
            "why_not_alternatives": self.why_not_alternatives[:3],
            "uncertainty_flags": self.uncertainty_flags,
            "alternatives": [a.to_dict() for a in self.alternatives[:TOP_K]]
        }


@dataclass
class SelectionResult:
    """Complete selection result."""
    selections: Dict[SemanticRole, FieldSelection]
    all_ranked: List[RankedCandidate]
    hygiene_rejected: int = 0  # Count of pre-filter rejections
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "selections": {k.value: v.to_dict() for k, v in self.selections.items()},
            "hygiene_rejected": self.hygiene_rejected,
            "total_ranked": len(self.all_ranked)
        }


# =============================================================================
# MAIN SELECTION FUNCTION
# =============================================================================

def select_best_candidates(
    candidates: List[ValidatedCandidate],
    sections: SectionResult,
    layout: LayoutResult,
    logger: Optional[PipelineLogger] = None
) -> SelectionResult:
    """
    Select best candidates using normalized ranking.
    
    Process:
        1. Pre-ranking hygiene filter (physics rejections)
        2. Compute normalized feature scores
        3. Apply validation-derived penalties
        4. Group by field and rank
        5. Field-adaptive ambiguity detection
        6. Generate natural justifications
    """
    logger = logger or get_logger()
    start_time = time.time()
    
    logger.info("[selection] Starting normalized ranking")
    
    # Detect table regions for conditional linguistic penalties
    table_regions = _detect_table_regions(layout)
    
    # Step 1: Pre-ranking hygiene filter
    clean_candidates = []
    hygiene_rejected = 0
    
    for candidate in candidates:
        rejection_reason = _hygiene_check(candidate)
        if rejection_reason:
            hygiene_rejected += 1
            logger.trace_rejection("selection_hygiene", candidate.value, rejection_reason)
            continue
        clean_candidates.append(candidate)
    
    logger.info(f"[selection] Hygiene filter: {hygiene_rejected} rejected, {len(clean_candidates)} passed")
    
    # Step 2: Compute normalized scores
    ranked_candidates = []
    for candidate in clean_candidates:
        ranked = _compute_normalized_score(
            candidate, sections, layout, table_regions, logger
        )
        ranked_candidates.append(ranked)
    
    # Step 3: Group by field
    by_field = _group_by_field(ranked_candidates)
    
    # Step 4: Cross-field consistency (capped contribution)
    _apply_cross_field_consistency(by_field, logger)
    
    # Step 5: Sort, detect ambiguity, and select
    selections = {}
    for field_type, field_candidates in by_field.items():
        # Sort by score
        sorted_candidates = sorted(field_candidates, key=lambda x: -x.rank_score)
        
        # Assign positions
        for i, ranked in enumerate(sorted_candidates):
            ranked.rank_position = i + 1
        
        # Field-adaptive ambiguity detection
        _detect_field_ambiguity(field_type, sorted_candidates)
        
        # Final selection with justification
        selection = _make_final_selection(field_type, sorted_candidates, logger)
        selections[field_type] = selection
    
    elapsed = (time.time() - start_time) * 1000
    logger.info(f"[selection] Completed: {len(selections)} fields in {elapsed:.0f}ms")
    
    return SelectionResult(
        selections=selections,
        all_ranked=ranked_candidates,
        hygiene_rejected=hygiene_rejected
    )


# =============================================================================
# HYGIENE FILTERS (Physics rejections - NOT semantic)
# =============================================================================

def _hygiene_check(candidate: ValidatedCandidate) -> Optional[str]:
    """
    Pre-ranking sanity checks. These are physics/noise rejections,
    not semantic decisions.
    
    Returns rejection reason or None if passes.
    """
    # OCR confidence floor
    if candidate.confidence < MIN_OCR_CONFIDENCE:
        return f"ocr_confidence_too_low: {candidate.confidence:.2f}"
    
    # Bounding box sanity
    bbox = candidate.bounding_box
    area = bbox.width * bbox.height
    if area < MIN_BBOX_AREA:
        return f"bbox_too_small: {area}px"
    
    # Value length sanity
    value = candidate.value.strip()
    if len(value) < MIN_VALUE_LENGTH:
        return "empty_value"
    if len(value) > MAX_VALUE_LENGTH:
        return f"value_too_long: {len(value)}"
    
    # Type-specific sanity
    ctype = candidate.candidate_type
    
    if ctype == CandidateType.AMOUNT:
        # Amounts must have digits
        if not any(c.isdigit() for c in value):
            return "amount_no_digits"
    
    elif ctype == CandidateType.DATE:
        # Dates must have digits
        if not any(c.isdigit() for c in value):
            return "date_no_digits"
    
    elif ctype == CandidateType.IDENTIFIER:
        # Identifiers must have alphanumeric
        if not any(c.isalnum() for c in value):
            return "identifier_no_alnum"
    
    elif ctype == CandidateType.PERCENTAGE:
        # Percentages must have digits
        if not any(c.isdigit() for c in value):
            return "percentage_no_digits"
    
    return None  # Passes hygiene


def _detect_table_regions(layout: LayoutResult) -> List[BoundingBox]:
    """Extract table bounding boxes for conditional penalties."""
    tables = []
    for block in layout.blocks:
        if block.block_type == BlockType.TABLE:
            tables.append(block.bounding_box)
    return tables


# =============================================================================
# NORMALIZED SCORING
# =============================================================================

def _compute_normalized_score(
    candidate: ValidatedCandidate,
    sections: SectionResult,
    layout: LayoutResult,
    table_regions: List[BoundingBox],
    logger: PipelineLogger
) -> RankedCandidate:
    """
    Compute score with strict normalization.
    Each feature contributes at most its weight cap.
    """
    raw = {}
    normalized = {}
    traces = []
    uncertainty = []
    
    field_type = _infer_field_type(candidate)
    
    # 1. Base confidence (0-1 normalized by OCR)
    raw["base"] = candidate.adjusted_confidence
    normalized["base"] = raw["base"] * WEIGHT_BASE_CONFIDENCE
    traces.append(f"base: {raw['base']:.2f} → {normalized['base']:.3f}")
    
    # 2. Visual prominence (0-1 normalized)
    raw["visual"] = _score_visual_prominence(candidate, layout)
    normalized["visual"] = raw["visual"] * WEIGHT_VISUAL_PROMINENCE
    if raw["visual"] != 0.5:  # 0.5 is neutral
        traces.append(f"visual: {raw['visual']:.2f} → {normalized['visual']:.3f}")
    
    # 3. Anchor proximity (0-1 normalized)
    raw["anchor"] = _score_anchor_proximity(candidate, field_type)
    normalized["anchor"] = raw["anchor"] * WEIGHT_ANCHOR_PROXIMITY
    if raw["anchor"] > 0:
        traces.append(f"anchor: {raw['anchor']:.2f} → {normalized['anchor']:.3f}")
    
    # 4. Structural position (0-1, with table context)
    raw["structural"] = _score_structural(candidate, layout, sections, table_regions)
    normalized["structural"] = raw["structural"] * WEIGHT_STRUCTURAL
    if raw["structural"] != 0.5:
        traces.append(f"structural: {raw['structural']:.2f} → {normalized['structural']:.3f}")
    
    # 5. Linguistic penalty (0-1, CONDITIONAL on table context)
    in_table = _is_in_table(candidate.bounding_box, table_regions)
    raw["linguistic"] = _score_linguistic(candidate, in_table)
    normalized["linguistic"] = raw["linguistic"] * WEIGHT_LINGUISTIC
    if raw["linguistic"] < 1.0:
        traces.append(f"linguistic: {raw['linguistic']:.2f} → {normalized['linguistic']:.3f}")
        if in_table:
            uncertainty.append("in_table_context")
    
    # 6. Cohesion/formatting quality (0-1)
    raw["cohesion"] = _score_cohesion(candidate)
    normalized["cohesion"] = raw["cohesion"] * WEIGHT_COHESION
    if raw["cohesion"] != 0.5:
        traces.append(f"cohesion: {raw['cohesion']:.2f} → {normalized['cohesion']:.3f}")
    
    # 7. Validation-derived penalties (from validation module)
    validation_penalty = _compute_validation_penalty(candidate)
    if validation_penalty > 0:
        # Subtract from base, but cap at 50% of base weight
        penalty_capped = min(validation_penalty, WEIGHT_BASE_CONFIDENCE * 0.5)
        normalized["base"] -= penalty_capped
        traces.append(f"validation_penalty: -{penalty_capped:.3f}")
        uncertainty.extend(_extract_validation_uncertainties(candidate))
    
    # Sum normalized components
    total_score = sum(normalized.values())
    
    # Clamp to 0-1 range
    total_score = max(0.0, min(1.0, total_score))
    
    return RankedCandidate(
        candidate=candidate,
        field_type=field_type,
        rank_score=total_score,
        raw_components=raw,
        normalized_components=normalized,
        reasoning_trace=traces,
        uncertainty_flags=uncertainty
    )


def _score_visual_prominence(
    candidate: ValidatedCandidate,
    layout: LayoutResult
) -> float:
    """
    Score visual prominence on 0-1 scale.
    0.5 = neutral, >0.5 = prominent, <0.5 = not prominent
    """
    score = 0.5  # Neutral baseline
    bbox = candidate.bounding_box
    
    # Vertical position (top = +0.2, bottom = -0.1)
    v_zone = get_vertical_zone(bbox)
    if v_zone == "top":
        score += 0.2
    elif v_zone == "bottom":
        score -= 0.1
    
    # Width (wider = more prominent, max +0.15)
    if bbox.width > 300:
        score += 0.15
    elif bbox.width > 150:
        score += 0.08
    
    # In header block = +0.15
    for block in layout.blocks:
        if block.block_type == BlockType.HEADER:
            if _bbox_overlaps(bbox, block.bounding_box):
                score += 0.15
                break
    
    return max(0.0, min(1.0, score))


def _score_anchor_proximity(
    candidate: ValidatedCandidate,
    field_type: SemanticRole
) -> float:
    """
    Score anchor keyword proximity on 0-1 scale.
    0 = no anchors, 1 = strong anchor match
    """
    context = " ".join(candidate.context).lower()
    
    # Field-specific anchors with weights
    anchor_sets = {
        SemanticRole.INVOICE_NUMBER: [
            (["invoice no", "inv no", "invoice #", "invoice number"], 1.0),
            (["invoice", "bill", "ref"], 0.5),
        ],
        SemanticRole.INVOICE_DATE: [
            (["invoice date", "bill date", "dated"], 1.0),
            (["date"], 0.4),
        ],
        SemanticRole.DUE_DATE: [
            (["due date", "payment date", "pay by", "due on"], 1.0),
            (["due", "payment"], 0.5),
        ],
        SemanticRole.TOTAL: [
            (["grand total", "total amount", "amount payable", "net payable"], 1.0),
            (["total", "amount due"], 0.6),
        ],
        SemanticRole.SUBTOTAL: [
            (["sub total", "subtotal", "taxable amount", "amount before tax"], 1.0),
        ],
        SemanticRole.TAX_AMOUNT: [
            (["cgst", "sgst", "igst", "gst amount", "tax amount"], 1.0),
            (["tax", "gst", "vat"], 0.6),
        ],
        SemanticRole.SELLER_GSTIN: [
            (["seller gstin", "our gstin", "gstin"], 0.8),
        ],
        SemanticRole.BUYER_GSTIN: [
            (["buyer gstin", "customer gstin", "bill to gstin"], 1.0),
            (["gstin"], 0.4),
        ],
        SemanticRole.PO_NUMBER: [
            (["po no", "purchase order", "p.o. number", "po number"], 1.0),
            (["po", "order"], 0.4),
        ],
    }
    
    best_score = 0.0
    anchors = anchor_sets.get(field_type, [])
    
    for keywords, weight in anchors:
        for kw in keywords:
            if kw in context:
                # Exact label match (with colon) gets full weight
                if f"{kw}:" in context or f"{kw} :" in context:
                    best_score = max(best_score, weight)
                else:
                    best_score = max(best_score, weight * 0.7)
    
    return best_score


def _score_structural(
    candidate: ValidatedCandidate,
    layout: LayoutResult,
    sections: SectionResult,
    table_regions: List[BoundingBox]
) -> float:
    """
    Score structural position on 0-1 scale.
    0.5 = neutral, >0.5 = good position, <0.5 = bad position
    """
    score = 0.5
    bbox = candidate.bounding_box
    ctype = candidate.candidate_type
    
    # Table context (bad for header fields, neutral for amounts)
    in_table = _is_in_table(bbox, table_regions)
    if in_table:
        if ctype in [CandidateType.DATE, CandidateType.IDENTIFIER]:
            score -= 0.3  # Strong penalty for dates/IDs in tables
        elif ctype == CandidateType.AMOUNT:
            score -= 0.1  # Mild penalty for amounts
    else:
        # Outside tables = boost for header-type fields
        if ctype in [CandidateType.DATE, CandidateType.IDENTIFIER]:
            score += 0.2
    
    # Section context
    for section in sections.sections:
        if _bbox_overlaps(bbox, section.bounding_box):
            if section.section_type == "HEADER":
                score += 0.15
            elif section.section_type == "PARTY_INFO":
                score += 0.1
            break
    
    return max(0.0, min(1.0, score))


def _score_linguistic(
    candidate: ValidatedCandidate,
    in_table: bool
) -> float:
    """
    Score linguistic quality on 0-1 scale.
    CONDITIONAL: Only apply penalties if in table-like structure.
    
    1.0 = no issues, <1.0 = has penalty patterns
    """
    if not in_table:
        # Don't penalize header region candidates
        return 1.0
    
    context = " ".join(candidate.context).lower()
    score = 1.0
    
    # Line item indicators (only penalize in table context)
    line_item_words = {"qty", "quantity", "rate", "unit", "nos", "pcs", "each", "per"}
    line_item_count = sum(1 for w in line_item_words if w in context)
    if line_item_count >= 2:
        score -= 0.4
    elif line_item_count == 1:
        score -= 0.15
    
    # Verbs are LESS penalized - headers can have verbs like "Pay By", "Due On"
    # Only penalize past-tense verbs suggesting transaction records
    past_tense_verbs = {"paid", "received", "shipped", "delivered", "processed"}
    verb_count = sum(1 for v in past_tense_verbs if v in context)
    if verb_count >= 1:
        score -= 0.2
    
    return max(0.0, score)


def _score_cohesion(candidate: ValidatedCandidate) -> float:
    """
    Score formatting cohesion on 0-1 scale.
    0.5 = neutral, >0.5 = clean formatting
    """
    score = 0.5
    value = candidate.value
    ctype = candidate.candidate_type
    
    if ctype == CandidateType.DATE:
        # Dates with separators are cleaner
        if re.search(r'\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}', value):
            score += 0.25
        # Full 4-digit year
        if re.search(r'\d{4}', value):
            score += 0.1
    
    elif ctype == CandidateType.AMOUNT:
        # Currency symbol + decimals
        if any(s in value for s in ['₹', 'Rs', '$', '€']):
            score += 0.15
        if '.' in value and re.search(r'\.\d{2}$', value):
            score += 0.15
        # Proper comma formatting
        if re.search(r'\d{1,3}(,\d{3})+', value):
            score += 0.1
    
    elif ctype == CandidateType.IDENTIFIER:
        # Structured format (dashes, slashes)
        if '-' in value or '/' in value:
            score += 0.15
        # GSTIN/PAN format
        if re.match(r'^\d{2}[A-Z]{5}\d{4}[A-Z]\d[Z][A-Z\d]$', value):
            score += 0.25  # GSTIN
        elif re.match(r'^[A-Z]{5}\d{4}[A-Z]$', value):
            score += 0.25  # PAN
    
    # OCR confidence boost
    if candidate.confidence > 0.9:
        score += 0.1
    elif candidate.confidence < 0.5:
        score -= 0.15
    
    return max(0.0, min(1.0, score))


def _compute_validation_penalty(candidate: ValidatedCandidate) -> float:
    """
    Extract penalty from validation notes.
    Validation should SHAPE scores, not just pass/fail.
    """
    penalty = 0.0
    notes = candidate.validation_notes
    
    for note in notes:
        if "outlier" in note.lower():
            penalty += 0.05
        if "position_penalty" in note.lower():
            penalty += 0.03
        if "page_penalty" in note.lower():
            penalty += 0.02
        if "calibration" in note.lower() and "-" in note:
            # Extract negative calibration
            penalty += 0.02
    
    # Also consider if not valid
    if not candidate.is_valid:
        penalty += 0.1
    
    return penalty


def _extract_validation_uncertainties(candidate: ValidatedCandidate) -> List[str]:
    """Extract uncertainty flags from validation."""
    flags = []
    notes = candidate.validation_notes
    
    for note in notes:
        if "outlier" in note.lower():
            flags.append("statistical_outlier")
        if "position" in note.lower():
            flags.append("positional_inconsistency")
        if "page" in note.lower():
            flags.append("cross_page_issue")
    
    return flags


# =============================================================================
# CROSS-FIELD CONSISTENCY (Capped contribution)
# =============================================================================

def _apply_cross_field_consistency(
    by_field: Dict[SemanticRole, List[RankedCandidate]],
    logger: PipelineLogger
) -> None:
    """
    Apply cross-field consistency bonuses.
    CAPPED at WEIGHT_CROSS_FIELD (5%) of total score.
    """
    # Amount arithmetic consistency
    _check_amount_arithmetic(by_field, logger)
    
    # Date sequence consistency
    _check_date_sequence(by_field, logger)


def _check_amount_arithmetic(
    by_field: Dict[SemanticRole, List[RankedCandidate]],
    logger: PipelineLogger
) -> None:
    """Check subtotal + tax ≈ total and apply capped bonus."""
    
    def extract_num(value: str) -> Optional[float]:
        cleaned = re.sub(r'[^\d.]', '', value)
        try:
            return float(cleaned) if cleaned else None
        except:
            return None
    
    subtotals = by_field.get(SemanticRole.SUBTOTAL, [])
    taxes = by_field.get(SemanticRole.TAX_AMOUNT, [])
    totals = (by_field.get(SemanticRole.TOTAL, []) + 
              by_field.get(SemanticRole.GRAND_TOTAL, []))
    
    if not (subtotals and totals):
        return
    
    # Only check top candidates to avoid n³ explosion
    for sub in subtotals[:2]:
        sub_val = extract_num(sub.candidate.value)
        if not sub_val:
            continue
        
        for tot in totals[:2]:
            tot_val = extract_num(tot.candidate.value)
            if not tot_val:
                continue
            
            # Direct match
            if abs(sub_val - tot_val) / max(tot_val, 1) < 0.02:
                bonus = WEIGHT_CROSS_FIELD * 0.8  # 80% of cap
                sub.rank_score = min(1.0, sub.rank_score + bonus)
                tot.rank_score = min(1.0, tot.rank_score + bonus)
                sub.reasoning_trace.append(f"arithmetic_match: +{bonus:.3f}")
                tot.reasoning_trace.append(f"arithmetic_match: +{bonus:.3f}")
                logger.trace_decision("selection", "arithmetic", "direct_match",
                                     {"sub": sub_val, "tot": tot_val})
            
            # With tax
            for tax in taxes[:2]:
                tax_val = extract_num(tax.candidate.value)
                if not tax_val:
                    continue
                
                if abs(sub_val + tax_val - tot_val) / max(tot_val, 1) < 0.02:
                    bonus = WEIGHT_CROSS_FIELD  # Full cap
                    sub.rank_score = min(1.0, sub.rank_score + bonus)
                    tax.rank_score = min(1.0, tax.rank_score + bonus)
                    tot.rank_score = min(1.0, tot.rank_score + bonus)
                    sub.reasoning_trace.append(f"arithmetic_sum: +{bonus:.3f}")
                    tax.reasoning_trace.append(f"arithmetic_sum: +{bonus:.3f}")
                    tot.reasoning_trace.append(f"arithmetic_sum: +{bonus:.3f}")


def _check_date_sequence(
    by_field: Dict[SemanticRole, List[RankedCandidate]],
    logger: PipelineLogger
) -> None:
    """Check invoice_date <= due_date and apply capped bonus."""
    from datetime import datetime
    
    def parse_date(value: str) -> Optional[datetime]:
        for fmt in ["%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%d/%m/%y"]:
            try:
                return datetime.strptime(value.strip(), fmt)
            except:
                continue
        return None
    
    inv_dates = by_field.get(SemanticRole.INVOICE_DATE, [])
    due_dates = by_field.get(SemanticRole.DUE_DATE, [])
    
    if not (inv_dates and due_dates):
        return
    
    for inv in inv_dates[:2]:
        inv_dt = parse_date(inv.candidate.value)
        if not inv_dt:
            continue
        
        for due in due_dates[:2]:
            due_dt = parse_date(due.candidate.value)
            if not due_dt:
                continue
            
            if due_dt >= inv_dt:
                bonus = WEIGHT_CROSS_FIELD * 0.6
                inv.rank_score = min(1.0, inv.rank_score + bonus)
                due.rank_score = min(1.0, due.rank_score + bonus)
                inv.reasoning_trace.append(f"date_sequence: +{bonus:.3f}")
                due.reasoning_trace.append(f"date_sequence: +{bonus:.3f}")


# =============================================================================
# FIELD-ADAPTIVE AMBIGUITY DETECTION
# =============================================================================

def _detect_field_ambiguity(
    field_type: SemanticRole,
    sorted_candidates: List[RankedCandidate]
) -> None:
    """
    Detect ambiguity using field-specific relative thresholds.
    Uses score entropy, not just gap.
    """
    if len(sorted_candidates) < 2:
        return
    
    best = sorted_candidates[0]
    second = sorted_candidates[1]
    
    # Get field-specific threshold
    threshold = FIELD_AMBIGUITY_THRESHOLDS.get(field_type, DEFAULT_AMBIGUITY_THRESHOLD)
    
    # Use RELATIVE gap (percentage of best score)
    if best.rank_score > 0:
        relative_gap = (best.rank_score - second.rank_score) / best.rank_score
    else:
        relative_gap = 0
    
    # Also consider score entropy of top-K
    entropy = _compute_score_entropy(sorted_candidates[:TOP_K])
    
    # High entropy (>0.9) suggests uniform distribution = ambiguous
    # Low relative gap also suggests ambiguity
    is_ambiguous = relative_gap < threshold or entropy > 0.9
    
    if is_ambiguous:
        best.is_ambiguous = True
        best.uncertainty_flags.append(f"ambiguous_gap_{relative_gap:.2f}")
        best.reasoning_trace.append(
            f"ambiguous: relative_gap={relative_gap:.2f} < {threshold}, entropy={entropy:.2f}"
        )


def _compute_score_entropy(candidates: List[RankedCandidate]) -> float:
    """Compute normalized entropy of score distribution."""
    if len(candidates) < 2:
        return 0.0
    
    scores = [c.rank_score for c in candidates]
    total = sum(scores)
    if total == 0:
        return 1.0  # Uniform = max entropy
    
    # Normalize to probabilities
    probs = [s / total for s in scores]
    
    # Compute entropy
    entropy = -sum(p * math.log(p + 1e-10) for p in probs)
    
    # Normalize to 0-1 range
    max_entropy = math.log(len(candidates))
    return entropy / max_entropy if max_entropy > 0 else 0


# =============================================================================
# FINAL SELECTION WITH NATURAL JUSTIFICATION
# =============================================================================

def _make_final_selection(
    field_type: SemanticRole,
    sorted_candidates: List[RankedCandidate],
    logger: PipelineLogger
) -> FieldSelection:
    """
    Make final selection with natural language justification.
    """
    if not sorted_candidates:
        return FieldSelection(
            field_type=field_type,
            selected_value=None,
            confidence=0.0,
            justification="No candidates found for this field."
        )
    
    best = sorted_candidates[0]
    
    # Catastrophic gate - only for truly terrible scores
    if best.rank_score < CATASTROPHIC_THRESHOLD:
        return FieldSelection(
            field_type=field_type,
            selected_value=None,
            confidence=best.rank_score,
            justification=f"Best candidate scored only {best.rank_score:.2f}, below minimum threshold.",
            alternatives=sorted_candidates[:TOP_K],
            uncertainty_flags=["below_threshold"]
        )
    
    # Generate natural justification
    justification = _generate_justification(best, sorted_candidates)
    
    # Generate "why not" for alternatives
    why_not = []
    for alt in sorted_candidates[1:TOP_K+1]:
        why_not.append(_generate_why_not(best, alt))
    
    return FieldSelection(
        field_type=field_type,
        selected_value=best.candidate.value,
        confidence=best.rank_score,
        is_ambiguous=best.is_ambiguous,
        justification=justification,
        why_not_alternatives=why_not,
        alternatives=sorted_candidates[1:TOP_K+1],
        uncertainty_flags=best.uncertainty_flags
    )


def _generate_justification(
    selected: RankedCandidate,
    all_candidates: List[RankedCandidate]
) -> str:
    """Generate human-readable justification for selection."""
    reasons = []
    norm = selected.normalized_components
    
    # Identify top contributing factors
    contributions = sorted(norm.items(), key=lambda x: -x[1])
    
    # Map technical names to human language
    factor_names = {
        "base": "OCR confidence",
        "visual": "visual prominence",
        "anchor": "keyword proximity",
        "structural": "document structure",
        "linguistic": "language pattern",
        "cohesion": "formatting quality"
    }
    
    # Build reason from top factors
    for factor, value in contributions[:3]:
        if value > 0.02:  # Only mention significant factors
            name = factor_names.get(factor, factor)
            if factor == "anchor" and value > 0.1:
                reasons.append(f"appears near relevant label")
            elif factor == "visual" and value > 0.08:
                reasons.append(f"visually prominent (top of document)")
            elif factor == "structural" and value > 0.08:
                reasons.append(f"in header section (not in table)")
            elif factor == "cohesion" and value > 0.06:
                reasons.append(f"well-formatted value")
            elif factor == "base" and value > 0.15:
                reasons.append(f"high OCR confidence")
    
    # Add cross-field if present
    for trace in selected.reasoning_trace:
        if "arithmetic" in trace:
            reasons.append("matches arithmetic check (subtotal + tax = total)")
        elif "date_sequence" in trace:
            reasons.append("consistent with invoice date sequence")
    
    if not reasons:
        reasons.append("highest ranked among candidates")
    
    # Construct sentence
    value = selected.candidate.value
    field = selected.field_type.value.replace("_", " ").lower()
    
    if len(reasons) == 1:
        return f"Selected '{value}' as {field} because it {reasons[0]}."
    else:
        reason_text = ", ".join(reasons[:-1]) + f", and {reasons[-1]}"
        return f"Selected '{value}' as {field} because it {reason_text}."


def _generate_why_not(selected: RankedCandidate, alternative: RankedCandidate) -> str:
    """Generate explanation for why alternative wasn't chosen."""
    score_diff = selected.rank_score - alternative.rank_score
    
    # Find biggest disadvantage of alternative
    disadvantages = []
    
    sel_norm = selected.normalized_components
    alt_norm = alternative.normalized_components
    
    for factor in ["anchor", "structural", "visual", "cohesion"]:
        if sel_norm.get(factor, 0) - alt_norm.get(factor, 0) > 0.03:
            factor_names = {
                "anchor": "further from relevant keywords",
                "structural": "worse structural position",
                "visual": "less visually prominent",
                "cohesion": "poorer formatting"
            }
            disadvantages.append(factor_names.get(factor, f"lower {factor}"))
    
    if not disadvantages:
        disadvantages.append(f"scored {score_diff:.2f} lower overall")
    
    return f"'{alternative.candidate.value}': {disadvantages[0]}"


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def _infer_field_type(candidate: ValidatedCandidate) -> SemanticRole:
    """Infer target semantic field from candidate type and context."""
    ctype = candidate.candidate_type
    context = " ".join(candidate.context).lower()
    
    if ctype == CandidateType.DATE:
        if any(kw in context for kw in ["due", "payment", "pay by"]):
            return SemanticRole.DUE_DATE
        return SemanticRole.INVOICE_DATE
    
    elif ctype == CandidateType.AMOUNT:
        if any(kw in context for kw in ["grand total", "net payable", "final"]):
            return SemanticRole.GRAND_TOTAL
        elif any(kw in context for kw in ["total", "amount due", "payable"]):
            return SemanticRole.TOTAL
        elif any(kw in context for kw in ["subtotal", "sub total", "taxable"]):
            return SemanticRole.SUBTOTAL
        elif any(kw in context for kw in ["tax", "gst", "cgst", "sgst", "vat"]):
            return SemanticRole.TAX_AMOUNT
        return SemanticRole.TOTAL
    
    elif ctype == CandidateType.IDENTIFIER:
        if any(kw in context for kw in ["invoice", "inv", "bill no", "ref"]):
            return SemanticRole.INVOICE_NUMBER
        elif any(kw in context for kw in ["po", "purchase order"]):
            return SemanticRole.PO_NUMBER
        elif any(kw in context for kw in ["gstin", "gst"]):
            if any(kw in context for kw in ["seller", "from", "our"]):
                return SemanticRole.SELLER_GSTIN
            elif any(kw in context for kw in ["buyer", "customer", "bill to", "ship to"]):
                return SemanticRole.BUYER_GSTIN
            return SemanticRole.SELLER_GSTIN
        return SemanticRole.INVOICE_NUMBER
    
    elif ctype == CandidateType.PERCENTAGE:
        return SemanticRole.TAX_AMOUNT
    
    return SemanticRole.UNKNOWN


def _group_by_field(ranked: List[RankedCandidate]) -> Dict[SemanticRole, List[RankedCandidate]]:
    """Group candidates by target field."""
    grouped = {}
    for r in ranked:
        if r.field_type not in grouped:
            grouped[r.field_type] = []
        grouped[r.field_type].append(r)
    return grouped


def _is_in_table(bbox: BoundingBox, table_regions: List[BoundingBox]) -> bool:
    """Check if bbox is inside any table region."""
    for table in table_regions:
        if _bbox_overlaps(bbox, table):
            return True
    return False


def _bbox_overlaps(bbox1: BoundingBox, bbox2: BoundingBox) -> bool:
    """Check if two bounding boxes overlap."""
    return not (
        bbox1.x > bbox2.x2 or
        bbox2.x > bbox1.x2 or
        bbox1.y > bbox2.y2 or
        bbox2.y > bbox1.y2
    )


# =============================================================================
# PUBLIC API
# =============================================================================

def get_top_k_for_field(result: SelectionResult, field_type: SemanticRole) -> List[RankedCandidate]:
    """Get top K candidates for a specific field."""
    field_candidates = [r for r in result.all_ranked if r.field_type == field_type]
    return sorted(field_candidates, key=lambda x: -x.rank_score)[:TOP_K]


def get_ambiguous_fields(result: SelectionResult) -> List[SemanticRole]:
    """Get list of fields marked as ambiguous."""
    return [f for f, s in result.selections.items() if s.is_ambiguous]


def get_selection_summary(result: SelectionResult) -> Dict[str, Any]:
    """Get summary of selection results."""
    return {
        "total_fields": len(result.selections),
        "selected_fields": len([s for s in result.selections.values() if s.selected_value]),
        "ambiguous_fields": len(get_ambiguous_fields(result)),
        "hygiene_rejected": result.hygiene_rejected,
        "total_ranked": len(result.all_ranked)
    }
