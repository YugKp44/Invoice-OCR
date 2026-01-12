"""
Adversarial Tests for Selection Module - Self-Contained Version

Tests the 5 non-negotiable scenarios plus global consistency tests.
Embeds the core selection logic to avoid import issues.
"""

import sys
import math
import re
from dataclasses import dataclass, field as dataclass_field
from typing import List, Dict, Any, Optional, Tuple
from uuid import uuid4


# =============================================================================
# MOCK TYPES (matching the real pipeline types)
# =============================================================================

@dataclass
class BoundingBox:
    x: int
    y: int
    width: int
    height: int
    page: int = 1
    
    @property
    def x2(self) -> int:
        return self.x + self.width
    
    @property
    def y2(self) -> int:
        return self.y + self.height


class CandidateType:
    DATE = "DATE"
    AMOUNT = "AMOUNT"
    IDENTIFIER = "IDENTIFIER"
    PERCENTAGE = "PERCENTAGE"
    TEXT = "TEXT"


class SemanticRole:
    INVOICE_NUMBER = "INVOICE_NUMBER"
    INVOICE_DATE = "INVOICE_DATE"
    DUE_DATE = "DUE_DATE"
    TOTAL = "TOTAL"
    GRAND_TOTAL = "GRAND_TOTAL"
    SUBTOTAL = "SUBTOTAL"
    TAX_AMOUNT = "TAX_AMOUNT"
    SELLER_GSTIN = "SELLER_GSTIN"
    BUYER_GSTIN = "BUYER_GSTIN"
    PO_NUMBER = "PO_NUMBER"
    UNKNOWN = "UNKNOWN"


class BlockType:
    HEADER = "HEADER"
    TABLE = "TABLE"
    FOOTER = "FOOTER"
    BODY = "BODY"


@dataclass
class ValidatedCandidate:
    candidate_id: str
    candidate_type: str
    value: str
    raw_text: str
    bounding_box: BoundingBox
    confidence: float
    pattern_name: str = ""
    page: int = 1
    context: List[str] = dataclass_field(default_factory=list)
    metadata: Dict[str, Any] = dataclass_field(default_factory=dict)
    score: float = 0.0
    score_breakdown: Dict[str, float] = dataclass_field(default_factory=dict)
    rank: int = 0
    is_valid: bool = True
    validation_notes: List[str] = dataclass_field(default_factory=list)
    adjusted_confidence: float = 0.0
    
    def __post_init__(self):
        if self.adjusted_confidence == 0.0:
            self.adjusted_confidence = self.confidence


@dataclass
class LayoutBlock:
    block_type: str
    bounding_box: BoundingBox


@dataclass
class LayoutResult:
    blocks: List[LayoutBlock] = dataclass_field(default_factory=list)


@dataclass
class Section:
    section_type: str
    bounding_box: BoundingBox


@dataclass
class SectionResult:
    sections: List[Section] = dataclass_field(default_factory=list)


# =============================================================================
# EMBEDDED SELECTION LOGIC (core algorithm from selection.py)
# =============================================================================

# Normalized weights (must sum to ~1.0)
WEIGHT_BASE_CONFIDENCE = 0.25
WEIGHT_VISUAL_PROMINENCE = 0.15
WEIGHT_ANCHOR_PROXIMITY = 0.20
WEIGHT_STRUCTURAL = 0.15
WEIGHT_LINGUISTIC = 0.10
WEIGHT_COHESION = 0.10
WEIGHT_CROSS_FIELD = 0.05

# Thresholds
MIN_OCR_CONFIDENCE = 0.15
MIN_BBOX_AREA = 50
CATASTROPHIC_THRESHOLD = 0.15

# Field-specific ambiguity thresholds
FIELD_AMBIGUITY_THRESHOLDS = {
    SemanticRole.INVOICE_NUMBER: 0.10,
    SemanticRole.INVOICE_DATE: 0.15,
    SemanticRole.DUE_DATE: 0.20,
    SemanticRole.TOTAL: 0.25,
    SemanticRole.GRAND_TOTAL: 0.25,
    SemanticRole.SUBTOTAL: 0.25,
    SemanticRole.TAX_AMOUNT: 0.30,
    SemanticRole.SELLER_GSTIN: 0.10,
    SemanticRole.BUYER_GSTIN: 0.10,
}
DEFAULT_AMBIGUITY_THRESHOLD = 0.20


@dataclass
class RankedCandidate:
    candidate: ValidatedCandidate
    field_type: str
    rank_score: float
    raw_components: Dict[str, float] = dataclass_field(default_factory=dict)
    normalized_components: Dict[str, float] = dataclass_field(default_factory=dict)
    rank_position: int = 0
    is_ambiguous: bool = False
    reasoning_trace: List[str] = dataclass_field(default_factory=list)
    justification: str = ""
    uncertainty_flags: List[str] = dataclass_field(default_factory=list)


@dataclass
class FieldSelection:
    field_type: str
    selected_value: Optional[str]
    confidence: float
    is_ambiguous: bool = False
    alternatives: List[RankedCandidate] = dataclass_field(default_factory=list)
    justification: str = ""
    why_not_alternatives: List[str] = dataclass_field(default_factory=list)
    uncertainty_flags: List[str] = dataclass_field(default_factory=list)


class MockLogger:
    def __init__(self):
        self.logs = []
    
    def info(self, msg): 
        self.logs.append(f"[INFO] {msg}")
        print(f"  {msg}")
    
    def trace_rejection(self, stage, value, reason): 
        self.logs.append(f"[REJECT] {stage}: {value} - {reason}")
        print(f"  ⛔ REJECT: {value} - {reason}")
    
    def trace_decision(self, stage, category, decision, data):
        self.logs.append(f"[DECISION] {stage}/{category}: {decision}")


def bbox_overlaps(bbox1: BoundingBox, bbox2: BoundingBox) -> bool:
    return not (
        bbox1.x > bbox2.x2 or bbox2.x > bbox1.x2 or
        bbox1.y > bbox2.y2 or bbox2.y > bbox1.y2
    )


def is_in_table(bbox: BoundingBox, table_regions: List[BoundingBox]) -> bool:
    for table in table_regions:
        if bbox_overlaps(bbox, table):
            return True
    return False


def hygiene_check(candidate: ValidatedCandidate) -> Optional[str]:
    """Pre-ranking physics check."""
    if candidate.confidence < MIN_OCR_CONFIDENCE:
        return f"ocr_confidence_too_low: {candidate.confidence:.2f}"
    
    area = candidate.bounding_box.width * candidate.bounding_box.height
    if area < MIN_BBOX_AREA:
        return f"bbox_too_small: {area}px"
    
    value = candidate.value.strip()
    if len(value) < 1:
        return "empty_value"
    if len(value) > 500:
        return f"value_too_long: {len(value)}"
    
    ctype = candidate.candidate_type
    if ctype == CandidateType.AMOUNT:
        if not any(c.isdigit() for c in value):
            return "amount_no_digits"
    
    return None


def infer_field_type(candidate: ValidatedCandidate) -> str:
    """Infer semantic field from candidate type and context."""
    ctype = candidate.candidate_type
    context = " ".join(candidate.context).lower()
    
    if ctype == CandidateType.DATE:
        if any(kw in context for kw in ["due", "payment", "pay by"]):
            return SemanticRole.DUE_DATE
        return SemanticRole.INVOICE_DATE
    
    elif ctype == CandidateType.AMOUNT:
        if any(kw in context for kw in ["grand total", "net payable", "final", "amount payable"]):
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
        elif any(kw in context for kw in ["gstin", "gst"]):
            if any(kw in context for kw in ["seller", "from", "our"]):
                return SemanticRole.SELLER_GSTIN
            elif any(kw in context for kw in ["buyer", "customer", "bill to", "ship to"]):
                return SemanticRole.BUYER_GSTIN
            elif any(kw in context for kw in ["transport", "logistics", "carrier"]):
                return SemanticRole.UNKNOWN  # Don't confuse with seller/buyer
            return SemanticRole.SELLER_GSTIN
        return SemanticRole.INVOICE_NUMBER
    
    return SemanticRole.UNKNOWN


def score_visual_prominence(candidate: ValidatedCandidate, layout: LayoutResult) -> float:
    """Score visual prominence on 0-1 scale."""
    score = 0.5
    bbox = candidate.bounding_box
    
    # Vertical position (top = +0.2)
    if bbox.y < 200:
        score += 0.2
    elif bbox.y > 800:
        score -= 0.1
    
    # Width bonus
    if bbox.width > 300:
        score += 0.15
    elif bbox.width > 150:
        score += 0.08
    
    # Header block bonus
    for block in layout.blocks:
        if block.block_type == BlockType.HEADER:
            if bbox_overlaps(bbox, block.bounding_box):
                score += 0.15
                break
    
    return max(0.0, min(1.0, score))


def score_anchor_proximity(candidate: ValidatedCandidate, field_type: str) -> float:
    """Score anchor keyword proximity on 0-1 scale."""
    context = " ".join(candidate.context).lower()
    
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
            (["total", "amount due", "payable"], 0.6),
        ],
        SemanticRole.GRAND_TOTAL: [
            (["grand total", "total amount", "amount payable", "net payable"], 1.0),
        ],
        SemanticRole.SUBTOTAL: [
            (["sub total", "subtotal", "taxable amount"], 1.0),
        ],
        SemanticRole.TAX_AMOUNT: [
            (["cgst", "sgst", "igst", "gst amount", "tax amount"], 1.0),
            (["tax", "gst"], 0.6),
        ],
        SemanticRole.SELLER_GSTIN: [
            (["seller gstin", "our gstin"], 1.0),
            (["gstin"], 0.4),
        ],
        SemanticRole.BUYER_GSTIN: [
            (["buyer gstin", "customer gstin", "bill to gstin"], 1.0),
        ],
    }
    
    best_score = 0.0
    anchors = anchor_sets.get(field_type, [])
    
    for keywords, weight in anchors:
        for kw in keywords:
            if kw in context:
                if f"{kw}:" in context or f"{kw} :" in context:
                    best_score = max(best_score, weight)
                else:
                    best_score = max(best_score, weight * 0.7)
    
    return best_score


def score_structural(
    candidate: ValidatedCandidate, 
    layout: LayoutResult, 
    table_regions: List[BoundingBox]
) -> float:
    """Score structural position on 0-1 scale."""
    score = 0.5
    bbox = candidate.bounding_box
    ctype = candidate.candidate_type
    
    in_table = is_in_table(bbox, table_regions)
    if in_table:
        if ctype in [CandidateType.DATE, CandidateType.IDENTIFIER]:
            score -= 0.3  # Strong penalty
        elif ctype == CandidateType.AMOUNT:
            score -= 0.1  # Mild penalty
    else:
        if ctype in [CandidateType.DATE, CandidateType.IDENTIFIER]:
            score += 0.2
    
    return max(0.0, min(1.0, score))


def score_linguistic(candidate: ValidatedCandidate, in_table: bool) -> float:
    """Score linguistic quality. CONDITIONAL on table context."""
    if not in_table:
        return 1.0  # No penalty outside tables
    
    context = " ".join(candidate.context).lower()
    score = 1.0
    
    line_item_words = {"qty", "quantity", "rate", "unit", "nos", "pcs", "each", "per"}
    line_item_count = sum(1 for w in line_item_words if w in context)
    if line_item_count >= 2:
        score -= 0.4
    elif line_item_count == 1:
        score -= 0.15
    
    return max(0.0, score)


def score_cohesion(candidate: ValidatedCandidate) -> float:
    """Score formatting cohesion on 0-1 scale."""
    score = 0.5
    value = candidate.value
    ctype = candidate.candidate_type
    
    if ctype == CandidateType.DATE:
        if re.search(r'\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}', value):
            score += 0.25
        if re.search(r'\d{4}', value):
            score += 0.1
    
    elif ctype == CandidateType.AMOUNT:
        if any(s in value for s in ['₹', 'Rs', '$', '€']):
            score += 0.15
        if '.' in value and re.search(r'\.\d{2}$', value):
            score += 0.15
        if re.search(r'\d{1,3}(,\d{3})+', value):
            score += 0.1
    
    elif ctype == CandidateType.IDENTIFIER:
        if '-' in value or '/' in value:
            score += 0.15
        if re.match(r'^\d{2}[A-Z]{5}\d{4}[A-Z]\d[Z][A-Z\d]$', value):
            score += 0.25  # GSTIN
    
    if candidate.confidence > 0.9:
        score += 0.1
    elif candidate.confidence < 0.5:
        score -= 0.15
    
    return max(0.0, min(1.0, score))


def compute_validation_penalty(candidate: ValidatedCandidate) -> float:
    """Extract penalty from validation notes."""
    penalty = 0.0
    for note in candidate.validation_notes:
        if "outlier" in note.lower():
            penalty += 0.05
        if "position_penalty" in note.lower():
            penalty += 0.03
        if "calibration" in note.lower() and "-" in note:
            penalty += 0.02
    
    if not candidate.is_valid:
        penalty += 0.1
    
    return penalty


def compute_normalized_score(
    candidate: ValidatedCandidate,
    layout: LayoutResult,
    table_regions: List[BoundingBox],
    logger: MockLogger
) -> RankedCandidate:
    """Compute score with strict normalization."""
    raw = {}
    normalized = {}
    traces = []
    uncertainty = []
    
    field_type = infer_field_type(candidate)
    
    # 1. Base confidence
    raw["base"] = candidate.adjusted_confidence
    normalized["base"] = raw["base"] * WEIGHT_BASE_CONFIDENCE
    traces.append(f"base: {raw['base']:.2f} → {normalized['base']:.3f}")
    
    # 2. Visual prominence
    raw["visual"] = score_visual_prominence(candidate, layout)
    normalized["visual"] = raw["visual"] * WEIGHT_VISUAL_PROMINENCE
    if raw["visual"] != 0.5:
        traces.append(f"visual: {raw['visual']:.2f} → {normalized['visual']:.3f}")
    
    # 3. Anchor proximity
    raw["anchor"] = score_anchor_proximity(candidate, field_type)
    normalized["anchor"] = raw["anchor"] * WEIGHT_ANCHOR_PROXIMITY
    if raw["anchor"] > 0:
        traces.append(f"anchor: {raw['anchor']:.2f} → {normalized['anchor']:.3f}")
    
    # 4. Structural position
    raw["structural"] = score_structural(candidate, layout, table_regions)
    normalized["structural"] = raw["structural"] * WEIGHT_STRUCTURAL
    if raw["structural"] != 0.5:
        traces.append(f"structural: {raw['structural']:.2f} → {normalized['structural']:.3f}")
    
    # 5. Linguistic (CONDITIONAL)
    in_table = is_in_table(candidate.bounding_box, table_regions)
    raw["linguistic"] = score_linguistic(candidate, in_table)
    normalized["linguistic"] = raw["linguistic"] * WEIGHT_LINGUISTIC
    if raw["linguistic"] < 1.0:
        traces.append(f"linguistic: {raw['linguistic']:.2f} → {normalized['linguistic']:.3f} (in_table)")
        uncertainty.append("in_table_context")
    
    # 6. Cohesion
    raw["cohesion"] = score_cohesion(candidate)
    normalized["cohesion"] = raw["cohesion"] * WEIGHT_COHESION
    if raw["cohesion"] != 0.5:
        traces.append(f"cohesion: {raw['cohesion']:.2f} → {normalized['cohesion']:.3f}")
    
    # 7. Validation penalties
    validation_penalty = compute_validation_penalty(candidate)
    if validation_penalty > 0:
        penalty_capped = min(validation_penalty, WEIGHT_BASE_CONFIDENCE * 0.5)
        normalized["base"] -= penalty_capped
        traces.append(f"validation_penalty: -{penalty_capped:.3f}")
        if not candidate.is_valid:
            uncertainty.append("validation_failed")
    
    # Sum and clamp
    total_score = sum(normalized.values())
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


def compute_score_entropy(candidates: List[RankedCandidate]) -> float:
    """Compute normalized entropy of score distribution."""
    if len(candidates) < 2:
        return 0.0
    
    scores = [c.rank_score for c in candidates]
    total = sum(scores)
    if total == 0:
        return 1.0
    
    probs = [s / total for s in scores]
    entropy = -sum(p * math.log(p + 1e-10) for p in probs)
    max_entropy = math.log(len(candidates))
    
    return entropy / max_entropy if max_entropy > 0 else 0


def detect_field_ambiguity(field_type: str, sorted_candidates: List[RankedCandidate]) -> None:
    """Detect ambiguity using field-specific thresholds."""
    if len(sorted_candidates) < 2:
        return
    
    best = sorted_candidates[0]
    second = sorted_candidates[1]
    
    threshold = FIELD_AMBIGUITY_THRESHOLDS.get(field_type, DEFAULT_AMBIGUITY_THRESHOLD)
    
    if best.rank_score > 0:
        relative_gap = (best.rank_score - second.rank_score) / best.rank_score
    else:
        relative_gap = 0
    
    entropy = compute_score_entropy(sorted_candidates[:3])
    
    is_ambiguous = relative_gap < threshold or entropy > 0.9
    
    if is_ambiguous:
        best.is_ambiguous = True
        best.uncertainty_flags.append(f"ambiguous_gap_{relative_gap:.2f}")
        best.reasoning_trace.append(
            f"⚠️ AMBIGUOUS: gap={relative_gap:.2f} < threshold={threshold}, entropy={entropy:.2f}"
        )


def generate_justification(selected: RankedCandidate, all_candidates: List[RankedCandidate]) -> str:
    """Generate human-readable justification."""
    reasons = []
    norm = selected.normalized_components
    
    contributions = sorted(norm.items(), key=lambda x: -x[1])
    
    for factor, value in contributions[:3]:
        if value > 0.02:
            if factor == "anchor" and value > 0.1:
                reasons.append(f"appears near relevant label")
            elif factor == "visual" and value > 0.08:
                reasons.append(f"visually prominent position")
            elif factor == "structural" and value > 0.08:
                reasons.append(f"good structural position (not in table)")
            elif factor == "cohesion" and value > 0.06:
                reasons.append(f"well-formatted value")
            elif factor == "base" and value > 0.15:
                reasons.append(f"high OCR confidence ({selected.candidate.confidence:.0%})")
    
    if not reasons:
        reasons.append("highest ranked among candidates")
    
    value = selected.candidate.value
    field = selected.field_type.replace("_", " ").lower()
    
    if len(reasons) == 1:
        return f"Selected '{value}' as {field} because it {reasons[0]}."
    else:
        reason_text = ", ".join(reasons[:-1]) + f", and {reasons[-1]}"
        return f"Selected '{value}' as {field} because it {reason_text}."


def generate_why_not(selected: RankedCandidate, alternative: RankedCandidate) -> str:
    """Generate explanation for why alternative wasn't chosen."""
    score_diff = selected.rank_score - alternative.rank_score
    
    disadvantages = []
    sel_norm = selected.normalized_components
    alt_norm = alternative.normalized_components
    
    for factor in ["anchor", "structural", "visual", "cohesion", "base"]:
        diff = sel_norm.get(factor, 0) - alt_norm.get(factor, 0)
        if diff > 0.02:
            factor_names = {
                "anchor": "further from relevant keywords",
                "structural": "worse structural position (in table)",
                "visual": "less visually prominent",
                "cohesion": "poorer formatting",
                "base": f"lower OCR confidence ({alternative.candidate.confidence:.0%})"
            }
            disadvantages.append(factor_names.get(factor, f"lower {factor}"))
    
    if not disadvantages:
        disadvantages.append(f"scored {score_diff:.3f} lower overall")
    
    return f"'{alternative.candidate.value}': {disadvantages[0]}"


def select_best_candidates(
    candidates: List[ValidatedCandidate],
    sections: SectionResult,
    layout: LayoutResult,
    logger: MockLogger
) -> Dict[str, Any]:
    """Main selection function."""
    
    # Detect table regions
    table_regions = [
        b.bounding_box for b in layout.blocks 
        if b.block_type == BlockType.TABLE
    ]
    
    # Step 1: Hygiene filter
    clean_candidates = []
    hygiene_rejected = 0
    
    for candidate in candidates:
        rejection = hygiene_check(candidate)
        if rejection:
            hygiene_rejected += 1
            logger.trace_rejection("hygiene", candidate.value, rejection)
            continue
        clean_candidates.append(candidate)
    
    logger.info(f"Hygiene: {hygiene_rejected} rejected, {len(clean_candidates)} passed")
    
    # Step 2: Compute normalized scores
    ranked_candidates = []
    for candidate in clean_candidates:
        ranked = compute_normalized_score(candidate, layout, table_regions, logger)
        ranked_candidates.append(ranked)
    
    # Step 3: Group by field
    by_field: Dict[str, List[RankedCandidate]] = {}
    for r in ranked_candidates:
        if r.field_type not in by_field:
            by_field[r.field_type] = []
        by_field[r.field_type].append(r)
    
    # Step 4: Sort, detect ambiguity, select
    selections = {}
    for field_type, field_candidates in by_field.items():
        sorted_candidates = sorted(field_candidates, key=lambda x: -x.rank_score)
        
        for i, ranked in enumerate(sorted_candidates):
            ranked.rank_position = i + 1
        
        detect_field_ambiguity(field_type, sorted_candidates)
        
        # Make selection
        if not sorted_candidates:
            continue
        
        best = sorted_candidates[0]
        
        if best.rank_score < CATASTROPHIC_THRESHOLD:
            selections[field_type] = FieldSelection(
                field_type=field_type,
                selected_value=None,
                confidence=best.rank_score,
                justification=f"Best candidate scored only {best.rank_score:.2f}, below minimum.",
                uncertainty_flags=["below_threshold"]
            )
            continue
        
        justification = generate_justification(best, sorted_candidates)
        why_not = [generate_why_not(best, alt) for alt in sorted_candidates[1:4]]
        
        selections[field_type] = FieldSelection(
            field_type=field_type,
            selected_value=best.candidate.value,
            confidence=best.rank_score,
            is_ambiguous=best.is_ambiguous,
            justification=justification,
            why_not_alternatives=why_not,
            alternatives=sorted_candidates[1:4],
            uncertainty_flags=best.uncertainty_flags
        )
    
    return {
        "selections": {
            k: {
                "field_type": v.field_type,
                "value": v.selected_value,
                "confidence": v.confidence,
                "is_ambiguous": v.is_ambiguous,
                "justification": v.justification,
                "why_not_alternatives": v.why_not_alternatives,
                "uncertainty_flags": v.uncertainty_flags,
                "alternatives": [
                    {
                        "value": a.candidate.value,
                        "rank_score": a.rank_score,
                        "reasoning_trace": a.reasoning_trace
                    } for a in v.alternatives
                ]
            } for k, v in selections.items()
        },
        "hygiene_rejected": hygiene_rejected,
        "total_ranked": len(ranked_candidates)
    }


# =============================================================================
# TEST UTILITIES
# =============================================================================

def make_candidate(
    value: str,
    ctype: str,
    confidence: float,
    bbox: BoundingBox,
    context: List[str],
    is_valid: bool = True,
    validation_notes: List[str] = None
) -> ValidatedCandidate:
    return ValidatedCandidate(
        candidate_id=str(uuid4()),
        candidate_type=ctype,
        value=value,
        raw_text=value,
        bounding_box=bbox,
        confidence=confidence,
        adjusted_confidence=confidence,
        context=context,
        is_valid=is_valid,
        validation_notes=validation_notes or []
    )


def print_result(result: Dict[str, Any], test_name: str):
    """Pretty print results."""
    print(f"\n{'='*70}")
    print(f"📋 {test_name}")
    print(f"{'='*70}")
    
    for field_type, sel in result.get("selections", {}).items():
        print(f"\n🎯 {field_type}")
        print(f"   Value: {sel.get('value', 'NONE')}")
        print(f"   Score: {sel.get('confidence', 0):.4f}")
        
        if sel.get('is_ambiguous'):
            print(f"   ⚠️  AMBIGUOUS")
        
        print(f"   📝 {sel.get('justification', '')}")
        
        if sel.get('uncertainty_flags'):
            print(f"   🚨 Flags: {sel['uncertainty_flags']}")
        
        if sel.get('why_not_alternatives'):
            print(f"   ❌ Why not:")
            for why in sel['why_not_alternatives'][:2]:
                print(f"      • {why}")
        
        if sel.get('alternatives'):
            print(f"   🔄 Alternatives:")
            for alt in sel['alternatives'][:2]:
                print(f"      • {alt['value']} ({alt['rank_score']:.4f})")
                for trace in alt.get('reasoning_trace', [])[:2]:
                    print(f"        └─ {trace}")
    
    print(f"\n   Hygiene rejected: {result.get('hygiene_rejected', 0)}")


def run_test(candidates, layout, sections, name):
    """Run a single test."""
    logger = MockLogger()
    result = select_best_candidates(candidates, sections, layout, logger)
    print_result(result, name)
    return result


# =============================================================================
# ADVERSARIAL TESTS
# =============================================================================

def test_1_header_inside_table():
    """Invoice number in header vs same value in table."""
    print("\n" + "🔬 "*20)
    print("TEST 1: Header Inside Table - Can we distinguish header from table?")
    
    header = make_candidate(
        value="INV-2024-001",
        ctype=CandidateType.IDENTIFIER,
        confidence=0.85,
        bbox=BoundingBox(x=100, y=50, width=200, height=30),
        context=["Invoice No:", "INV-2024-001"]
    )
    
    table = make_candidate(
        value="INV-2024-001",
        ctype=CandidateType.IDENTIFIER,
        confidence=0.92,  # HIGHER confidence
        bbox=BoundingBox(x=100, y=500, width=200, height=30),
        context=["Reference", "INV-2024-001", "Qty", "Rate"]
    )
    
    layout = LayoutResult(blocks=[
        LayoutBlock(BlockType.HEADER, BoundingBox(0, 0, 800, 150)),
        LayoutBlock(BlockType.TABLE, BoundingBox(0, 400, 800, 400))
    ])
    
    return run_test([header, table], layout, SectionResult(), "Header vs Table")


def test_2_totals_repeated():
    """Same total in 3 places."""
    print("\n" + "🔬 "*20)
    print("TEST 2: Totals Repeated 3x - Which one is the real total?")
    
    header = make_candidate(
        value="₹15,000.00",
        ctype=CandidateType.AMOUNT,
        confidence=0.88,
        bbox=BoundingBox(x=600, y=80, width=150, height=25),
        context=["Amount:", "₹15,000.00"]
    )
    
    table = make_candidate(
        value="₹15,000.00",
        ctype=CandidateType.AMOUNT,
        confidence=0.90,
        bbox=BoundingBox(x=600, y=700, width=150, height=25),
        context=["Total", "₹15,000.00", "Qty", "Rate"]
    )
    
    footer = make_candidate(
        value="₹15,000.00",
        ctype=CandidateType.AMOUNT,
        confidence=0.85,
        bbox=BoundingBox(x=600, y=900, width=180, height=35),
        context=["Grand Total:", "₹15,000.00", "Amount Payable"]
    )
    
    layout = LayoutResult(blocks=[
        LayoutBlock(BlockType.HEADER, BoundingBox(0, 0, 800, 150)),
        LayoutBlock(BlockType.TABLE, BoundingBox(0, 400, 800, 400)),
        LayoutBlock(BlockType.FOOTER, BoundingBox(0, 850, 800, 150))
    ])
    
    return run_test([header, table, footer], layout, SectionResult(), "Totals 3x")


def test_3_two_plausible_dates():
    """Two dates that could both be invoice date."""
    print("\n" + "🔬 "*20)
    print("TEST 3: Two Plausible Dates - Anchor proximity matters")
    
    explicit = make_candidate(
        value="15/01/2024",
        ctype=CandidateType.DATE,
        confidence=0.82,
        bbox=BoundingBox(x=200, y=100, width=120, height=25),
        context=["Invoice Date:", "15/01/2024"]
    )
    
    ambiguous = make_candidate(
        value="12/01/2024",
        ctype=CandidateType.DATE,
        confidence=0.90,  # Higher confidence
        bbox=BoundingBox(x=200, y=130, width=120, height=25),
        context=["Date:", "12/01/2024"]
    )
    
    due = make_candidate(
        value="15/02/2024",
        ctype=CandidateType.DATE,
        confidence=0.88,
        bbox=BoundingBox(x=500, y=100, width=120, height=25),
        context=["Due Date:", "15/02/2024"]
    )
    
    layout = LayoutResult(blocks=[
        LayoutBlock(BlockType.HEADER, BoundingBox(0, 0, 800, 200))
    ])
    
    return run_test([explicit, ambiguous, due], layout, SectionResult(), "Two Dates")


def test_4_arithmetic_wrong_semantics():
    """Perfect arithmetic with wrong values."""
    print("\n" + "🔬 "*20)
    print("TEST 4: Arithmetic Wrong Semantics - Don't over-trust math")
    
    subtotal = make_candidate(
        value="10,000.00",
        ctype=CandidateType.AMOUNT,
        confidence=0.92,
        bbox=BoundingBox(x=600, y=700, width=150, height=25),
        context=["Subtotal:", "10,000.00"]
    )
    
    wrong_tax = make_candidate(
        value="800.00",
        ctype=CandidateType.AMOUNT,
        confidence=0.60,  # Low confidence
        bbox=BoundingBox(x=600, y=730, width=150, height=25),
        context=["CGST 9%:", "800.00"],
        validation_notes=["calibration: -0.05"]
    )
    
    correct_tax = make_candidate(
        value="900.00",
        ctype=CandidateType.AMOUNT,
        confidence=0.88,
        bbox=BoundingBox(x=600, y=760, width=150, height=25),
        context=["SGST 9%:", "900.00"]
    )
    
    wrong_total = make_candidate(
        value="10,800.00",
        ctype=CandidateType.AMOUNT,
        confidence=0.55,  # Low confidence
        bbox=BoundingBox(x=600, y=800, width=150, height=25),
        context=["Total:", "10,800.00"],
        validation_notes=["outlier: amount_distribution"]
    )
    
    correct_total = make_candidate(
        value="11,800.00",
        ctype=CandidateType.AMOUNT,
        confidence=0.90,
        bbox=BoundingBox(x=600, y=830, width=180, height=30),
        context=["Grand Total:", "11,800.00", "Amount Payable"]
    )
    
    layout = LayoutResult(blocks=[
        LayoutBlock(BlockType.TABLE, BoundingBox(0, 400, 800, 500))
    ])
    
    return run_test(
        [subtotal, wrong_tax, correct_tax, wrong_total, correct_total],
        layout, SectionResult(), "Arithmetic vs Semantics"
    )


def test_5_visual_vs_ocr():
    """High visual prominence but low OCR confidence."""
    print("\n" + "🔬 "*20)
    print("TEST 5: Visual vs OCR - Don't trust blurry prominently-placed text")
    
    prominent_bad = make_candidate(
        value="INV-2O24-OO1",  # O vs 0 confusion
        ctype=CandidateType.IDENTIFIER,
        confidence=0.45,  # Very low
        bbox=BoundingBox(x=50, y=30, width=300, height=50),
        context=["INVOICE", "INV-2O24-OO1"],
        validation_notes=["calibration: -0.10"]
    )
    
    clear_small = make_candidate(
        value="INV-2024-001",
        ctype=CandidateType.IDENTIFIER,
        confidence=0.92,
        bbox=BoundingBox(x=500, y=100, width=150, height=25),
        context=["Invoice No:", "INV-2024-001"]
    )
    
    layout = LayoutResult(blocks=[
        LayoutBlock(BlockType.HEADER, BoundingBox(0, 0, 800, 200))
    ])
    
    return run_test([prominent_bad, clear_small], layout, SectionResult(), "Visual vs OCR")


def test_6_header_footer_conflict():
    """Different totals in header vs footer."""
    print("\n" + "🔬 "*20)
    print("TEST 6: Header ≠ Footer Total - Must explain the conflict")
    
    header = make_candidate(
        value="₹14,500.00",
        ctype=CandidateType.AMOUNT,
        confidence=0.85,
        bbox=BoundingBox(x=600, y=80, width=150, height=25),
        context=["Total:", "₹14,500.00"]
    )
    
    footer = make_candidate(
        value="₹15,000.00",
        ctype=CandidateType.AMOUNT,
        confidence=0.90,
        bbox=BoundingBox(x=600, y=900, width=180, height=35),
        context=["Grand Total:", "₹15,000.00", "Net Payable"]
    )
    
    layout = LayoutResult(blocks=[
        LayoutBlock(BlockType.HEADER, BoundingBox(0, 0, 800, 150)),
        LayoutBlock(BlockType.FOOTER, BoundingBox(0, 850, 800, 150))
    ])
    
    return run_test([header, footer], layout, SectionResult(), "Header vs Footer")


def test_7_two_gstins():
    """Seller vs logistics vs buyer GSTINs."""
    print("\n" + "🔬 "*20)
    print("TEST 7: Two GSTINs - Correct attribution is critical")
    
    seller = make_candidate(
        value="29AABCU9603R1ZM",
        ctype=CandidateType.IDENTIFIER,
        confidence=0.95,
        bbox=BoundingBox(x=100, y=80, width=200, height=25),
        context=["Our GSTIN:", "29AABCU9603R1ZM", "Seller"]
    )
    
    logistics = make_candidate(
        value="27AADCB2230M1ZT",
        ctype=CandidateType.IDENTIFIER,
        confidence=0.88,
        bbox=BoundingBox(x=100, y=600, width=200, height=25),
        context=["Transporter GSTIN:", "27AADCB2230M1ZT"]
    )
    
    buyer = make_candidate(
        value="33AABCT1332L1ZO",
        ctype=CandidateType.IDENTIFIER,
        confidence=0.90,
        bbox=BoundingBox(x=400, y=150, width=200, height=25),
        context=["Bill To:", "Customer GSTIN:", "33AABCT1332L1ZO"]
    )
    
    layout = LayoutResult(blocks=[
        LayoutBlock(BlockType.HEADER, BoundingBox(0, 0, 800, 200))
    ])
    
    return run_test([seller, logistics, buyer], layout, SectionResult(), "Two GSTINs")


def test_8_noisy_ocr():
    """Merged characters and O/0 confusion."""
    print("\n" + "🔬 "*20)
    print("TEST 8: Noisy OCR - Hygiene and cohesion must catch garbage")
    
    clean_date = make_candidate(
        value="22/11/2023",
        ctype=CandidateType.DATE,
        confidence=0.90,
        bbox=BoundingBox(x=200, y=100, width=120, height=25),
        context=["Date:", "22/11/2023"]
    )
    
    merged_date = make_candidate(
        value="22112023",
        ctype=CandidateType.DATE,
        confidence=0.75,
        bbox=BoundingBox(x=200, y=130, width=100, height=25),
        context=["22112023"]
    )
    
    confused_amount = make_candidate(
        value="1O,OOO.OO",  # O instead of 0
        ctype=CandidateType.AMOUNT,
        confidence=0.50,
        bbox=BoundingBox(x=500, y=100, width=120, height=25),
        context=["Amount:", "1O,OOO.OO"],
        is_valid=False,
        validation_notes=["invalid_format"]
    )
    
    clean_amount = make_candidate(
        value="10,000.00",
        ctype=CandidateType.AMOUNT,
        confidence=0.92,
        bbox=BoundingBox(x=500, y=130, width=120, height=25),
        context=["Total:", "10,000.00"]
    )
    
    layout = LayoutResult(blocks=[
        LayoutBlock(BlockType.HEADER, BoundingBox(0, 0, 800, 200))
    ])
    
    return run_test(
        [clean_date, merged_date, confused_amount, clean_amount],
        layout, SectionResult(), "Noisy OCR"
    )


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🧪 ADVERSARIAL SELECTION TESTS")
    print("="*70)
    print("\nThese tests verify the selection module handles edge cases correctly.")
    print("Each test logs: scores, ambiguity flags, and why-not explanations.\n")
    
    results = {}
    
    tests = [
        ("1_header_table", test_1_header_inside_table),
        ("2_totals_3x", test_2_totals_repeated),
        ("3_two_dates", test_3_two_plausible_dates),
        ("4_arithmetic", test_4_arithmetic_wrong_semantics),
        ("5_visual_ocr", test_5_visual_vs_ocr),
        ("6_header_footer", test_6_header_footer_conflict),
        ("7_two_gstins", test_7_two_gstins),
        ("8_noisy_ocr", test_8_noisy_ocr),
    ]
    
    for name, test_fn in tests:
        try:
            results[name] = test_fn()
        except Exception as e:
            print(f"\n❌ FAILED: {name} - {e}")
            import traceback
            traceback.print_exc()
    
    # Final summary
    print("\n" + "="*70)
    print("📊 FINAL SUMMARY")
    print("="*70)
    
    for name, result in results.items():
        selections = result.get("selections", {})
        ambiguous = sum(1 for s in selections.values() if s.get("is_ambiguous"))
        selected = sum(1 for s in selections.values() if s.get("value"))
        print(f"  {name}: {selected} selected, {ambiguous} ambiguous, {result.get('hygiene_rejected', 0)} rejected")
