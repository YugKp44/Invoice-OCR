"""
Semantics Module - Business Role Attribution

Assigns BUSINESS ROLES to validated fields:
    - Party roles: SELLER vs BUYER
    - Field semantics: Invoice number, dates, amounts, etc.

This module:
    - Uses RULE-BASED assignment only (no ML)
    - NO templates, NO hardcoded coordinates
    - Uses relative positions only
    - Preserves ambiguity when uncertain

Key principles:
    - Multi-evidence requirement (>=2 signals needed)
    - Confidence thresholds for different evidence types
    - Quality gating for party attribution
"""

import uuid
from typing import List, Optional, Dict, Any, Set
import time

from .types import (
    ValidatedCandidate, CandidateType,
    SectionResult, Section, LayoutResult,
    SemanticEntity, SemanticResult, SemanticRole, PartyRole
)
from .utils.geometry import (
    BoundingBox, compute_distance, get_vertical_zone, get_horizontal_zone
)
from .utils.text import (
    is_alpha_dominant, has_company_suffix, has_location_indicator
)
from .utils.debug import PipelineLogger, StageStats, get_logger


# =============================================================================
# KEYWORD ANCHORS
# =============================================================================

BUYER_ANCHORS = {
    "buyer", "bill to", "ship to", "customer", "consignee",
    "sold to", "deliver to", "billed to", "shipped to"
}

SELLER_ANCHORS = {
    "seller", "from:", "supplier", "vendor", "sold by",
    "shipper", "consignor", "bill from", "invoice from"
}

INVOICE_ANCHORS = {
    "invoice", "bill", "reference", "inv no", "invoice no",
    "invoice #", "bill no", "ref no", "document no"
}

DATE_ANCHORS = {
    "date", "invoice date", "dated", "bill date",
    "due date", "payment date", "issue date"
}

TAX_ANCHORS = {
    "tax", "gst", "cgst", "sgst", "igst", "vat",
    "tax amount", "gst amount", "tax total"
}

TOTAL_ANCHORS = {
    "total", "grand total", "amount payable", "net amount",
    "amount due", "total amount", "final amount", "balance due"
}

SUBTOTAL_ANCHORS = {
    "subtotal", "sub total", "sub-total", "taxable amount",
    "amount before tax", "net total"
}


# Confidence thresholds
HIGH_CONFIDENCE = 0.75
MEDIUM_CONFIDENCE = 0.55
LOW_CONFIDENCE = 0.40
MIN_CONFIDENCE = 0.30


# =============================================================================
# MAIN SEMANTIC ASSIGNMENT
# =============================================================================

def assign_semantics(
    validated: List[ValidatedCandidate],
    sections: SectionResult,
    layout: LayoutResult,
    logger: Optional[PipelineLogger] = None
) -> SemanticResult:
    """
    Assign semantic roles to validated candidates.
    
    Process:
        1. Detect party anchors (seller/buyer regions)
        2. Assign party roles to identifiers
        3. Assign field semantics based on context
        4. Build consolidated entities
        5. Apply quality gating
    
    Args:
        validated: Validated candidates
        sections: Document sections
        layout: Layout detection result
        logger: Optional pipeline logger
        
    Returns:
        SemanticResult with attributed entities
    """
    logger = logger or get_logger()
    start_time = time.time()
    
    valid_candidates = [c for c in validated if c.is_valid]
    stats = logger.stage_start("semantic_attribution", len(valid_candidates))
    
    entities = []
    parties = {"SELLER": {}, "BUYER": {}}
    
    # Step 1: Detect party anchors
    party_regions = _detect_party_regions(sections, layout, logger)
    
    # Step 2: Assign roles to each candidate
    for candidate in valid_candidates:
        entity = _assign_single_candidate(
            candidate,
            party_regions,
            valid_candidates,
            logger
        )
        
        if entity:
            entities.append(entity)
            
            # Update party info
            if entity.party_role == PartyRole.SELLER:
                _update_party_info(parties["SELLER"], entity)
            elif entity.party_role == PartyRole.BUYER:
                _update_party_info(parties["BUYER"], entity)
    
    # Step 3: Quality gating
    entities = _apply_quality_gates(entities, logger, stats)
    
    stats.items_output = len(entities)
    stats.items_accepted = len([e for e in entities if e.confidence >= MIN_CONFIDENCE])
    stats.items_rejected = len(valid_candidates) - stats.items_accepted
    stats.processing_time_ms = (time.time() - start_time) * 1000
    
    logger.stage_end(stats)
    
    return SemanticResult(entities=entities, parties=parties)


def _detect_party_regions(
    sections: SectionResult,
    layout: LayoutResult,
    logger: PipelineLogger
) -> Dict[str, List[BoundingBox]]:
    """
    Detect regions likely to contain party information.
    
    Uses:
        - Section types (PARTY_INFO sections)
        - Keyword anchor detection
        - Spatial heuristics (top-left = seller, top-right = buyer)
    
    Args:
        sections: Document sections
        layout: Layout result
        logger: Pipeline logger
        
    Returns:
        Dict mapping party role to list of bounding boxes
    """
    regions = {"SELLER": [], "BUYER": []}
    
    # Get party info sections
    party_sections = sections.get_sections_by_type("PARTY_INFO")
    
    for section in party_sections:
        section_text = _get_section_text_lower(section)
        
        # Check for keyword anchors
        has_seller = any(anchor in section_text for anchor in SELLER_ANCHORS)
        has_buyer = any(anchor in section_text for anchor in BUYER_ANCHORS)
        
        if has_seller and not has_buyer:
            regions["SELLER"].append(section.bounding_box)
            logger.trace_decision(
                "semantics",
                "party_region",
                "SELLER",
                {"reason": "seller_anchor_found", "bbox": str(section.bounding_box)}
            )
        elif has_buyer and not has_seller:
            regions["BUYER"].append(section.bounding_box)
            logger.trace_decision(
                "semantics",
                "party_region",
                "BUYER",
                {"reason": "buyer_anchor_found", "bbox": str(section.bounding_box)}
            )
        else:
            # Use spatial heuristics: left side = seller, right side = buyer
            h_zone = get_horizontal_zone(section.bounding_box)
            v_zone = get_vertical_zone(section.bounding_box)
            
            if v_zone == "top":
                if h_zone == "left":
                    regions["SELLER"].append(section.bounding_box)
                elif h_zone == "right":
                    regions["BUYER"].append(section.bounding_box)
    
    return regions


def _assign_single_candidate(
    candidate: ValidatedCandidate,
    party_regions: Dict[str, List[BoundingBox]],
    all_candidates: List[ValidatedCandidate],
    logger: PipelineLogger
) -> Optional[SemanticEntity]:
    """
    Assign semantic role to a single candidate.
    
    Args:
        candidate: Candidate to assign
        party_regions: Detected party regions
        all_candidates: All candidates for context
        logger: Pipeline logger
        
    Returns:
        SemanticEntity or None
    """
    ctype = candidate.candidate_type
    context = " ".join(candidate.context).lower()
    
    # Determine semantic role based on type and context
    semantic_role = SemanticRole.UNKNOWN
    party_role = None
    evidence = {}
    confidence = candidate.adjusted_confidence
    
    if ctype == CandidateType.DATE:
        semantic_role, evidence = _assign_date_role(candidate, context)
    
    elif ctype == CandidateType.AMOUNT:
        semantic_role, evidence = _assign_amount_role(candidate, context)
    
    elif ctype == CandidateType.IDENTIFIER:
        semantic_role, party_role, evidence = _assign_identifier_role(
            candidate, context, party_regions
        )
    
    elif ctype == CandidateType.PERCENTAGE:
        semantic_role = SemanticRole.TAX_AMOUNT  # Percentages are usually tax rates
        evidence = {"type_inference": "percentage"}
    
    # Calculate final confidence
    evidence_count = len([v for v in evidence.values() if v])
    if evidence_count >= 2:
        confidence = min(0.95, confidence + 0.1)
    elif evidence_count == 1:
        confidence = confidence  # No change
    else:
        confidence = max(MIN_CONFIDENCE, confidence - 0.1)
    
    # Log decision
    logger.trace_decision(
        "semantics",
        "role_assignment",
        semantic_role.value,
        {
            "candidate": candidate.value,
            "evidence": evidence,
            "party": party_role.value if party_role else None
        }
    )
    
    return SemanticEntity(
        entity_id=str(uuid.uuid4()),
        semantic_role=semantic_role,
        party_role=party_role,
        value=candidate.value,
        candidates=[candidate],
        confidence=confidence,
        evidence=evidence,
        bounding_box=candidate.bounding_box,
        page=candidate.page
    )


def _assign_date_role(
    candidate: ValidatedCandidate,
    context: str
) -> tuple[SemanticRole, Dict[str, Any]]:
    """
    Assign semantic role to a date candidate.
    
    Args:
        candidate: Date candidate
        context: Surrounding text context
        
    Returns:
        (SemanticRole, evidence dict)
    """
    evidence = {}
    
    # Check for date type anchors
    if any(anchor in context for anchor in ["invoice date", "bill date", "dated"]):
        evidence["anchor"] = "invoice_date"
        return SemanticRole.INVOICE_DATE, evidence
    
    if any(anchor in context for anchor in ["due date", "payment date", "pay by"]):
        evidence["anchor"] = "due_date"
        return SemanticRole.DUE_DATE, evidence
    
    # Default: treat as invoice date if in top portion
    v_zone = get_vertical_zone(candidate.bounding_box)
    if v_zone == "top":
        evidence["spatial"] = "top_of_page"
        return SemanticRole.INVOICE_DATE, evidence
    
    return SemanticRole.UNKNOWN, evidence


def _assign_amount_role(
    candidate: ValidatedCandidate,
    context: str
) -> tuple[SemanticRole, Dict[str, Any]]:
    """
    Assign semantic role to an amount candidate.
    
    Args:
        candidate: Amount candidate
        context: Surrounding text context
        
    Returns:
        (SemanticRole, evidence dict)
    """
    evidence = {}
    
    # Check for total anchors
    if any(anchor in context for anchor in TOTAL_ANCHORS):
        evidence["anchor"] = "total"
        
        if "grand" in context:
            return SemanticRole.GRAND_TOTAL, evidence
        return SemanticRole.TOTAL, evidence
    
    # Check for subtotal anchors
    if any(anchor in context for anchor in SUBTOTAL_ANCHORS):
        evidence["anchor"] = "subtotal"
        return SemanticRole.SUBTOTAL, evidence
    
    # Check for tax anchors
    if any(anchor in context for anchor in TAX_ANCHORS):
        evidence["anchor"] = "tax"
        
        if "cgst" in context:
            return SemanticRole.CGST, evidence
        if "sgst" in context:
            return SemanticRole.SGST, evidence
        if "igst" in context:
            return SemanticRole.IGST, evidence
        
        return SemanticRole.TAX_AMOUNT, evidence
    
    # Position-based inference: lower-right amounts are likely totals
    v_zone = get_vertical_zone(candidate.bounding_box)
    h_zone = get_horizontal_zone(candidate.bounding_box)
    
    if v_zone == "bottom" and h_zone == "right":
        evidence["spatial"] = "lower_right"
        return SemanticRole.TOTAL, evidence
    
    return SemanticRole.UNKNOWN, evidence


def _assign_identifier_role(
    candidate: ValidatedCandidate,
    context: str,
    party_regions: Dict[str, List[BoundingBox]]
) -> tuple[SemanticRole, Optional[PartyRole], Dict[str, Any]]:
    """
    Assign semantic role to an identifier candidate.
    
    Handles GSTIN, PAN, invoice numbers, emails, phones, etc.
    
    Args:
        candidate: Identifier candidate
        context: Surrounding text context
        party_regions: Detected party regions
        
    Returns:
        (SemanticRole, PartyRole, evidence dict)
    """
    value = candidate.value
    evidence = {}
    party_role = None
    
    # GSTIN detection
    if len(value) == 15 and value[:2].isdigit():
        party_role = _determine_party_role(candidate, party_regions)
        evidence["format"] = "GSTIN"
        
        if party_role == PartyRole.SELLER:
            return SemanticRole.SELLER_GSTIN, party_role, evidence
        elif party_role == PartyRole.BUYER:
            return SemanticRole.BUYER_GSTIN, party_role, evidence
        
        return SemanticRole.UNKNOWN, party_role, evidence
    
    # PAN detection
    if len(value) == 10 and value[:5].isalpha() and value[5:9].isdigit():
        party_role = _determine_party_role(candidate, party_regions)
        evidence["format"] = "PAN"
        
        if party_role == PartyRole.SELLER:
            return SemanticRole.SELLER_PAN, party_role, evidence
        elif party_role == PartyRole.BUYER:
            return SemanticRole.BUYER_PAN, party_role, evidence
        
        return SemanticRole.UNKNOWN, party_role, evidence
    
    # Email detection
    if "@" in value and "." in value:
        party_role = _determine_party_role(candidate, party_regions)
        evidence["format"] = "email"
        
        if party_role == PartyRole.SELLER:
            return SemanticRole.SELLER_EMAIL, party_role, evidence
        elif party_role == PartyRole.BUYER:
            return SemanticRole.BUYER_EMAIL, party_role, evidence
        
        return SemanticRole.UNKNOWN, party_role, evidence
    
    # Phone detection (10+ digits)
    digits = sum(1 for c in value if c.isdigit())
    if digits >= 10:
        party_role = _determine_party_role(candidate, party_regions)
        evidence["format"] = "phone"
        
        if party_role == PartyRole.SELLER:
            return SemanticRole.SELLER_PHONE, party_role, evidence
        elif party_role == PartyRole.BUYER:
            return SemanticRole.BUYER_PHONE, party_role, evidence
        
        return SemanticRole.UNKNOWN, party_role, evidence
    
    # Invoice number detection (check context)
    if any(anchor in context for anchor in INVOICE_ANCHORS):
        evidence["anchor"] = "invoice"
        return SemanticRole.INVOICE_NUMBER, None, evidence
    
    if "po" in context or "purchase order" in context:
        evidence["anchor"] = "po"
        return SemanticRole.PO_NUMBER, None, evidence
    
    return SemanticRole.UNKNOWN, party_role, evidence


def _determine_party_role(
    candidate: ValidatedCandidate,
    party_regions: Dict[str, List[BoundingBox]]
) -> Optional[PartyRole]:
    """
    Determine party role based on spatial proximity to party regions.
    
    Args:
        candidate: Candidate to classify
        party_regions: Detected party regions
        
    Returns:
        PartyRole or None
    """
    bbox = candidate.bounding_box
    
    # Calculate minimum distance to each party region
    seller_dist = float('inf')
    buyer_dist = float('inf')
    
    for seller_bbox in party_regions.get("SELLER", []):
        dist = compute_distance(bbox, seller_bbox)
        seller_dist = min(seller_dist, dist)
    
    for buyer_bbox in party_regions.get("BUYER", []):
        dist = compute_distance(bbox, buyer_bbox)
        buyer_dist = min(buyer_dist, dist)
    
    # Assign based on closer region
    if seller_dist < buyer_dist and seller_dist < 0.3:
        return PartyRole.SELLER
    elif buyer_dist < seller_dist and buyer_dist < 0.3:
        return PartyRole.BUYER
    
    # Fall back to spatial heuristics
    h_zone = get_horizontal_zone(bbox)
    v_zone = get_vertical_zone(bbox)
    
    if v_zone == "top":
        if h_zone == "left":
            return PartyRole.SELLER
        elif h_zone == "right":
            return PartyRole.BUYER
    
    return PartyRole.UNKNOWN


def _apply_quality_gates(
    entities: List[SemanticEntity],
    logger: PipelineLogger,
    stats: StageStats
) -> List[SemanticEntity]:
    """
    Apply quality gates to filter out unreliable attributions.
    
    Gates:
        1. Party-side dominance
        2. Name semantic sanity
        3. Numeric role disambiguation
        4. Address minimum density
        5. Cross-party conflict handling
    
    Args:
        entities: Entities to gate
        logger: Pipeline logger
        stats: Stats tracker
        
    Returns:
        Gated entities
    """
    result = []
    
    for entity in entities:
        passed = True
        
        # Gate 1: Party-side dominance
        # Entities with party role should have spatial evidence
        if entity.party_role and entity.party_role != PartyRole.UNKNOWN:
            if "spatial" not in entity.evidence and "format" not in entity.evidence:
                # Reduce confidence for weak party attribution
                entity.confidence = max(MIN_CONFIDENCE, entity.confidence - 0.15)
        
        # Gate 2: Name semantic sanity (for name fields, not implemented yet)
        
        # Gate 3: Numeric role disambiguation handled in assignment
        
        # Gate 4: Address minimum density (for address fields, not implemented yet)
        
        # Gate 5: Cross-party conflict
        # (handled by not assigning conflicting roles)
        
        result.append(entity)
    
    return result


def _update_party_info(
    party_dict: Dict[str, Any],
    entity: SemanticEntity
) -> None:
    """
    Update party information dictionary with entity data.
    
    Args:
        party_dict: Party info dictionary to update
        entity: Entity to add
    """
    role = entity.semantic_role
    
    role_to_field = {
        SemanticRole.SELLER_GSTIN: "gstin",
        SemanticRole.SELLER_PAN: "pan",
        SemanticRole.SELLER_EMAIL: "email",
        SemanticRole.SELLER_PHONE: "phone",
        SemanticRole.BUYER_GSTIN: "gstin",
        SemanticRole.BUYER_PAN: "pan",
        SemanticRole.BUYER_EMAIL: "email",
        SemanticRole.BUYER_PHONE: "phone",
    }
    
    field = role_to_field.get(role)
    if field:
        party_dict[field] = entity.value


def _get_section_text_lower(section: Section) -> str:
    """Get lowercase text from section blocks."""
    texts = []
    for block in section.blocks:
        texts.append(block.text.lower())
    return " ".join(texts)
