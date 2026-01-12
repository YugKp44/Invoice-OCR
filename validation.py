"""
Validation Module - Soft Constraint-Based Candidate Validation

This module applies SOFT constraints to candidates.
Hard rejection is minimized - most candidates remain in the pool
for ranking-based selection to decide.

Phase 1 Constraints:
    - Format validity (type-specific shape rules) - soft flag, not rejection
    - Deduplication (remove exact duplicates)
    - Arithmetic consistency (amount sanity checks) - boost, not reject

Phase 2 Constraints:
    - Statistical outlier detection - penalty, not rejection
    - Positional consistency - penalty, not rejection
    - Cross-page stability - penalty, not rejection
    - Confidence calibration

Principle: 
    - Never hard-reject header line candidates
    - Soft penalties instead of hard rejections
    - Final selection happens in selection.py
"""

import re
import math
from typing import List, Optional, Dict, Any, Callable
import time

from .types import (
    ScoredCandidate, ValidatedCandidate, CandidateType
)
from .utils.geometry import compute_distance
from .utils.debug import PipelineLogger, StageStats, get_logger


def validate_candidates(
    scored: List[ScoredCandidate],
    logger: Optional[PipelineLogger] = None
) -> List[ValidatedCandidate]:
    """
    Validate and filter scored candidates.
    
    Two-phase validation:
        Phase 1: Hard constraints (format, duplicates, arithmetic)
        Phase 2: Soft constraints (outliers, position, confidence calibration)
    
    Args:
        scored: List of scored candidates
        logger: Optional pipeline logger
        
    Returns:
        List of validated candidates
    """
    logger = logger or get_logger()
    start_time = time.time()
    
    stats = logger.stage_start("validation", len(scored))
    
    # Phase 1: Hard constraints
    phase1_result = _phase1_validation(scored, logger, stats)
    
    # Phase 2: Soft constraints and calibration
    phase2_result = _phase2_validation(phase1_result, logger, stats)
    
    # Filter to only valid candidates
    valid_candidates = [c for c in phase2_result if c.is_valid]
    
    stats.items_output = len(valid_candidates)
    stats.items_accepted = len(valid_candidates)
    stats.processing_time_ms = (time.time() - start_time) * 1000
    
    logger.stage_end(stats)
    
    return phase2_result  # Return all, including invalid for debugging


def _phase1_validation(
    candidates: List[ScoredCandidate],
    logger: PipelineLogger,
    stats: StageStats
) -> List[ValidatedCandidate]:
    """
    Phase 1: Hard constraints validation.
    
    Checks:
        1. Format validity (type-specific)
        2. Deduplication
        3. Arithmetic consistency
    
    Args:
        candidates: Candidates to validate
        logger: Pipeline logger
        stats: Stats tracker
        
    Returns:
        Validated candidates
    """
    validated = []
    
    for candidate in candidates:
        notes = []
        is_valid = True
        
        # Format validity check
        format_valid, format_reason = _check_format_validity(candidate)
        if not format_valid:
            is_valid = False
            notes.append(f"format_invalid: {format_reason}")
            stats.add_rejection("format_invalid")
            logger.trace_rejection("validation", candidate.value, format_reason)
        
        validated_candidate = ValidatedCandidate(
            candidate_id=candidate.candidate_id,
            candidate_type=candidate.candidate_type,
            value=candidate.value,
            raw_text=candidate.raw_text,
            bounding_box=candidate.bounding_box,
            confidence=candidate.confidence,
            pattern_name=candidate.pattern_name,
            page=candidate.page,
            context=candidate.context,
            metadata=candidate.metadata,
            score=candidate.score,
            score_breakdown=candidate.score_breakdown,
            rank=candidate.rank,
            is_valid=is_valid,
            validation_notes=notes,
            adjusted_confidence=candidate.score
        )
        
        validated.append(validated_candidate)
    
    # Deduplication (keep higher scored for exact value matches)
    validated = _deduplicate_exact(validated, stats)
    
    # Arithmetic consistency check for amounts
    validated = _check_arithmetic_consistency(validated, logger)
    
    return validated


def _phase2_validation(
    candidates: List[ValidatedCandidate],
    logger: PipelineLogger,
    stats: StageStats
) -> List[ValidatedCandidate]:
    """
    Phase 2: Soft constraints and confidence calibration.
    
    Checks:
        1. Statistical outliers
        2. Positional consistency
        3. Cross-page stability
        4. Confidence calibration
    
    Args:
        candidates: Phase 1 validated candidates
        logger: Pipeline logger
        stats: Stats tracker
        
    Returns:
        Further validated candidates
    """
    result = []
    
    for candidate in candidates:
        if not candidate.is_valid:
            result.append(candidate)
            continue
        
        adjusted_conf = candidate.adjusted_confidence
        notes = list(candidate.validation_notes)
        
        # Statistical outlier check
        outlier_penalty = _check_statistical_outlier(candidate, candidates)
        if outlier_penalty > 0:
            adjusted_conf -= outlier_penalty
            notes.append(f"outlier_penalty: -{outlier_penalty:.2f}")
        
        # Positional consistency check
        position_penalty = _check_positional_consistency(candidate, candidates)
        if position_penalty > 0:
            adjusted_conf -= position_penalty
            notes.append(f"position_penalty: -{position_penalty:.2f}")
        
        # Cross-page stability check
        page_penalty = _check_cross_page_stability(candidate, candidates)
        if page_penalty > 0:
            adjusted_conf -= page_penalty
            notes.append(f"page_penalty: -{page_penalty:.2f}")
        
        # Confidence calibration
        calibration = _calibrate_confidence(candidate, candidates)
        adjusted_conf += calibration
        if calibration != 0:
            notes.append(f"calibration: {calibration:+.2f}")
        
        # Clamp confidence
        adjusted_conf = max(0.1, min(0.95, adjusted_conf))
        
        # SOFT VALIDATION: Don't hard-reject based on confidence alone
        # Let the selection module handle final gating
        # Only mark invalid for truly catastrophic format failures
        is_valid = candidate.is_valid  # Preserve original validity, don't add confidence gate
        
        if not is_valid and candidate.is_valid:
            notes.append("rejected: confidence_too_low")
            stats.add_rejection("low_confidence")
        
        result.append(ValidatedCandidate(
            candidate_id=candidate.candidate_id,
            candidate_type=candidate.candidate_type,
            value=candidate.value,
            raw_text=candidate.raw_text,
            bounding_box=candidate.bounding_box,
            confidence=candidate.confidence,
            pattern_name=candidate.pattern_name,
            page=candidate.page,
            context=candidate.context,
            metadata=candidate.metadata,
            score=candidate.score,
            score_breakdown=candidate.score_breakdown,
            rank=candidate.rank,
            is_valid=is_valid,
            validation_notes=notes,
            adjusted_confidence=adjusted_conf
        ))
    
    return result


def _check_format_validity(candidate: ScoredCandidate) -> tuple[bool, str]:
    """
    Check format validity based on candidate type.
    
    Args:
        candidate: Candidate to check
        
    Returns:
        (is_valid, reason) tuple
    """
    value = candidate.value
    ctype = candidate.candidate_type
    
    if ctype == CandidateType.DATE:
        return _validate_date_format(value)
    elif ctype == CandidateType.AMOUNT:
        return _validate_amount_format(value)
    elif ctype == CandidateType.PERCENTAGE:
        return _validate_percentage_format(value)
    elif ctype == CandidateType.QUANTITY:
        return _validate_quantity_format(value)
    elif ctype == CandidateType.IDENTIFIER:
        return _validate_identifier_format(value)
    
    return True, ""


def _validate_date_format(value: str) -> tuple[bool, str]:
    """Validate date format and year range."""
    # Check for valid year
    year_match = re.search(r'\b(19|20)\d{2}\b', value)
    if year_match:
        year = int(year_match.group())
        if year < 1990 or year > 2100:
            return False, f"year_out_of_range: {year}"
    else:
        # Might be a partial date - allow for now
        pass
    
    # Must have some numeric content
    if not any(c.isdigit() for c in value):
        return False, "no_numeric_content"
    
    return True, ""


def _validate_amount_format(value: str) -> tuple[bool, str]:
    """Validate amount format."""
    # Extract numeric value
    cleaned = re.sub(r'[^\d.\-]', '', value)
    
    if not cleaned:
        return False, "no_numeric_value"
    
    try:
        num = float(cleaned)
        if num < 0:
            return False, "negative_amount"
        # Check for too many decimal places
        if '.' in cleaned:
            decimal_places = len(cleaned.split('.')[1])
            if decimal_places > 2:
                return False, f"too_many_decimals: {decimal_places}"
    except ValueError:
        return False, "invalid_numeric"
    
    return True, ""


def _validate_percentage_format(value: str) -> tuple[bool, str]:
    """Validate percentage format."""
    # Extract numeric value
    cleaned = re.sub(r'[^\d.]', '', value)
    
    if not cleaned:
        return False, "no_numeric_value"
    
    try:
        num = float(cleaned)
        if num < 0 or num > 100:
            return False, f"percentage_out_of_range: {num}"
    except ValueError:
        return False, "invalid_numeric"
    
    return True, ""


def _validate_quantity_format(value: str) -> tuple[bool, str]:
    """Validate quantity format."""
    # Extract numeric value
    cleaned = re.sub(r'[^\d]', '', value)
    
    if not cleaned:
        return False, "no_numeric_value"
    
    try:
        num = int(cleaned)
        if num < 0:
            return False, "negative_quantity"
    except ValueError:
        return False, "invalid_integer"
    
    return True, ""


def _validate_identifier_format(value: str) -> tuple[bool, str]:
    """Validate identifier format."""
    # Must be alphanumeric only (with some punctuation)
    if not re.match(r'^[\w@.\-/#+:]+$', value):
        return False, "invalid_characters"
    
    # Minimum length
    if len(value) < 3:
        return False, "too_short"
    
    return True, ""


def _deduplicate_exact(
    candidates: List[ValidatedCandidate],
    stats: StageStats
) -> List[ValidatedCandidate]:
    """
    Remove exact value duplicates, keeping highest scored.
    
    Args:
        candidates: Candidates to deduplicate
        stats: Stats tracker
        
    Returns:
        Deduplicated list
    """
    # Group by (type, value)
    groups: Dict[tuple, List[ValidatedCandidate]] = {}
    
    for c in candidates:
        key = (c.candidate_type.value, c.value)
        if key not in groups:
            groups[key] = []
        groups[key].append(c)
    
    result = []
    
    for key, group in groups.items():
        if len(group) == 1:
            result.append(group[0])
        else:
            # Keep highest scored
            best = max(group, key=lambda x: x.score)
            result.append(best)
            
            # Mark others as duplicates
            for c in group:
                if c.candidate_id != best.candidate_id:
                    stats.add_rejection("duplicate")
    
    return result


def _check_arithmetic_consistency(
    candidates: List[ValidatedCandidate],
    logger: PipelineLogger
) -> List[ValidatedCandidate]:
    """
    Check arithmetic consistency for amounts.
    
    Looks for subtotal + tax = total patterns.
    Boosts consistent triplets.
    
    Args:
        candidates: Candidates to check
        logger: Pipeline logger
        
    Returns:
        Candidates with consistency adjustments
    """
    # Get valid amounts
    amounts = [
        c for c in candidates
        if c.candidate_type == CandidateType.AMOUNT and c.is_valid
    ]
    
    if len(amounts) < 3:
        return candidates
    
    # Extract numeric values
    def get_numeric(value: str) -> Optional[float]:
        cleaned = re.sub(r'[^\d.]', '', value)
        try:
            return float(cleaned)
        except ValueError:
            return None
    
    amount_values = [(c, get_numeric(c.value)) for c in amounts]
    amount_values = [(c, v) for c, v in amount_values if v is not None]
    
    # Look for a + b = c patterns
    consistent_ids = set()
    tolerance = 0.01  # 1% tolerance
    
    for i, (c1, v1) in enumerate(amount_values):
        for j, (c2, v2) in enumerate(amount_values):
            if j <= i:
                continue
            for k, (c3, v3) in enumerate(amount_values):
                if k <= j:
                    continue
                
                # Check all sum patterns
                if abs(v1 + v2 - v3) <= tolerance * v3:
                    consistent_ids.add(c1.candidate_id)
                    consistent_ids.add(c2.candidate_id)
                    consistent_ids.add(c3.candidate_id)
                    logger.trace_decision(
                        "validation",
                        "arithmetic_consistency",
                        "found",
                        {"pattern": f"{v1} + {v2} = {v3}"}
                    )
    
    # Boost consistent amounts
    result = []
    for c in candidates:
        if c.candidate_id in consistent_ids:
            result.append(ValidatedCandidate(
                candidate_id=c.candidate_id,
                candidate_type=c.candidate_type,
                value=c.value,
                raw_text=c.raw_text,
                bounding_box=c.bounding_box,
                confidence=c.confidence,
                pattern_name=c.pattern_name,
                page=c.page,
                context=c.context,
                metadata=c.metadata,
                score=c.score,
                score_breakdown=c.score_breakdown,
                rank=c.rank,
                is_valid=c.is_valid,
                validation_notes=c.validation_notes + ["arithmetic_consistent"],
                adjusted_confidence=min(0.95, c.adjusted_confidence + 0.05)
            ))
        else:
            result.append(c)
    
    return result


def _check_statistical_outlier(
    candidate: ValidatedCandidate,
    all_candidates: List[ValidatedCandidate]
) -> float:
    """
    Check if candidate is a statistical outlier.
    
    Uses Z-score based on value length/magnitude.
    
    Args:
        candidate: Candidate to check
        all_candidates: All candidates for context
        
    Returns:
        Penalty amount (0 if not outlier)
    """
    same_type = [
        c for c in all_candidates
        if c.candidate_type == candidate.candidate_type and c.is_valid
    ]
    
    if len(same_type) < 3:
        return 0.0
    
    # Compare by value length
    lengths = [len(c.value) for c in same_type]
    candidate_len = len(candidate.value)
    
    mean_len = sum(lengths) / len(lengths)
    if len(lengths) > 1:
        std_len = math.sqrt(sum((l - mean_len) ** 2 for l in lengths) / (len(lengths) - 1))
    else:
        std_len = 0
    
    if std_len > 0:
        z_score = abs(candidate_len - mean_len) / std_len
        if z_score > 2.0:
            return 0.1  # Penalty for outlier
    
    return 0.0


def _check_positional_consistency(
    candidate: ValidatedCandidate,
    all_candidates: List[ValidatedCandidate]
) -> float:
    """
    Check positional consistency.
    
    Prefers candidates near median y-position for their type.
    
    Args:
        candidate: Candidate to check
        all_candidates: All candidates for context
        
    Returns:
        Penalty amount (0 if consistent)
    """
    same_type = [
        c for c in all_candidates
        if c.candidate_type == candidate.candidate_type
        and c.page == candidate.page
        and c.is_valid
    ]
    
    if len(same_type) < 2:
        return 0.0
    
    # Calculate median y position
    y_positions = sorted(c.bounding_box.center_y for c in same_type)
    median_y = y_positions[len(y_positions) // 2]
    
    # Check deviation
    candidate_y = candidate.bounding_box.center_y
    max_height = max(c.bounding_box.y2 for c in same_type)
    
    if max_height > 0:
        deviation = abs(candidate_y - median_y) / max_height
        if deviation > 0.7:  # More than 70% from median
            return 0.05
    
    return 0.0


def _check_cross_page_stability(
    candidate: ValidatedCandidate,
    all_candidates: List[ValidatedCandidate]
) -> float:
    """
    Check cross-page stability.
    
    Penalizes candidates that only appear on later pages.
    
    Args:
        candidate: Candidate to check
        all_candidates: All candidates for context
        
    Returns:
        Penalty amount (0 if stable)
    """
    same_type = [
        c for c in all_candidates
        if c.candidate_type == candidate.candidate_type and c.is_valid
    ]
    
    if len(same_type) < 2:
        return 0.0
    
    # Get page distribution
    pages = [c.page for c in same_type]
    min_page = min(pages)
    
    # Penalize if this candidate is only on later pages
    if candidate.page > min_page and sum(1 for p in pages if p == min_page) >= 2:
        return 0.03
    
    return 0.0


def _calibrate_confidence(
    candidate: ValidatedCandidate,
    all_candidates: List[ValidatedCandidate]
) -> float:
    """
    Calibrate confidence based on evidence.
    
    Increases confidence when multiple constraints agree.
    Decreases when many similar scores exist (ambiguity).
    
    Args:
        candidate: Candidate to calibrate
        all_candidates: All candidates for context
        
    Returns:
        Calibration adjustment
    """
    same_type = [
        c for c in all_candidates
        if c.candidate_type == candidate.candidate_type and c.is_valid
    ]
    
    if len(same_type) < 2:
        return 0.0
    
    # Check for score bunching (ambiguity)
    scores = [c.score for c in same_type]
    score_range = max(scores) - min(scores)
    
    if score_range < 0.1 and len(same_type) > 3:
        # Many candidates with similar scores - increase uncertainty
        return -0.03
    
    # Check if this is clearly the best
    if candidate.rank == 1:
        second_best = min(c.score for c in same_type if c.candidate_id != candidate.candidate_id)
        margin = candidate.score - second_best
        if margin > 0.15:
            return 0.05  # Clear winner boost
    
    return 0.0


def get_valid_candidates(
    validated: List[ValidatedCandidate]
) -> List[ValidatedCandidate]:
    """
    Filter to only valid candidates.
    
    Args:
        validated: All validated candidates
        
    Returns:
        Only valid candidates
    """
    return [c for c in validated if c.is_valid]


def get_rejected_candidates(
    validated: List[ValidatedCandidate]
) -> List[ValidatedCandidate]:
    """
    Get rejected candidates with reasons.
    
    Args:
        validated: All validated candidates
        
    Returns:
        Rejected candidates
    """
    return [c for c in validated if not c.is_valid]
