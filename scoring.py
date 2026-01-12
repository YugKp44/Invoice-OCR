"""
Scoring Module - Candidate Ranking

Ranks candidates using ADVISORY scores to help resolve ambiguity.
This module does NOT delete candidates - it only sorts/ranks them.

Scoring factors:
    1. Shape quality (type-intrinsic pattern quality)
    2. Local density (nearby candidates of same type)
    3. Pattern priority (more specific patterns score higher)
    4. OCR confidence (from original extraction)

The validation stage has final authority over field selection.
"""

import math
from typing import List, Optional, Dict, Any
from dataclasses import replace
import time

from .types import (
    Candidate, CandidateResult, CandidateType,
    ScoredCandidate
)
from .utils.geometry import compute_distance
from .utils.debug import PipelineLogger, StageStats, get_logger


# Scoring parameters
LOCAL_DENSITY_RADIUS = 0.1  # 10% of page dimension
DENSITY_PENALTY = 0.02      # Penalty per nearby same-type candidate


def score_candidates(
    candidates: CandidateResult,
    logger: Optional[PipelineLogger] = None
) -> List[ScoredCandidate]:
    """
    Score and rank all candidates.
    
    Process:
        1. Compute shape quality scores
        2. Apply local density adjustments
        3. Combine with pattern priority and OCR confidence
        4. Rank within each type
    
    Args:
        candidates: Candidate extraction result
        logger: Optional pipeline logger
        
    Returns:
        List of ScoredCandidate objects, sorted by score
    """
    logger = logger or get_logger()
    start_time = time.time()
    
    stats = logger.stage_start("scoring", len(candidates.candidates))
    
    scored = []
    
    for candidate in candidates.candidates:
        # Compute score components
        shape_score = _compute_shape_score(candidate)
        density_score = _compute_density_score(candidate, candidates.candidates)
        priority_score = _compute_priority_score(candidate)
        
        # Combine scores
        base_score = candidate.confidence
        adjustments = shape_score + density_score + priority_score
        
        final_score = base_score + adjustments
        
        # Clamp to valid range
        final_score = max(0.3, min(0.9, final_score))
        
        score_breakdown = {
            "base": base_score,
            "shape": shape_score,
            "density": density_score,
            "priority": priority_score
        }
        
        scored_candidate = ScoredCandidate(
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
            score=final_score,
            score_breakdown=score_breakdown,
            rank=0  # Set later
        )
        
        scored.append(scored_candidate)
    
    # Assign ranks within each type
    scored = _assign_ranks(scored)
    
    # Track stats
    stats.items_output = len(scored)
    stats.items_accepted = len(scored)
    stats.processing_time_ms = (time.time() - start_time) * 1000
    
    # Score distribution
    if scored:
        scores = [s.score for s in scored]
        stats.metadata["score_min"] = min(scores)
        stats.metadata["score_max"] = max(scores)
        stats.metadata["score_mean"] = sum(scores) / len(scores)
    
    logger.stage_end(stats)
    
    return scored


def _compute_shape_score(candidate: Candidate) -> float:
    """
    Compute shape quality score based on candidate type.
    
    Type-specific rules:
        - DATE: Longer dates get boost, separators get boost
        - AMOUNT: Decimals get boost, commas get boost, large values get boost
        - IDENTIFIER: Mixed alphanumeric gets boost, length>=10 gets boost
        - PERCENTAGE: % symbol gets boost
        - QUANTITY: Small integers (1-100) get boost
    
    Args:
        candidate: Candidate to score
        
    Returns:
        Shape adjustment (-0.1 to +0.15)
    """
    value = candidate.value
    ctype = candidate.candidate_type
    
    adjustment = 0.0
    
    if ctype == CandidateType.DATE:
        # Longer dates (with separators) are more reliable
        if len(value) >= 10:
            adjustment += 0.05
        if any(sep in value for sep in ['/', '-', '.']):
            adjustment += 0.03
        # Full month names are very reliable
        if any(month in value.lower() for month in ['january', 'february', 'march', 'april', 'may', 'june', 
                                                      'july', 'august', 'september', 'october', 'november', 'december']):
            adjustment += 0.05
    
    elif ctype == CandidateType.AMOUNT:
        # Decimal amounts are more precise
        if '.' in value:
            adjustment += 0.05
        # Comma-formatted are more reliable
        if ',' in value:
            adjustment += 0.03
        # Larger values (5+ digits) are likely real amounts
        digits = sum(1 for c in value if c.isdigit())
        if digits >= 5:
            adjustment += 0.02
        # Currency prefix is strong signal
        if any(curr in value for curr in ['Rs', '₹', '$', '€', 'INR', 'USD']):
            adjustment += 0.05
    
    elif ctype == CandidateType.IDENTIFIER:
        # Mixed alphanumeric is stronger
        has_alpha = any(c.isalpha() for c in value)
        has_digit = any(c.isdigit() for c in value)
        if has_alpha and has_digit:
            adjustment += 0.05
        # Longer identifiers are more specific
        if len(value) >= 10:
            adjustment += 0.03
        # Structured identifiers (GSTIN, PAN, etc.)
        if len(value) == 15 and value[:2].isdigit():  # GSTIN
            adjustment += 0.05
        elif len(value) == 10 and value[:5].isalpha():  # PAN
            adjustment += 0.05
    
    elif ctype == CandidateType.PERCENTAGE:
        # Explicit % symbol is reliable
        if '%' in value:
            adjustment += 0.05
        # Common tax rates get slight boost
        stripped = value.replace('%', '').strip()
        if stripped in ['5', '12', '18', '28', '5.0', '12.0', '18.0', '28.0']:
            adjustment += 0.02
    
    elif ctype == CandidateType.QUANTITY:
        # Small integers are more likely quantities
        try:
            num = int(''.join(c for c in value if c.isdigit()))
            if 1 <= num <= 100:
                adjustment += 0.03
            elif num > 1000:
                adjustment -= 0.02  # Very large might not be quantity
        except ValueError:
            pass
    
    return adjustment


def _compute_density_score(
    candidate: Candidate,
    all_candidates: List[Candidate]
) -> float:
    """
    Compute local density adjustment.
    
    Multiple candidates of the same type in the same area suggests
    ambiguity - apply small penalty.
    
    Args:
        candidate: Candidate being scored
        all_candidates: All candidates for context
        
    Returns:
        Density adjustment (typically negative)
    """
    same_type = [
        c for c in all_candidates
        if c.candidate_type == candidate.candidate_type
        and c.candidate_id != candidate.candidate_id
        and c.page == candidate.page
    ]
    
    nearby_count = 0
    for other in same_type:
        dist = compute_distance(candidate.bounding_box, other.bounding_box)
        if dist <= LOCAL_DENSITY_RADIUS:
            nearby_count += 1
    
    # Apply penalty for crowding
    return -nearby_count * DENSITY_PENALTY


def _compute_priority_score(candidate: Candidate) -> float:
    """
    Compute priority score from pattern metadata.
    
    More specific patterns have higher priority.
    
    Args:
        candidate: Candidate with pattern metadata
        
    Returns:
        Priority adjustment (0 to 0.05)
    """
    priority = candidate.metadata.get("priority", 5)
    
    # Normalize priority to 0-0.05 range
    # Assuming priority ranges from 1-15
    normalized = (priority - 1) / 14 * 0.05
    
    return normalized


def _assign_ranks(scored: List[ScoredCandidate]) -> List[ScoredCandidate]:
    """
    Assign ranks within each candidate type.
    
    Rank 1 = highest score for that type.
    
    Args:
        scored: List of scored candidates
        
    Returns:
        Candidates with ranks assigned
    """
    # Group by type
    by_type: Dict[CandidateType, List[ScoredCandidate]] = {}
    for s in scored:
        if s.candidate_type not in by_type:
            by_type[s.candidate_type] = []
        by_type[s.candidate_type].append(s)
    
    result = []
    
    for ctype, type_candidates in by_type.items():
        # Sort by score descending
        sorted_candidates = sorted(type_candidates, key=lambda x: -x.score)
        
        # Assign ranks
        for rank, cand in enumerate(sorted_candidates, 1):
            ranked = ScoredCandidate(
                candidate_id=cand.candidate_id,
                candidate_type=cand.candidate_type,
                value=cand.value,
                raw_text=cand.raw_text,
                bounding_box=cand.bounding_box,
                confidence=cand.confidence,
                pattern_name=cand.pattern_name,
                page=cand.page,
                context=cand.context,
                metadata=cand.metadata,
                score=cand.score,
                score_breakdown=cand.score_breakdown,
                rank=rank
            )
            result.append(ranked)
    
    return result


def get_top_candidates(
    scored: List[ScoredCandidate],
    candidate_type: CandidateType,
    top_n: int = 3
) -> List[ScoredCandidate]:
    """
    Get top N candidates of a specific type.
    
    Args:
        scored: All scored candidates
        candidate_type: Type to filter
        top_n: Number to return
        
    Returns:
        Top N candidates of specified type
    """
    type_candidates = [s for s in scored if s.candidate_type == candidate_type]
    sorted_candidates = sorted(type_candidates, key=lambda x: -x.score)
    return sorted_candidates[:top_n]


def get_score_statistics(
    scored: List[ScoredCandidate]
) -> Dict[str, Any]:
    """
    Get statistics about score distribution.
    
    Args:
        scored: Scored candidates
        
    Returns:
        Statistics dictionary
    """
    if not scored:
        return {"count": 0}
    
    scores = [s.score for s in scored]
    
    # By type
    by_type = {}
    for s in scored:
        type_name = s.candidate_type.value
        if type_name not in by_type:
            by_type[type_name] = []
        by_type[type_name].append(s.score)
    
    type_stats = {}
    for type_name, type_scores in by_type.items():
        type_stats[type_name] = {
            "count": len(type_scores),
            "min": min(type_scores),
            "max": max(type_scores),
            "mean": sum(type_scores) / len(type_scores)
        }
    
    return {
        "count": len(scores),
        "min": min(scores),
        "max": max(scores),
        "mean": sum(scores) / len(scores),
        "std": _std_dev(scores),
        "by_type": type_stats
    }


def _std_dev(values: List[float]) -> float:
    """Calculate standard deviation."""
    if len(values) < 2:
        return 0.0
    
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return math.sqrt(variance)
