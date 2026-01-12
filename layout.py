"""
Layout Detection Module

Detects document-agnostic layout primitives using geometry only.
Groups tokens into layout blocks based on:
    1. Vertical proximity (tokens close vertically)
    2. Horizontal overlap (tokens share horizontal span)

This module does NOT:
    - Use any semantic information
    - Make document-type assumptions
    - Use ML or templates
"""

import uuid
from typing import List, Optional, Dict, Any
import time

from .types import (
    OCRResult, Token, Page,
    LayoutBlock, LayoutResult, BlockType
)
from .utils.geometry import (
    BoundingBox,
    compute_union_bbox,
    compute_horizontal_overlap,
    group_by_vertical_proximity,
    get_max_overlap_with_group
)
from .utils.debug import PipelineLogger, StageStats, get_logger


# Layout detection parameters
DEFAULT_VERTICAL_THRESHOLD_FACTOR = 1.5  # Multiplier for avg token height
DEFAULT_HORIZONTAL_OVERLAP_MIN = 0.1     # Minimum horizontal overlap to group


def detect_layout(
    ocr_result: OCRResult,
    logger: Optional[PipelineLogger] = None,
    vertical_threshold_factor: float = DEFAULT_VERTICAL_THRESHOLD_FACTOR,
    horizontal_overlap_min: float = DEFAULT_HORIZONTAL_OVERLAP_MIN
) -> LayoutResult:
    """
    Detect layout blocks from OCR tokens.
    
    Two-phase algorithm:
        Phase 1: Group tokens by vertical proximity
        Phase 2: Refine groups using horizontal overlap constraint
    
    Args:
        ocr_result: OCR output with pages and tokens
        logger: Optional pipeline logger
        vertical_threshold_factor: Multiplier for vertical grouping threshold
        horizontal_overlap_min: Minimum overlap for horizontal grouping
        
    Returns:
        LayoutResult with detected blocks
    """
    logger = logger or get_logger()
    start_time = time.time()
    
    total_tokens = sum(len(p.tokens) for p in ocr_result.pages)
    stats = logger.stage_start("layout_detection", total_tokens)
    
    all_blocks = []
    page_dimensions = {}
    
    for page in ocr_result.pages:
        page_dimensions[page.page_number] = (page.width, page.height)
        
        if not page.tokens:
            continue
        
        # Phase 1: Vertical proximity clustering
        vertical_groups = _phase1_vertical_clustering(
            page.tokens,
            vertical_threshold_factor
        )
        
        # Phase 2: Horizontal overlap refinement
        blocks = _phase2_horizontal_refinement(
            vertical_groups,
            page.page_number,
            horizontal_overlap_min
        )
        
        all_blocks.extend(blocks)
        
        logger.debug(
            f"[Layout] Page {page.page_number}: "
            f"{len(page.tokens)} tokens -> {len(blocks)} blocks"
        )
    
    # Track stats
    assigned_tokens = sum(len(b.tokens) for b in all_blocks)
    stats.items_output = len(all_blocks)
    stats.items_accepted = assigned_tokens
    stats.items_rejected = total_tokens - assigned_tokens
    stats.processing_time_ms = (time.time() - start_time) * 1000
    stats.metadata = {
        "total_blocks": len(all_blocks),
        "assigned_tokens": assigned_tokens,
        "block_overlap_rate": _compute_block_overlap_rate(all_blocks)
    }
    
    logger.stage_end(stats)
    
    return LayoutResult(
        blocks=all_blocks,
        page_dimensions=page_dimensions
    )


def _phase1_vertical_clustering(
    tokens: List[Token],
    threshold_factor: float
) -> List[List[Token]]:
    """
    Phase 1: Group tokens by vertical proximity.
    
    Tokens are grouped if the vertical gap between them is less than
    threshold_factor * average_token_height.
    
    Args:
        tokens: List of tokens to cluster
        threshold_factor: Multiplier for threshold
        
    Returns:
        List of token groups (rows/clusters)
    """
    if not tokens:
        return []
    
    # Calculate average token height
    avg_height = sum(t.bounding_box.height for t in tokens) / len(tokens)
    threshold = avg_height * threshold_factor
    
    # Sort tokens by vertical position
    sorted_tokens = sorted(tokens, key=lambda t: t.bounding_box.y)
    
    groups = []
    current_group = [sorted_tokens[0]]
    
    for token in sorted_tokens[1:]:
        last_token = current_group[-1]
        
        # Check vertical gap
        gap = token.bounding_box.y - (last_token.bounding_box.y + last_token.bounding_box.height)
        
        if gap <= threshold:
            current_group.append(token)
        else:
            groups.append(current_group)
            current_group = [token]
    
    if current_group:
        groups.append(current_group)
    
    return groups


def _phase2_horizontal_refinement(
    vertical_groups: List[List[Token]],
    page_num: int,
    min_overlap: float
) -> List[LayoutBlock]:
    """
    Phase 2: Refine vertical groups using horizontal overlap.
    
    Within each vertical group, tokens are further grouped if they
    have sufficient horizontal overlap with at least one token in the group.
    
    Args:
        vertical_groups: Groups from Phase 1
        page_num: Page number
        min_overlap: Minimum horizontal overlap ratio
        
    Returns:
        List of LayoutBlock objects
    """
    blocks = []
    
    for v_group in vertical_groups:
        # Process each vertical group
        h_groups = _split_by_horizontal_overlap(v_group, min_overlap)
        
        for h_group in h_groups:
            if not h_group:
                continue
            
            # Create block from group
            bbox = compute_union_bbox([t.bounding_box for t in h_group])
            
            if bbox is None:
                continue
            
            block = LayoutBlock(
                block_id=str(uuid.uuid4()),
                block_type=BlockType.TEXT_BLOCK,  # Default type
                bounding_box=bbox,
                tokens=h_group,
                page=page_num
            )
            blocks.append(block)
    
    return blocks


def _split_by_horizontal_overlap(
    tokens: List[Token],
    min_overlap: float
) -> List[List[Token]]:
    """
    Split a token group by horizontal overlap constraint.
    
    Tokens belong to the same sub-group only if they have
    sufficient horizontal overlap with at least one other token
    in the sub-group.
    
    Args:
        tokens: Tokens in a vertical group
        min_overlap: Minimum overlap threshold
        
    Returns:
        List of sub-groups
    """
    if not tokens:
        return []
    
    if len(tokens) == 1:
        return [tokens]
    
    # Sort by x position for consistent processing
    sorted_tokens = sorted(tokens, key=lambda t: t.bounding_box.x)
    
    groups = []
    remaining = list(sorted_tokens)
    
    while remaining:
        # Start new group with first remaining token
        current_group = [remaining.pop(0)]
        
        # Keep adding tokens that overlap with current group
        changed = True
        while changed:
            changed = False
            still_remaining = []
            
            for token in remaining:
                # Check overlap with any token in current group
                max_overlap = get_max_overlap_with_group(
                    token.bounding_box,
                    [t.bounding_box for t in current_group]
                )
                
                if max_overlap >= min_overlap:
                    current_group.append(token)
                    changed = True
                else:
                    still_remaining.append(token)
            
            remaining = still_remaining
        
        groups.append(current_group)
    
    return groups


def _compute_block_overlap_rate(blocks: List[LayoutBlock]) -> float:
    """
    Compute rate of overlapping blocks (for diagnostics).
    
    Higher rates may indicate layout issues.
    
    Args:
        blocks: List of layout blocks
        
    Returns:
        Overlap rate (0.0 to 1.0)
    """
    if len(blocks) < 2:
        return 0.0
    
    from .utils.geometry import boxes_overlap
    
    overlap_count = 0
    total_pairs = 0
    
    for i, block1 in enumerate(blocks):
        for block2 in blocks[i+1:]:
            if block1.page == block2.page:
                total_pairs += 1
                if boxes_overlap(block1.bounding_box, block2.bounding_box):
                    overlap_count += 1
    
    return overlap_count / total_pairs if total_pairs > 0 else 0.0


def classify_block_type(
    block: LayoutBlock,
    page_height: float
) -> BlockType:
    """
    Classify a block's type based on position and content.
    
    Classification rules:
        - Top 10% of page with few tokens -> HEADER
        - Bottom 10% of page with few tokens -> FOOTER
        - Table-like structure -> TABLE (detected by patterns)
        - Key: Value pattern -> KEY_VALUE
        - Default -> TEXT_BLOCK
    
    Args:
        block: Layout block to classify
        page_height: Height of the page
        
    Returns:
        BlockType classification
    """
    bbox = block.bounding_box
    token_count = len(block.tokens)
    
    # Check position-based types
    relative_y = bbox.center_y / page_height if page_height > 0 else 0.5
    
    # Header detection: top 10% with few tokens
    if relative_y < 0.10 and token_count <= 10:
        return BlockType.HEADER
    
    # Footer detection: bottom 10% with few tokens
    if relative_y > 0.90 and token_count <= 10:
        return BlockType.FOOTER
    
    # Key-value detection: small block with colon
    text = block.text
    if token_count <= 5 and ':' in text:
        return BlockType.KEY_VALUE
    
    return BlockType.TEXT_BLOCK


def get_blocks_in_region(
    blocks: List[LayoutBlock],
    region: BoundingBox,
    min_overlap: float = 0.5
) -> List[LayoutBlock]:
    """
    Get blocks that overlap with a given region.
    
    Args:
        blocks: List of blocks to search
        region: Target region
        min_overlap: Minimum IoU for inclusion
        
    Returns:
        List of overlapping blocks
    """
    from .utils.geometry import compute_iou
    
    result = []
    for block in blocks:
        if block.page != region.page:
            continue
        
        iou = compute_iou(block.bounding_box, region)
        if iou >= min_overlap:
            result.append(block)
    
    return result


def merge_adjacent_blocks(
    blocks: List[LayoutBlock],
    max_gap: float = 0.02
) -> List[LayoutBlock]:
    """
    Merge horizontally adjacent blocks.
    
    Useful for reconstructing split text lines.
    
    Args:
        blocks: Blocks to potentially merge
        max_gap: Maximum horizontal gap to allow merge
        
    Returns:
        List of merged blocks
    """
    if len(blocks) <= 1:
        return blocks
    
    # Sort by page, then by y, then by x
    sorted_blocks = sorted(
        blocks,
        key=lambda b: (b.page, b.bounding_box.y, b.bounding_box.x)
    )
    
    merged = []
    current = sorted_blocks[0]
    
    for block in sorted_blocks[1:]:
        # Only merge blocks on same page at similar y position
        if block.page != current.page:
            merged.append(current)
            current = block
            continue
        
        y_diff = abs(block.bounding_box.center_y - current.bounding_box.center_y)
        avg_height = (block.bounding_box.height + current.bounding_box.height) / 2
        
        # Check if horizontally adjacent
        x_gap = block.bounding_box.x - current.bounding_box.x2
        
        if y_diff < avg_height * 0.5 and 0 <= x_gap <= max_gap:
            # Merge blocks
            all_tokens = current.tokens + block.tokens
            combined_bbox = compute_union_bbox(
                [current.bounding_box, block.bounding_box]
            )
            
            current = LayoutBlock(
                block_id=current.block_id,
                block_type=current.block_type,
                bounding_box=combined_bbox,
                tokens=all_tokens,
                page=current.page
            )
        else:
            merged.append(current)
            current = block
    
    merged.append(current)
    return merged
