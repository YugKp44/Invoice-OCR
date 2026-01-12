"""
Sections Module - Document Section Detection

Detects high-level document sections:
    - Header area (top portion with document identifiers)
    - Party information areas (seller/buyer blocks)
    - Line items / table area
    - Totals area
    - Footer area

Uses geometric analysis and block clustering - NO semantic assumptions.
"""

import uuid
from typing import List, Optional, Dict, Any
import time

from .types import (
    LayoutResult, LayoutBlock, Section, SectionResult, BlockType
)
from .utils.geometry import (
    BoundingBox,
    compute_union_bbox,
    get_vertical_zone,
    get_horizontal_zone
)
from .utils.debug import PipelineLogger, StageStats, get_logger


# Section type constants
SECTION_HEADER = "HEADER"
SECTION_PARTY_INFO = "PARTY_INFO"
SECTION_LINE_ITEMS = "LINE_ITEMS"
SECTION_TOTALS = "TOTALS"
SECTION_FOOTER = "FOOTER"
SECTION_BODY = "BODY"


def detect_sections(
    layout: LayoutResult,
    tokens: List = None,  # For compatibility, not currently used
    logger: Optional[PipelineLogger] = None
) -> SectionResult:
    """
    Detect document sections from layout blocks.
    
    Uses geometric heuristics to identify major document regions:
        1. Header: Top ~15% of first page
        2. Party Info: Left/right sides of upper portion
        3. Line Items: Central area with table-like structures
        4. Totals: Right-aligned lower blocks
        5. Footer: Bottom ~10% of pages
    
    Args:
        layout: Layout detection result with blocks
        tokens: Optional token list (for compatibility)
        logger: Optional pipeline logger
        
    Returns:
        SectionResult with detected sections
    """
    logger = logger or get_logger()
    start_time = time.time()
    
    stats = logger.stage_start("section_detection", len(layout.blocks))
    
    all_sections = []
    
    # Process each page
    pages = set(b.page for b in layout.blocks)
    
    for page_num in pages:
        page_blocks = layout.get_blocks_by_page(page_num)
        page_dims = layout.page_dimensions.get(page_num, (1.0, 1.0))
        page_height = page_dims[1]
        page_width = page_dims[0]
        
        # Detect sections for this page
        page_sections = _detect_page_sections(
            page_blocks,
            page_num,
            page_width,
            page_height
        )
        
        all_sections.extend(page_sections)
        
        logger.debug(
            f"[Sections] Page {page_num}: {len(page_sections)} sections detected"
        )
    
    # Track stats
    stats.items_output = len(all_sections)
    stats.items_accepted = len(all_sections)
    stats.processing_time_ms = (time.time() - start_time) * 1000
    
    logger.stage_end(stats)
    
    return SectionResult(sections=all_sections)


def _detect_page_sections(
    blocks: List[LayoutBlock],
    page_num: int,
    page_width: float,
    page_height: float
) -> List[Section]:
    """
    Detect sections for a single page.
    
    Args:
        blocks: Layout blocks on this page
        page_num: Page number
        page_width: Page width
        page_height: Page height
        
    Returns:
        List of detected sections
    """
    if not blocks:
        return []
    
    sections = []
    
    # Categorize blocks by position
    header_blocks = []
    footer_blocks = []
    left_blocks = []
    right_blocks = []
    center_blocks = []
    
    for block in blocks:
        bbox = block.bounding_box
        v_zone = get_vertical_zone(bbox, page_height)
        h_zone = get_horizontal_zone(bbox, page_width)
        
        # Header: top 15%
        if bbox.center_y < page_height * 0.15:
            header_blocks.append(block)
        # Footer: bottom 10%
        elif bbox.center_y > page_height * 0.90:
            footer_blocks.append(block)
        else:
            # Categorize by horizontal position
            if h_zone == "left":
                left_blocks.append(block)
            elif h_zone == "right":
                right_blocks.append(block)
            else:
                center_blocks.append(block)
    
    # Create header section
    if header_blocks:
        sections.append(_create_section(
            SECTION_HEADER,
            header_blocks,
            page_num
        ))
    
    # Create party info sections (left and right upper areas)
    upper_left = [b for b in left_blocks if b.bounding_box.center_y < page_height * 0.4]
    upper_right = [b for b in right_blocks if b.bounding_box.center_y < page_height * 0.4]
    
    if upper_left:
        sections.append(_create_section(
            SECTION_PARTY_INFO,
            upper_left,
            page_num
        ))
    
    if upper_right:
        sections.append(_create_section(
            SECTION_PARTY_INFO,
            upper_right,
            page_num
        ))
    
    # Create line items section (center area)
    if center_blocks:
        sections.append(_create_section(
            SECTION_LINE_ITEMS,
            center_blocks,
            page_num
        ))
    
    # Create totals section (lower right)
    lower_right = [b for b in right_blocks if b.bounding_box.center_y > page_height * 0.6]
    if lower_right:
        sections.append(_create_section(
            SECTION_TOTALS,
            lower_right,
            page_num
        ))
    
    # Create footer section
    if footer_blocks:
        sections.append(_create_section(
            SECTION_FOOTER,
            footer_blocks,
            page_num
        ))
    
    # Remaining blocks go to body
    assigned = set()
    for section in sections:
        for block in section.blocks:
            assigned.add(block.block_id)
    
    unassigned = [b for b in blocks if b.block_id not in assigned]
    if unassigned:
        sections.append(_create_section(
            SECTION_BODY,
            unassigned,
            page_num
        ))
    
    return sections


def _create_section(
    section_type: str,
    blocks: List[LayoutBlock],
    page_num: int
) -> Section:
    """
    Create a Section from a list of blocks.
    
    Args:
        section_type: Type of section
        blocks: Blocks in this section
        page_num: Page number
        
    Returns:
        Section object
    """
    bbox = compute_union_bbox([b.bounding_box for b in blocks])
    
    if bbox is None:
        # Fallback empty bbox
        bbox = BoundingBox(0, 0, 0, 0, page_num)
    
    return Section(
        section_type=section_type,
        bounding_box=bbox,
        blocks=blocks,
        page=page_num
    )


def get_section_text(section: Section) -> str:
    """
    Get concatenated text from a section.
    
    Args:
        section: Section object
        
    Returns:
        Concatenated text from all blocks
    """
    texts = []
    
    # Sort blocks by position
    sorted_blocks = sorted(
        section.blocks,
        key=lambda b: (b.bounding_box.y, b.bounding_box.x)
    )
    
    for block in sorted_blocks:
        texts.append(block.text)
    
    return "\n".join(texts)


def find_section_by_position(
    sections: List[Section],
    bbox: BoundingBox,
    page: int
) -> Optional[Section]:
    """
    Find the section containing a given position.
    
    Args:
        sections: List of sections to search
        bbox: Position to find
        page: Page number
        
    Returns:
        Section containing the position, or None
    """
    from .utils.geometry import boxes_overlap
    
    for section in sections:
        if section.page != page:
            continue
        
        if boxes_overlap(section.bounding_box, bbox):
            return section
    
    return None


def get_party_sections(sections: SectionResult) -> List[Section]:
    """
    Get all party information sections.
    
    Args:
        sections: Section detection result
        
    Returns:
        List of party info sections
    """
    return sections.get_sections_by_type(SECTION_PARTY_INFO)


def get_header_sections(sections: SectionResult) -> List[Section]:
    """
    Get all header sections.
    
    Args:
        sections: Section detection result
        
    Returns:
        List of header sections
    """
    return sections.get_sections_by_type(SECTION_HEADER)
