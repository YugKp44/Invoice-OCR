"""
Geometry Utilities for OCR Pipeline

Provides bounding box operations, spatial calculations, and
geometric helper functions used across all pipeline stages.

All coordinates are normalized (0.0-1.0 relative to page dimensions)
unless explicitly stated otherwise.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any
import math


@dataclass
class BoundingBox:
    """
    Represents a bounding box with coordinates.
    
    Coordinates can be absolute (pixels) or normalized (0-1).
    Use the methods to convert between representations.
    
    Attributes:
        x: Left edge
        y: Top edge
        width: Box width
        height: Box height
        page: Page number (1-indexed)
    """
    x: float
    y: float
    width: float
    height: float
    page: int = 1
    
    @property
    def x2(self) -> float:
        """Right edge of bounding box."""
        return self.x + self.width
    
    @property
    def y2(self) -> float:
        """Bottom edge of bounding box."""
        return self.y + self.height
    
    @property
    def center_x(self) -> float:
        """Horizontal center."""
        return self.x + self.width / 2
    
    @property
    def center_y(self) -> float:
        """Vertical center."""
        return self.y + self.height / 2
    
    @property
    def area(self) -> float:
        """Area of the bounding box."""
        return self.width * self.height
    
    def normalize(self, page_width: float, page_height: float) -> 'BoundingBox':
        """
        Convert absolute coordinates to normalized (0-1).
        
        Args:
            page_width: Page width in pixels
            page_height: Page height in pixels
            
        Returns:
            New BoundingBox with normalized coordinates
        """
        return BoundingBox(
            x=self.x / page_width,
            y=self.y / page_height,
            width=self.width / page_width,
            height=self.height / page_height,
            page=self.page
        )
    
    def to_absolute(self, page_width: float, page_height: float) -> 'BoundingBox':
        """
        Convert normalized coordinates to absolute pixels.
        
        Args:
            page_width: Page width in pixels
            page_height: Page height in pixels
            
        Returns:
            New BoundingBox with absolute coordinates
        """
        return BoundingBox(
            x=self.x * page_width,
            y=self.y * page_height,
            width=self.width * page_width,
            height=self.height * page_height,
            page=self.page
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "page": self.page
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'BoundingBox':
        """Create BoundingBox from dictionary."""
        return cls(
            x=data.get("x", 0),
            y=data.get("y", 0),
            width=data.get("width", 0),
            height=data.get("height", 0),
            page=data.get("page", 1)
        )
    
    def __repr__(self) -> str:
        return f"BoundingBox(x={self.x:.3f}, y={self.y:.3f}, w={self.width:.3f}, h={self.height:.3f}, p={self.page})"


def compute_union_bbox(boxes: List[BoundingBox]) -> Optional[BoundingBox]:
    """
    Compute the union (bounding rectangle) of multiple bounding boxes.
    
    Args:
        boxes: List of bounding boxes to union
        
    Returns:
        Union bounding box, or None if list is empty
    """
    if not boxes:
        return None
    
    # All boxes must be on same page
    page = boxes[0].page
    
    x_min = min(b.x for b in boxes)
    y_min = min(b.y for b in boxes)
    x_max = max(b.x2 for b in boxes)
    y_max = max(b.y2 for b in boxes)
    
    return BoundingBox(
        x=x_min,
        y=y_min,
        width=x_max - x_min,
        height=y_max - y_min,
        page=page
    )


def compute_horizontal_overlap(box1: BoundingBox, box2: BoundingBox) -> float:
    """
    Compute horizontal overlap ratio between two bounding boxes.
    
    Used for layout detection to determine if tokens are horizontally aligned.
    
    Args:
        box1: First bounding box
        box2: Second bounding box
        
    Returns:
        Overlap ratio (0.0 to 1.0) relative to smaller box width
    """
    # Calculate overlap in x-axis
    x_overlap_start = max(box1.x, box2.x)
    x_overlap_end = min(box1.x2, box2.x2)
    
    if x_overlap_end <= x_overlap_start:
        return 0.0
    
    overlap_width = x_overlap_end - x_overlap_start
    min_width = min(box1.width, box2.width)
    
    if min_width <= 0:
        return 0.0
    
    return overlap_width / min_width


def compute_vertical_overlap(box1: BoundingBox, box2: BoundingBox) -> float:
    """
    Compute vertical overlap ratio between two bounding boxes.
    
    Args:
        box1: First bounding box
        box2: Second bounding box
        
    Returns:
        Overlap ratio (0.0 to 1.0) relative to smaller box height
    """
    y_overlap_start = max(box1.y, box2.y)
    y_overlap_end = min(box1.y2, box2.y2)
    
    if y_overlap_end <= y_overlap_start:
        return 0.0
    
    overlap_height = y_overlap_end - y_overlap_start
    min_height = min(box1.height, box2.height)
    
    if min_height <= 0:
        return 0.0
    
    return overlap_height / min_height


def compute_distance(box1: BoundingBox, box2: BoundingBox) -> float:
    """
    Compute Euclidean distance between centers of two bounding boxes.
    
    Args:
        box1: First bounding box
        box2: Second bounding box
        
    Returns:
        Distance between centers
    """
    dx = box1.center_x - box2.center_x
    dy = box1.center_y - box2.center_y
    return math.sqrt(dx * dx + dy * dy)


def compute_edge_distance(box1: BoundingBox, box2: BoundingBox) -> float:
    """
    Compute minimum distance between edges of two bounding boxes.
    
    Returns 0 if boxes overlap.
    
    Args:
        box1: First bounding box
        box2: Second bounding box
        
    Returns:
        Minimum edge distance (0 if overlapping)
    """
    # Calculate gap in each direction
    dx = max(0, max(box1.x - box2.x2, box2.x - box1.x2))
    dy = max(0, max(box1.y - box2.y2, box2.y - box1.y2))
    
    return math.sqrt(dx * dx + dy * dy)


def get_vertical_zone(bbox: BoundingBox, page_height: float = 1.0) -> str:
    """
    Determine vertical zone of a bounding box on the page.
    
    Zones:
        - 'top': y < 25% of page
        - 'middle': 25% <= y <= 75% of page  
        - 'bottom': y > 75% of page
    
    Args:
        bbox: Bounding box to classify
        page_height: Page height (1.0 for normalized coordinates)
        
    Returns:
        Zone string: 'top', 'middle', or 'bottom'
    """
    relative_y = bbox.center_y / page_height
    
    if relative_y < 0.25:
        return "top"
    elif relative_y > 0.75:
        return "bottom"
    else:
        return "middle"


def get_horizontal_zone(bbox: BoundingBox, page_width: float = 1.0) -> str:
    """
    Determine horizontal zone of a bounding box on the page.
    
    Zones:
        - 'left': x < 35% of page
        - 'center': 35% <= x <= 65% of page
        - 'right': x > 65% of page
    
    Args:
        bbox: Bounding box to classify
        page_width: Page width (1.0 for normalized coordinates)
        
    Returns:
        Zone string: 'left', 'center', or 'right'
    """
    relative_x = bbox.center_x / page_width
    
    if relative_x < 0.35:
        return "left"
    elif relative_x > 0.65:
        return "right"
    else:
        return "center"


def is_spatially_near(
    box1: BoundingBox,
    box2: BoundingBox,
    threshold: float = 0.1,
    use_relative: bool = True
) -> bool:
    """
    Check if two bounding boxes are spatially near each other.
    
    Args:
        box1: First bounding box
        box2: Second bounding box
        threshold: Maximum distance (relative or absolute)
        use_relative: If True, threshold is relative to page size
        
    Returns:
        True if boxes are within threshold distance
    """
    if box1.page != box2.page:
        return False
    
    distance = compute_distance(box1, box2)
    return distance <= threshold


def boxes_overlap(box1: BoundingBox, box2: BoundingBox) -> bool:
    """
    Check if two bounding boxes overlap.
    
    Args:
        box1: First bounding box
        box2: Second bounding box
        
    Returns:
        True if boxes overlap
    """
    if box1.page != box2.page:
        return False
    
    # Check for no overlap conditions
    if box1.x2 <= box2.x or box2.x2 <= box1.x:
        return False
    if box1.y2 <= box2.y or box2.y2 <= box1.y:
        return False
    
    return True


def compute_iou(box1: BoundingBox, box2: BoundingBox) -> float:
    """
    Compute Intersection over Union (IoU) of two bounding boxes.
    
    Args:
        box1: First bounding box
        box2: Second bounding box
        
    Returns:
        IoU value (0.0 to 1.0)
    """
    if box1.page != box2.page:
        return 0.0
    
    # Calculate intersection
    x_left = max(box1.x, box2.x)
    y_top = max(box1.y, box2.y)
    x_right = min(box1.x2, box2.x2)
    y_bottom = min(box1.y2, box2.y2)
    
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    union_area = box1.area + box2.area - intersection_area
    
    if union_area <= 0:
        return 0.0
    
    return intersection_area / union_area


def group_by_vertical_proximity(
    boxes: List[BoundingBox],
    threshold_factor: float = 1.5
) -> List[List[BoundingBox]]:
    """
    Group bounding boxes by vertical proximity.
    
    Used for layout detection to find text lines/blocks.
    
    Args:
        boxes: List of bounding boxes to group
        threshold_factor: Multiplier for average height to determine grouping
        
    Returns:
        List of groups, each group being a list of nearby boxes
    """
    if not boxes:
        return []
    
    # Calculate average height
    avg_height = sum(b.height for b in boxes) / len(boxes)
    threshold = avg_height * threshold_factor
    
    # Sort by vertical position
    sorted_boxes = sorted(boxes, key=lambda b: b.y)
    
    groups = []
    current_group = [sorted_boxes[0]]
    
    for box in sorted_boxes[1:]:
        last_box = current_group[-1]
        vertical_gap = box.y - last_box.y2
        
        if vertical_gap <= threshold:
            current_group.append(box)
        else:
            groups.append(current_group)
            current_group = [box]
    
    if current_group:
        groups.append(current_group)
    
    return groups


def get_max_overlap_with_group(
    box: BoundingBox,
    group: List[BoundingBox]
) -> float:
    """
    Get maximum horizontal overlap between a box and any box in a group.
    
    Args:
        box: Box to check
        group: List of boxes to compare against
        
    Returns:
        Maximum overlap ratio found
    """
    if not group:
        return 0.0
    
    return max(compute_horizontal_overlap(box, g) for g in group)
