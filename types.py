"""
Data Types for OCR Pipeline

Central definitions for all data structures used across pipeline stages.
Using dataclasses for clarity and immutability where appropriate.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from enum import Enum
from .utils.geometry import BoundingBox


class CandidateType(Enum):
    """Types of candidates that can be extracted."""
    DATE = "DATE"
    AMOUNT = "AMOUNT"
    IDENTIFIER = "IDENTIFIER"
    PERCENTAGE = "PERCENTAGE"
    QUANTITY = "QUANTITY"
    TEXT = "TEXT"
    UNKNOWN = "UNKNOWN"


class BlockType(Enum):
    """Types of layout blocks."""
    TEXT_BLOCK = "TEXT_BLOCK"
    TABLE = "TABLE"
    HEADER = "HEADER"
    FOOTER = "FOOTER"
    KEY_VALUE = "KEY_VALUE"


class PartyRole(Enum):
    """Party roles for semantic attribution."""
    SELLER = "SELLER"
    BUYER = "BUYER"
    UNKNOWN = "UNKNOWN"


class SemanticRole(Enum):
    """Semantic roles for fields."""
    INVOICE_NUMBER = "INVOICE_NUMBER"
    INVOICE_DATE = "INVOICE_DATE"
    DUE_DATE = "DUE_DATE"
    PO_NUMBER = "PO_NUMBER"
    
    SELLER_NAME = "SELLER_NAME"
    SELLER_ADDRESS = "SELLER_ADDRESS"
    SELLER_GSTIN = "SELLER_GSTIN"
    SELLER_PAN = "SELLER_PAN"
    SELLER_EMAIL = "SELLER_EMAIL"
    SELLER_PHONE = "SELLER_PHONE"
    
    BUYER_NAME = "BUYER_NAME"
    BUYER_ADDRESS = "BUYER_ADDRESS"
    BUYER_GSTIN = "BUYER_GSTIN"
    BUYER_PAN = "BUYER_PAN"
    BUYER_EMAIL = "BUYER_EMAIL"
    BUYER_PHONE = "BUYER_PHONE"
    
    SUBTOTAL = "SUBTOTAL"
    TAX_AMOUNT = "TAX_AMOUNT"
    CGST = "CGST"
    SGST = "SGST"
    IGST = "IGST"
    TOTAL = "TOTAL"
    GRAND_TOTAL = "GRAND_TOTAL"
    
    LINE_ITEM = "LINE_ITEM"
    
    UNKNOWN = "UNKNOWN"


@dataclass
class Token:
    """
    A single OCR token (word) with position and confidence.
    
    Attributes:
        text: The recognized text
        bounding_box: Position on page
        confidence: OCR confidence (0.0 to 1.0)
        page: Page number (1-indexed)
    """
    text: str
    bounding_box: BoundingBox
    confidence: float
    page: int = 1
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "bounding_box": self.bounding_box.to_dict(),
            "confidence": self.confidence,
            "page": self.page
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Token':
        return cls(
            text=data["text"],
            bounding_box=BoundingBox.from_dict(data["bounding_box"]),
            confidence=data.get("confidence", 1.0),
            page=data.get("page", 1)
        )


@dataclass
class Page:
    """
    A single page with its tokens and dimensions.
    
    Attributes:
        page_number: 1-indexed page number
        width: Page width in pixels
        height: Page height in pixels
        tokens: List of tokens on this page
    """
    page_number: int
    width: float
    height: float
    tokens: List[Token] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_number": self.page_number,
            "width": self.width,
            "height": self.height,
            "tokens": [t.to_dict() for t in self.tokens]
        }


@dataclass
class OCRResult:
    """
    Complete OCR result for a document.
    
    Attributes:
        pages: List of pages with tokens
        source_file: Original file path
        job_id: Processing job ID
    """
    pages: List[Page]
    source_file: Optional[str] = None
    job_id: Optional[str] = None
    
    @property
    def all_tokens(self) -> List[Token]:
        """Get all tokens across all pages."""
        return [token for page in self.pages for token in page.tokens]
    
    @property
    def total_pages(self) -> int:
        """Total number of pages."""
        return len(self.pages)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "pages": [p.to_dict() for p in self.pages],
            "source_file": self.source_file,
            "job_id": self.job_id
        }


@dataclass
class LayoutBlock:
    """
    A layout block containing related tokens.
    
    Attributes:
        block_id: Unique block identifier
        block_type: Type of block (TEXT, TABLE, etc.)
        bounding_box: Block boundary
        tokens: Tokens belonging to this block
        page: Page number
    """
    block_id: str
    block_type: BlockType
    bounding_box: BoundingBox
    tokens: List[Token] = field(default_factory=list)
    page: int = 1
    
    @property
    def text(self) -> str:
        """Get concatenated text of all tokens."""
        return " ".join(t.text for t in self.tokens)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "block_id": self.block_id,
            "block_type": self.block_type.value,
            "bounding_box": self.bounding_box.to_dict(),
            "tokens": [t.to_dict() for t in self.tokens],
            "page": self.page,
            "text": self.text
        }


@dataclass
class LayoutResult:
    """
    Complete layout detection result.
    
    Attributes:
        blocks: List of detected layout blocks
        page_dimensions: Dict of page number to (width, height)
    """
    blocks: List[LayoutBlock]
    page_dimensions: Dict[int, tuple] = field(default_factory=dict)
    
    def get_blocks_by_page(self, page: int) -> List[LayoutBlock]:
        """Get blocks for a specific page."""
        return [b for b in self.blocks if b.page == page]
    
    def get_blocks_by_type(self, block_type: BlockType) -> List[LayoutBlock]:
        """Get blocks of a specific type."""
        return [b for b in self.blocks if b.block_type == block_type]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "blocks": [b.to_dict() for b in self.blocks],
            "page_dimensions": self.page_dimensions
        }


@dataclass
class Section:
    """
    A document section (header, body, footer, etc).
    
    Attributes:
        section_type: Type of section
        bounding_box: Section boundary
        blocks: Layout blocks in this section
        page: Page number
    """
    section_type: str
    bounding_box: BoundingBox
    blocks: List[LayoutBlock] = field(default_factory=list)
    page: int = 1
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "section_type": self.section_type,
            "bounding_box": self.bounding_box.to_dict(),
            "blocks": [b.to_dict() for b in self.blocks],
            "page": self.page
        }


@dataclass 
class SectionResult:
    """
    Complete section detection result.
    
    Attributes:
        sections: List of detected sections
    """
    sections: List[Section]
    
    def get_sections_by_type(self, section_type: str) -> List[Section]:
        """Get sections of a specific type."""
        return [s for s in self.sections if s.section_type == section_type]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "sections": [s.to_dict() for s in self.sections]
        }


@dataclass
class Candidate:
    """
    A field candidate extracted by rule matching.
    
    Attributes:
        candidate_id: Unique identifier
        candidate_type: Type of candidate (DATE, AMOUNT, etc.)
        value: Extracted value
        raw_text: Original text before normalization
        bounding_box: Position on page
        confidence: Extraction confidence
        pattern_name: Name of matching pattern
        page: Page number
        context: Surrounding tokens for context
    """
    candidate_id: str
    candidate_type: CandidateType
    value: str
    raw_text: str
    bounding_box: BoundingBox
    confidence: float
    pattern_name: str = ""
    page: int = 1
    context: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_type": self.candidate_type.value,
            "value": self.value,
            "raw_text": self.raw_text,
            "bounding_box": self.bounding_box.to_dict(),
            "confidence": self.confidence,
            "pattern_name": self.pattern_name,
            "page": self.page,
            "context": self.context,
            "metadata": self.metadata
        }


@dataclass
class CandidateResult:
    """
    Complete candidate extraction result.
    
    Attributes:
        candidates: List of extracted candidates
    """
    candidates: List[Candidate]
    
    def get_by_type(self, candidate_type: CandidateType) -> List[Candidate]:
        """Get candidates of a specific type."""
        return [c for c in self.candidates if c.candidate_type == candidate_type]
    
    def get_by_page(self, page: int) -> List[Candidate]:
        """Get candidates from a specific page."""
        return [c for c in self.candidates if c.page == page]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidates": [c.to_dict() for c in self.candidates]
        }


@dataclass
class ScoredCandidate(Candidate):
    """
    A candidate with scoring information added.
    
    Attributes:
        score: Final computed score
        score_breakdown: Individual score components
        rank: Rank among same-type candidates
    """
    score: float = 0.5
    score_breakdown: Dict[str, float] = field(default_factory=dict)
    rank: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base.update({
            "score": self.score,
            "score_breakdown": self.score_breakdown,
            "rank": self.rank
        })
        return base


@dataclass
class ValidatedCandidate(ScoredCandidate):
    """
    A candidate that has passed validation.
    
    Attributes:
        is_valid: Whether candidate passed validation
        validation_notes: Notes from validation checks
        adjusted_confidence: Confidence after validation adjustments
    """
    is_valid: bool = True
    validation_notes: List[str] = field(default_factory=list)
    adjusted_confidence: float = 0.5
    
    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base.update({
            "is_valid": self.is_valid,
            "validation_notes": self.validation_notes,
            "adjusted_confidence": self.adjusted_confidence
        })
        return base


@dataclass
class SemanticEntity:
    """
    An entity with assigned semantic role.
    
    Attributes:
        entity_id: Unique identifier
        semantic_role: Assigned semantic role
        party_role: Party role if applicable (SELLER/BUYER)
        value: Entity value
        candidates: Source candidates
        confidence: Attribution confidence
        evidence: Evidence supporting the attribution
    """
    entity_id: str
    semantic_role: SemanticRole
    party_role: Optional[PartyRole]
    value: str
    candidates: List[ValidatedCandidate] = field(default_factory=list)
    confidence: float = 0.5
    evidence: Dict[str, Any] = field(default_factory=dict)
    bounding_box: Optional[BoundingBox] = None
    page: int = 1
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "semantic_role": self.semantic_role.value,
            "party_role": self.party_role.value if self.party_role else None,
            "value": self.value,
            "candidates": [c.to_dict() for c in self.candidates],
            "confidence": self.confidence,
            "evidence": self.evidence,
            "bounding_box": self.bounding_box.to_dict() if self.bounding_box else None,
            "page": self.page
        }


@dataclass
class SemanticResult:
    """
    Complete semantic attribution result.
    
    Attributes:
        entities: List of semantic entities
        parties: Dict of party role to party info
    """
    entities: List[SemanticEntity]
    parties: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    def get_by_role(self, role: SemanticRole) -> List[SemanticEntity]:
        """Get entities with a specific semantic role."""
        return [e for e in self.entities if e.semantic_role == role]
    
    def get_by_party(self, party: PartyRole) -> List[SemanticEntity]:
        """Get entities belonging to a specific party."""
        return [e for e in self.entities if e.party_role == party]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "entities": [e.to_dict() for e in self.entities],
            "parties": self.parties
        }


@dataclass
class Table:
    """
    An extracted table structure.
    
    Attributes:
        table_id: Unique identifier
        bounding_box: Table boundary
        rows: List of rows, each row is list of cell values
        headers: Optional header row
        page: Page number
    """
    table_id: str
    bounding_box: BoundingBox
    rows: List[List[str]] = field(default_factory=list)
    headers: List[str] = field(default_factory=list)
    page: int = 1
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "table_id": self.table_id,
            "bounding_box": self.bounding_box.to_dict(),
            "rows": self.rows,
            "headers": self.headers,
            "page": self.page
        }


@dataclass
class FinalDocument:
    """
    The final assembled document output.
    
    Attributes:
        job_id: Processing job ID
        source_file: Original file path
        entities: All semantic entities
        parties: Party information (seller, buyer)
        tables: Extracted tables
        metadata: Processing metadata
    """
    job_id: str
    source_file: Optional[str]
    entities: List[SemanticEntity]
    parties: Dict[str, Dict[str, Any]]
    tables: List[Table] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "source_file": self.source_file,
            "entities": [e.to_dict() for e in self.entities],
            "parties": self.parties,
            "tables": [t.to_dict() for t in self.tables],
            "metadata": self.metadata
        }
    
    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        import json
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
