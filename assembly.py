"""
Assembly Module - Final Document Reconstruction

Assembles the final document output from semantic entities.
This is the last stage of the pipeline.

Responsibilities:
    - Consolidate entities by role
    - Build party blocks (seller, buyer)
    - Assemble invoice reference section
    - Compile totals section
    - Include confidence and ambiguity flags from selection
    - Generate final output structure

NO corrections, NO logic changes, NO modifications - pure aggregation.
"""

import uuid
from typing import List, Optional, Dict, Any
from datetime import datetime
import time

from .types import (
    SemanticResult, SemanticEntity, SemanticRole, PartyRole,
    LayoutResult, Table, FinalDocument
)
from .utils.debug import PipelineLogger, StageStats, get_logger


def assemble_document(
    semantic_result: SemanticResult,
    layout: LayoutResult,
    job_id: Optional[str] = None,
    source_file: Optional[str] = None,
    logger: Optional[PipelineLogger] = None
) -> FinalDocument:
    """
    Assemble final document from semantic entities.
    
    Process:
        1. Build seller party block
        2. Build buyer party block
        3. Build invoice reference section
        4. Build totals section
        5. Extract tables
        6. Add metadata
    
    Args:
        semantic_result: Semantic attribution result
        layout: Layout detection result for tables
        job_id: Processing job ID
        source_file: Original file path
        logger: Optional pipeline logger
        
    Returns:
        FinalDocument with complete structured output
    """
    logger = logger or get_logger()
    start_time = time.time()
    
    stats = logger.stage_start("assembly", len(semantic_result.entities))
    
    # Generate job ID if not provided
    if not job_id:
        job_id = str(uuid.uuid4())
    
    # Build party blocks
    parties = _build_party_blocks(semantic_result, logger)
    
    # Extract tables from layout
    tables = _extract_tables(layout)
    
    # Build metadata
    metadata = _build_metadata(semantic_result, job_id)
    
    # Track stats
    stats.items_output = 1
    stats.items_accepted = len(semantic_result.entities)
    stats.processing_time_ms = (time.time() - start_time) * 1000
    
    logger.stage_end(stats)
    
    return FinalDocument(
        job_id=job_id,
        source_file=source_file,
        entities=semantic_result.entities,
        parties=parties,
        tables=tables,
        metadata=metadata
    )


def _build_party_blocks(
    semantic_result: SemanticResult,
    logger: PipelineLogger
) -> Dict[str, Dict[str, Any]]:
    """
    Build consolidated party blocks.
    
    Args:
        semantic_result: Semantic result with entities
        logger: Pipeline logger
        
    Returns:
        Dict with SELLER and BUYER blocks
    """
    parties = {
        "SELLER": _build_single_party(semantic_result, PartyRole.SELLER),
        "BUYER": _build_single_party(semantic_result, PartyRole.BUYER)
    }
    
    # Add invoice reference
    parties["INVOICE"] = _build_invoice_reference(semantic_result)
    
    # Add totals
    parties["TOTALS"] = _build_totals_section(semantic_result)
    
    return parties


def _build_single_party(
    semantic_result: SemanticResult,
    party_role: PartyRole
) -> Dict[str, Any]:
    """
    Build a single party block (seller or buyer).
    
    Args:
        semantic_result: Semantic result
        party_role: SELLER or BUYER
        
    Returns:
        Party information dictionary
    """
    party_entities = semantic_result.get_by_party(party_role)
    
    # Map semantic roles to party fields
    if party_role == PartyRole.SELLER:
        role_map = {
            SemanticRole.SELLER_NAME: "name",
            SemanticRole.SELLER_ADDRESS: "address",
            SemanticRole.SELLER_GSTIN: "gstin",
            SemanticRole.SELLER_PAN: "pan",
            SemanticRole.SELLER_EMAIL: "email",
            SemanticRole.SELLER_PHONE: "phone",
        }
    else:
        role_map = {
            SemanticRole.BUYER_NAME: "name",
            SemanticRole.BUYER_ADDRESS: "address",
            SemanticRole.BUYER_GSTIN: "gstin",
            SemanticRole.BUYER_PAN: "pan",
            SemanticRole.BUYER_EMAIL: "email",
            SemanticRole.BUYER_PHONE: "phone",
        }
    
    party = {}
    
    for entity in party_entities:
        field_name = role_map.get(entity.semantic_role)
        if field_name:
            # Take highest confidence value if multiple
            if field_name not in party or entity.confidence > party.get(f"{field_name}_confidence", 0):
                party[field_name] = entity.value
                party[f"{field_name}_confidence"] = entity.confidence
    
    # Remove confidence fields from output (internal use)
    return {k: v for k, v in party.items() if not k.endswith("_confidence")}


def _build_invoice_reference(
    semantic_result: SemanticResult
) -> Dict[str, Any]:
    """
    Build invoice reference section.
    
    Args:
        semantic_result: Semantic result
        
    Returns:
        Invoice reference dictionary
    """
    reference = {}
    
    # Invoice number
    inv_numbers = semantic_result.get_by_role(SemanticRole.INVOICE_NUMBER)
    if inv_numbers:
        best = max(inv_numbers, key=lambda e: e.confidence)
        reference["invoice_number"] = best.value
    
    # Invoice date
    inv_dates = semantic_result.get_by_role(SemanticRole.INVOICE_DATE)
    if inv_dates:
        best = max(inv_dates, key=lambda e: e.confidence)
        reference["invoice_date"] = best.value
    
    # Due date
    due_dates = semantic_result.get_by_role(SemanticRole.DUE_DATE)
    if due_dates:
        best = max(due_dates, key=lambda e: e.confidence)
        reference["due_date"] = best.value
    
    # PO number
    po_numbers = semantic_result.get_by_role(SemanticRole.PO_NUMBER)
    if po_numbers:
        best = max(po_numbers, key=lambda e: e.confidence)
        reference["po_number"] = best.value
    
    return reference


def _build_totals_section(
    semantic_result: SemanticResult
) -> Dict[str, Any]:
    """
    Build totals section with amounts.
    
    Args:
        semantic_result: Semantic result
        
    Returns:
        Totals dictionary
    """
    totals = {}
    
    # Map roles to output fields
    role_map = {
        SemanticRole.SUBTOTAL: "subtotal",
        SemanticRole.TAX_AMOUNT: "tax_amount",
        SemanticRole.CGST: "cgst",
        SemanticRole.SGST: "sgst",
        SemanticRole.IGST: "igst",
        SemanticRole.TOTAL: "total",
        SemanticRole.GRAND_TOTAL: "grand_total",
    }
    
    for role, field_name in role_map.items():
        entities = semantic_result.get_by_role(role)
        if entities:
            best = max(entities, key=lambda e: e.confidence)
            totals[field_name] = best.value
    
    return totals


def _extract_tables(
    layout: LayoutResult
) -> List[Table]:
    """
    Extract tables from layout blocks.
    
    Note: Full table extraction requires table-extraction logic.
    This is a placeholder for integration.
    
    Args:
        layout: Layout result
        
    Returns:
        List of Table objects
    """
    tables = []
    
    from .types import BlockType
    
    # Find table blocks
    table_blocks = layout.get_blocks_by_type(BlockType.TABLE)
    
    for i, block in enumerate(table_blocks):
        table = Table(
            table_id=f"table_{i+1}",
            bounding_box=block.bounding_box,
            rows=[],  # Would be populated by table extraction
            headers=[],
            page=block.page
        )
        tables.append(table)
    
    return tables


def _build_metadata(
    semantic_result: SemanticResult,
    job_id: str
) -> Dict[str, Any]:
    """
    Build processing metadata.
    
    Args:
        semantic_result: Semantic result
        job_id: Job ID
        
    Returns:
        Metadata dictionary
    """
    return {
        "job_id": job_id,
        "pipeline_version": "1.0.0",
        "processing_timestamp": datetime.now().isoformat(),
        "total_entities": len(semantic_result.entities),
        "entity_breakdown": _count_entities_by_role(semantic_result),
        "parties_detected": {
            "seller": bool(semantic_result.get_by_party(PartyRole.SELLER)),
            "buyer": bool(semantic_result.get_by_party(PartyRole.BUYER)),
        }
    }


def _count_entities_by_role(
    semantic_result: SemanticResult
) -> Dict[str, int]:
    """
    Count entities by semantic role.
    
    Args:
        semantic_result: Semantic result
        
    Returns:
        Dict of role name to count
    """
    counts = {}
    
    for entity in semantic_result.entities:
        role_name = entity.semantic_role.value
        counts[role_name] = counts.get(role_name, 0) + 1
    
    return counts


def format_output(
    document: FinalDocument,
    include_entities: bool = True,
    include_tables: bool = True,
    include_metadata: bool = True
) -> Dict[str, Any]:
    """
    Format final document for output.
    
    Args:
        document: Final document
        include_entities: Include raw entities in output
        include_tables: Include tables in output
        include_metadata: Include metadata in output
        
    Returns:
        Formatted output dictionary
    """
    output = {
        "job_id": document.job_id,
        "source_file": document.source_file,
        "parties": document.parties,
    }
    
    if include_entities:
        output["entities"] = [e.to_dict() for e in document.entities]
    
    if include_tables:
        output["tables"] = [t.to_dict() for t in document.tables]
    
    if include_metadata:
        output["metadata"] = document.metadata
    
    return output


def validate_output(
    document: FinalDocument
) -> Dict[str, Any]:
    """
    Validate final document output.
    
    Checks:
        - Required fields present
        - Data consistency
        - Confidence thresholds
    
    Args:
        document: Document to validate
        
    Returns:
        Validation report dictionary
    """
    issues = []
    warnings = []
    
    # Check for invoice reference
    invoice_ref = document.parties.get("INVOICE", {})
    if not invoice_ref.get("invoice_number"):
        warnings.append("Missing invoice number")
    if not invoice_ref.get("invoice_date"):
        warnings.append("Missing invoice date")
    
    # Check for parties
    seller = document.parties.get("SELLER", {})
    buyer = document.parties.get("BUYER", {})
    
    if not seller:
        warnings.append("No seller information detected")
    if not buyer:
        warnings.append("No buyer information detected")
    
    # Check for totals
    totals = document.parties.get("TOTALS", {})
    if not totals:
        warnings.append("No totals detected")
    
    # Check entity confidence
    low_confidence_count = sum(
        1 for e in document.entities
        if e.confidence < 0.5
    )
    
    if low_confidence_count > len(document.entities) * 0.3:
        warnings.append(f"High proportion of low-confidence entities: {low_confidence_count}")
    
    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "entity_count": len(document.entities),
        "table_count": len(document.tables)
    }
