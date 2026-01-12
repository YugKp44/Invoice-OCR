"""
Debug Utilities for OCR Pipeline

Provides logging, tracing, and intermediate output dumping
for debugging and development purposes.
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import sys


@dataclass
class StageStats:
    """
    Statistics for a pipeline stage execution.
    
    Tracks items processed, accepted, and rejected with reasons.
    """
    stage_name: str
    items_input: int = 0
    items_output: int = 0
    items_accepted: int = 0
    items_rejected: int = 0
    rejection_reasons: Dict[str, int] = field(default_factory=dict)
    processing_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_rejection(self, reason: str, count: int = 1) -> None:
        """Record a rejection with reason."""
        self.items_rejected += count
        self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + count
    
    def add_acceptance(self, count: int = 1) -> None:
        """Record accepted items."""
        self.items_accepted += count
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    def summary(self) -> str:
        """Human-readable summary string."""
        lines = [
            f"Stage: {self.stage_name}",
            f"  Input: {self.items_input}",
            f"  Output: {self.items_output}",
            f"  Accepted: {self.items_accepted}",
            f"  Rejected: {self.items_rejected}",
        ]
        if self.rejection_reasons:
            lines.append("  Rejection reasons:")
            for reason, count in sorted(self.rejection_reasons.items(), key=lambda x: -x[1]):
                lines.append(f"    - {reason}: {count}")
        if self.processing_time_ms > 0:
            lines.append(f"  Processing time: {self.processing_time_ms:.2f}ms")
        return "\n".join(lines)


class PipelineLogger:
    """
    Centralized logger for the OCR pipeline.
    
    Provides:
        - Stage-by-stage logging
        - Rejection tracing
        - Decision path recording
        - Optional verbose output
    """
    
    def __init__(
        self,
        name: str = "ocr_pipeline",
        level: int = logging.INFO,
        verbose: bool = False,
        trace_rejections: bool = False,
        trace_decisions: bool = False
    ):
        """
        Initialize pipeline logger.
        
        Args:
            name: Logger name
            level: Logging level
            verbose: Enable verbose output
            trace_rejections: Log each rejection with details
            trace_decisions: Log decision paths (e.g., buyer vs seller)
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        
        # Clear existing handlers
        self.logger.handlers = []
        
        # Console handler
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)
        
        self.verbose = verbose
        self.trace_rejections = trace_rejections
        self.trace_decisions = trace_decisions
        
        # Track all stage stats
        self.stage_stats: List[StageStats] = []
        
        # Decision trace storage
        self.decision_traces: List[Dict[str, Any]] = []
        
        # Rejection trace storage
        self.rejection_traces: List[Dict[str, Any]] = []
    
    def stage_start(self, stage_name: str, item_count: int) -> StageStats:
        """
        Log start of a pipeline stage.
        
        Args:
            stage_name: Name of the stage
            item_count: Number of input items
            
        Returns:
            StageStats object to track this stage
        """
        stats = StageStats(stage_name=stage_name, items_input=item_count)
        self.stage_stats.append(stats)
        
        self.logger.info(f"[{stage_name}] Starting with {item_count} items")
        return stats
    
    def stage_end(self, stats: StageStats) -> None:
        """
        Log completion of a pipeline stage.
        
        Args:
            stats: StageStats with final counts
        """
        self.logger.info(
            f"[{stats.stage_name}] Completed: "
            f"{stats.items_output} output, "
            f"{stats.items_accepted} accepted, "
            f"{stats.items_rejected} rejected"
        )
        
        if self.verbose and stats.rejection_reasons:
            self.logger.info(f"[{stats.stage_name}] Rejection breakdown:")
            for reason, count in stats.rejection_reasons.items():
                self.logger.info(f"  - {reason}: {count}")
    
    def trace_rejection(
        self,
        stage: str,
        item: Any,
        reason: str,
        details: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Log a rejection with full details.
        
        Args:
            stage: Stage where rejection occurred
            item: The rejected item
            reason: Rejection reason
            details: Additional context
        """
        trace = {
            "timestamp": datetime.now().isoformat(),
            "stage": stage,
            "reason": reason,
            "item": _safe_serialize(item),
            "details": details or {}
        }
        self.rejection_traces.append(trace)
        
        if self.trace_rejections:
            self.logger.debug(
                f"[{stage}] REJECTED: {reason} | "
                f"Item: {_truncate(str(item), 100)}"
            )
    
    def trace_decision(
        self,
        stage: str,
        decision_type: str,
        result: str,
        factors: Dict[str, Any]
    ) -> None:
        """
        Log a decision path for debugging.
        
        Useful for tracing buyer vs seller attribution, etc.
        
        Args:
            stage: Stage where decision was made
            decision_type: Type of decision (e.g., "party_role")
            result: Decision outcome
            factors: Factors that influenced the decision
        """
        trace = {
            "timestamp": datetime.now().isoformat(),
            "stage": stage,
            "decision_type": decision_type,
            "result": result,
            "factors": factors
        }
        self.decision_traces.append(trace)
        
        if self.trace_decisions:
            self.logger.debug(
                f"[{stage}] DECISION: {decision_type} -> {result} | "
                f"Factors: {factors}"
            )
    
    def debug(self, message: str) -> None:
        """Log debug message."""
        self.logger.debug(message)
    
    def info(self, message: str) -> None:
        """Log info message."""
        self.logger.info(message)
    
    def warning(self, message: str) -> None:
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str) -> None:
        """Log error message."""
        self.logger.error(message)
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get complete execution summary.
        
        Returns:
            Dictionary with all stage stats, decision traces, rejection traces
        """
        return {
            "stages": [s.to_dict() for s in self.stage_stats],
            "total_rejections": len(self.rejection_traces),
            "total_decisions": len(self.decision_traces),
            "rejection_traces": self.rejection_traces if self.trace_rejections else [],
            "decision_traces": self.decision_traces if self.trace_decisions else []
        }


def dump_intermediate(
    data: Any,
    stage_name: str,
    output_dir: str = "./debug_output",
    job_id: Optional[str] = None
) -> str:
    """
    Dump intermediate pipeline output to disk for debugging.
    
    Args:
        data: Data to dump (must be JSON-serializable or have to_dict method)
        stage_name: Name of the pipeline stage
        output_dir: Directory to write files
        job_id: Optional job ID for filename
        
    Returns:
        Path to the written file
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    job_suffix = f"_{job_id}" if job_id else ""
    filename = f"{stage_name}{job_suffix}_{timestamp}.json"
    
    file_path = output_path / filename
    
    # Serialize data
    serialized = _safe_serialize(data)
    
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(serialized, f, indent=2, ensure_ascii=False)
    
    return str(file_path)


def format_bbox_for_log(bbox: Any) -> str:
    """
    Format bounding box for logging.
    
    Args:
        bbox: BoundingBox object or dict
        
    Returns:
        Formatted string
    """
    if hasattr(bbox, 'x'):
        return f"({bbox.x:.3f}, {bbox.y:.3f}, {bbox.width:.3f}, {bbox.height:.3f})"
    elif isinstance(bbox, dict):
        return f"({bbox.get('x', 0):.3f}, {bbox.get('y', 0):.3f}, {bbox.get('width', 0):.3f}, {bbox.get('height', 0):.3f})"
    return str(bbox)


def _safe_serialize(obj: Any) -> Any:
    """
    Safely serialize an object to JSON-compatible format.
    
    Args:
        obj: Object to serialize
        
    Returns:
        JSON-serializable representation
    """
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): _safe_serialize(v) for k, v in obj.items()}
    if hasattr(obj, 'to_dict'):
        return obj.to_dict()
    if hasattr(obj, '__dict__'):
        return {k: _safe_serialize(v) for k, v in obj.__dict__.items()}
    return str(obj)


def _truncate(text: str, max_length: int) -> str:
    """Truncate text with ellipsis."""
    if len(text) <= max_length:
        return text
    return text[:max_length - 3] + "..."


# Default logger instance
_default_logger: Optional[PipelineLogger] = None


def get_logger() -> PipelineLogger:
    """Get or create the default pipeline logger."""
    global _default_logger
    if _default_logger is None:
        _default_logger = PipelineLogger()
    return _default_logger


def set_logger(logger: PipelineLogger) -> None:
    """Set the default pipeline logger."""
    global _default_logger
    _default_logger = logger
