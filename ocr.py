"""
OCR Module - Text Extraction and Tokenization

Converts input documents (PDF, images) into raw text tokens
with bounding box information using Tesseract OCR.

This module:
    - Handles PDF to image conversion
    - Runs OCR using Tesseract
    - Extracts word-level tokens with bounding boxes
    - Normalizes confidence scores
    
NO grouping, NO layout inference, NO semantics - purely raw OCR tokens.
"""

import uuid
from pathlib import Path
from typing import Optional, List
import time

from .types import OCRResult, Page, Token
from .utils.geometry import BoundingBox
from .utils.debug import PipelineLogger, StageStats, get_logger


# Supported file extensions
SUPPORTED_IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp', '.gif'}
SUPPORTED_PDF_EXTENSIONS = {'.pdf'}


def run_ocr(
    input_file: str,
    logger: Optional[PipelineLogger] = None,
    dpi: int = 300,
    language: str = "eng"
) -> OCRResult:
    """
    Run OCR on input file and extract tokens.
    
    This is the entry point for text extraction. It handles:
        1. File type detection (PDF vs image)
        2. PDF to image conversion if needed
        3. Tesseract OCR execution
        4. Token extraction with bounding boxes
    
    Args:
        input_file: Path to PDF or image file
        logger: Optional pipeline logger
        dpi: DPI for PDF rendering (default 300)
        language: Tesseract language code (default "eng")
        
    Returns:
        OCRResult containing all pages and tokens
        
    Raises:
        FileNotFoundError: If input file doesn't exist
        ValueError: If file type is not supported
    """
    logger = logger or get_logger()
    start_time = time.time()
    
    input_path = Path(input_file)
    
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    extension = input_path.suffix.lower()
    
    if extension in SUPPORTED_PDF_EXTENSIONS:
        pages = _process_pdf(input_path, dpi, language, logger)
    elif extension in SUPPORTED_IMAGE_EXTENSIONS:
        pages = _process_image(input_path, language, logger)
    else:
        raise ValueError(
            f"Unsupported file type: {extension}. "
            f"Supported: {SUPPORTED_PDF_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS}"
        )
    
    job_id = str(uuid.uuid4())
    
    total_tokens = sum(len(p.tokens) for p in pages)
    processing_time = (time.time() - start_time) * 1000
    
    logger.info(
        f"[OCR] Completed: {len(pages)} pages, "
        f"{total_tokens} tokens, {processing_time:.0f}ms"
    )
    
    return OCRResult(
        pages=pages,
        source_file=str(input_path),
        job_id=job_id
    )


def _process_pdf(
    pdf_path: Path,
    dpi: int,
    language: str,
    logger: PipelineLogger
) -> List[Page]:
    """
    Process a PDF file.
    
    Uses PyMuPDF (fitz) to convert pages to images, then runs Tesseract.
    
    Args:
        pdf_path: Path to PDF file
        dpi: Rendering DPI
        language: Tesseract language
        logger: Pipeline logger
        
    Returns:
        List of Page objects with tokens
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        logger.warning("PyMuPDF not installed. Using fallback PDF processing.")
        return _process_pdf_fallback(pdf_path, language, logger)
    
    pages = []
    
    try:
        doc = fitz.open(str(pdf_path))
        logger.info(f"[OCR] Processing PDF with {len(doc)} pages")
        
        for page_num in range(len(doc)):
            pdf_page = doc[page_num]
            
            # Render to image
            zoom = dpi / 72  # Default PDF DPI is 72
            matrix = fitz.Matrix(zoom, zoom)
            pix = pdf_page.get_pixmap(matrix=matrix)
            
            # Convert to PIL Image
            from PIL import Image
            import io
            
            img_data = pix.tobytes("png")
            image = Image.open(io.BytesIO(img_data))
            
            # Run OCR
            tokens = _extract_tokens_from_image(image, language, page_num + 1)
            
            pages.append(Page(
                page_number=page_num + 1,
                width=pix.width,
                height=pix.height,
                tokens=tokens
            ))
            
            logger.debug(f"[OCR] Page {page_num + 1}: {len(tokens)} tokens")
        
        doc.close()
        
    except Exception as e:
        logger.error(f"[OCR] PDF processing error: {str(e)}")
        raise
    
    return pages


def _process_pdf_fallback(
    pdf_path: Path,
    language: str,
    logger: PipelineLogger
) -> List[Page]:
    """
    Fallback PDF processing without PyMuPDF.
    
    Uses pdf2image if available.
    """
    try:
        from pdf2image import convert_from_path
    except ImportError:
        logger.error("Neither PyMuPDF nor pdf2image available for PDF processing")
        raise ImportError(
            "PDF processing requires either PyMuPDF or pdf2image. "
            "Install with: pip install pymupdf or pip install pdf2image"
        )
    
    pages = []
    images = convert_from_path(str(pdf_path), dpi=300)
    
    for page_num, image in enumerate(images, 1):
        tokens = _extract_tokens_from_image(image, language, page_num)
        
        pages.append(Page(
            page_number=page_num,
            width=image.width,
            height=image.height,
            tokens=tokens
        ))
    
    return pages


def _process_image(
    image_path: Path,
    language: str,
    logger: PipelineLogger
) -> List[Page]:
    """
    Process a single image file.
    
    Args:
        image_path: Path to image file
        language: Tesseract language
        logger: Pipeline logger
        
    Returns:
        List containing single Page object
    """
    from PIL import Image
    
    image = Image.open(str(image_path))
    tokens = _extract_tokens_from_image(image, language, page_num=1)
    
    logger.debug(f"[OCR] Image: {image.width}x{image.height}, {len(tokens)} tokens")
    
    return [Page(
        page_number=1,
        width=image.width,
        height=image.height,
        tokens=tokens
    )]


def _extract_tokens_from_image(
    image,  # PIL Image
    language: str,
    page_num: int
) -> List[Token]:
    """
    Extract tokens from an image using Tesseract.
    
    Uses pytesseract with image_to_data for word-level bounding boxes.
    
    Args:
        image: PIL Image object
        language: Tesseract language code
        page_num: Page number for token metadata
        
    Returns:
        List of Token objects
    """
    try:
        import pytesseract
    except ImportError:
        raise ImportError(
            "pytesseract is required for OCR. "
            "Install with: pip install pytesseract"
        )
    
    tokens = []
    
    # Get detailed OCR data
    data = pytesseract.image_to_data(
        image,
        lang=language,
        output_type=pytesseract.Output.DICT
    )
    
    page_width = image.width
    page_height = image.height
    
    n_boxes = len(data['text'])
    
    for i in range(n_boxes):
        text = data['text'][i].strip()
        
        # Skip empty tokens
        if not text:
            continue
        
        # Extract bounding box (Tesseract gives absolute pixels)
        x = data['left'][i]
        y = data['top'][i]
        width = data['width'][i]
        height = data['height'][i]
        
        # Normalize confidence from 0-100 to 0-1
        conf = data['conf'][i]
        confidence = max(0.0, min(1.0, float(conf) / 100.0)) if conf >= 0 else 0.5
        
        # Create bounding box (keep as absolute pixels)
        bbox = BoundingBox(
            x=x,
            y=y,
            width=width,
            height=height,
            page=page_num
        )
        
        tokens.append(Token(
            text=text,
            bounding_box=bbox,
            confidence=confidence,
            page=page_num
        ))
    
    return tokens


def normalize_tokens(tokens: List[Token], page_width: float, page_height: float) -> List[Token]:
    """
    Normalize token bounding boxes to relative coordinates (0-1).
    
    Args:
        tokens: List of tokens with absolute coordinates
        page_width: Page width in pixels
        page_height: Page height in pixels
        
    Returns:
        List of tokens with normalized coordinates
    """
    normalized = []
    
    for token in tokens:
        norm_bbox = token.bounding_box.normalize(page_width, page_height)
        normalized.append(Token(
            text=token.text,
            bounding_box=norm_bbox,
            confidence=token.confidence,
            page=token.page
        ))
    
    return normalized


def get_page_text(page: Page) -> str:
    """
    Get concatenated text from a page.
    
    Simple left-to-right, top-to-bottom ordering.
    
    Args:
        page: Page object with tokens
        
    Returns:
        Concatenated text
    """
    # Sort tokens by position (top to bottom, left to right)
    sorted_tokens = sorted(
        page.tokens,
        key=lambda t: (t.bounding_box.y, t.bounding_box.x)
    )
    
    return " ".join(t.text for t in sorted_tokens)


def filter_low_confidence_tokens(
    tokens: List[Token],
    min_confidence: float = 0.3
) -> List[Token]:
    """
    Filter out tokens below confidence threshold.
    
    Use with caution - low confidence tokens may still be valid.
    
    Args:
        tokens: List of tokens
        min_confidence: Minimum confidence threshold
        
    Returns:
        Filtered token list
    """
    return [t for t in tokens if t.confidence >= min_confidence]
