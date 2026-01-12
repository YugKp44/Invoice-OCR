"""
Text Utilities for OCR Pipeline

Provides text normalization, pattern matching helpers, and
text analysis functions used across all pipeline stages.
"""

import re
from typing import List, Optional, Set, Tuple


# Common stopwords to filter out
STOPWORDS: Set[str] = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "must", "shall", "can", "need",
    "this", "that", "these", "those", "it", "its", "as", "if", "not"
}

# Company suffixes for name detection
COMPANY_SUFFIXES: Set[str] = {
    "ltd", "limited", "pvt", "private", "llp", "llc", "inc", "incorporated",
    "corp", "corporation", "co", "company", "enterprises", "industries",
    "solutions", "services", "technologies", "tech", "systems"
}

# Location indicators for address detection
LOCATION_INDICATORS: Set[str] = {
    "road", "rd", "street", "st", "avenue", "ave", "lane", "ln",
    "floor", "flr", "building", "bldg", "tower", "plaza", "complex",
    "sector", "block", "plot", "no", "number", "near", "opposite",
    "district", "city", "state", "pin", "pincode", "zip", "postal"
}


def normalize_text(text: str) -> str:
    """
    Normalize text by removing extra whitespace and standardizing format.
    
    Operations:
        - Strip leading/trailing whitespace
        - Collapse multiple spaces to single space
        - Normalize Unicode to ASCII where possible
    
    Args:
        text: Input text to normalize
        
    Returns:
        Normalized text
    """
    if not text:
        return ""
    
    # Strip and collapse whitespace
    text = " ".join(text.split())
    
    return text


def clean_candidate_value(text: str) -> str:
    """
    Clean a candidate value for comparison and validation.
    
    Operations:
        - Normalize text
        - Remove trailing punctuation (except for amounts)
        - Strip quotes
    
    Args:
        text: Raw candidate text
        
    Returns:
        Cleaned candidate value
    """
    if not text:
        return ""
    
    # Basic normalization
    text = normalize_text(text)
    
    # Remove surrounding quotes
    if len(text) >= 2:
        if (text[0] == '"' and text[-1] == '"') or \
           (text[0] == "'" and text[-1] == "'"):
            text = text[1:-1]
    
    # Remove trailing punctuation (but preserve decimal points)
    while text and text[-1] in ".,;:!?" and not re.match(r'\d+\.\d+$', text):
        text = text[:-1]
    
    return text.strip()


def is_alpha_dominant(text: str, threshold: float = 0.7) -> bool:
    """
    Check if text is predominantly alphabetic.
    
    Used for name validation and filtering numeric strings.
    
    Args:
        text: Text to check
        threshold: Minimum ratio of alpha characters (default 0.7)
        
    Returns:
        True if alpha ratio >= threshold
    """
    if not text:
        return False
    
    alpha_count = sum(1 for c in text if c.isalpha())
    total_count = len(text.replace(" ", ""))
    
    if total_count == 0:
        return False
    
    return (alpha_count / total_count) >= threshold


def is_numeric_dominant(text: str, threshold: float = 0.7) -> bool:
    """
    Check if text is predominantly numeric.
    
    Used for distinguishing phone numbers from other identifiers.
    
    Args:
        text: Text to check
        threshold: Minimum ratio of numeric characters
        
    Returns:
        True if numeric ratio >= threshold
    """
    if not text:
        return False
    
    # Remove common separators
    cleaned = text.replace(" ", "").replace("-", "").replace(".", "")
    numeric_count = sum(1 for c in cleaned if c.isdigit())
    
    if len(cleaned) == 0:
        return False
    
    return (numeric_count / len(cleaned)) >= threshold


def extract_tokens_from_text(text: str) -> List[str]:
    """
    Extract individual word tokens from text.
    
    Args:
        text: Input text
        
    Returns:
        List of word tokens
    """
    if not text:
        return []
    
    # Split on whitespace and punctuation (but keep some punctuation)
    tokens = re.findall(r'\b[\w\-\.]+\b', text)
    return [t for t in tokens if t]


def count_tokens(text: str) -> int:
    """
    Count number of meaningful tokens in text.
    
    Args:
        text: Input text
        
    Returns:
        Token count
    """
    return len(extract_tokens_from_text(text))


def is_stopword(word: str) -> bool:
    """
    Check if word is a common stopword.
    
    Args:
        word: Word to check
        
    Returns:
        True if word is a stopword
    """
    return word.lower().strip() in STOPWORDS


def has_company_suffix(text: str) -> bool:
    """
    Check if text contains a company suffix (Ltd, Pvt, etc).
    
    Used for company name detection.
    
    Args:
        text: Text to check
        
    Returns:
        True if contains company suffix
    """
    words = text.lower().split()
    return any(word in COMPANY_SUFFIXES for word in words)


def has_location_indicator(text: str) -> bool:
    """
    Check if text contains a location indicator (Road, Street, etc).
    
    Used for address detection.
    
    Args:
        text: Text to check
        
    Returns:
        True if contains location indicator
    """
    words = text.lower().split()
    return any(word in LOCATION_INDICATORS for word in words)


def fuzzy_match(text1: str, text2: str, threshold: float = 0.8) -> bool:
    """
    Simple fuzzy string matching using character overlap.
    
    Args:
        text1: First string
        text2: Second string
        threshold: Minimum similarity ratio
        
    Returns:
        True if similarity >= threshold
    """
    if not text1 or not text2:
        return False
    
    t1 = text1.lower().replace(" ", "")
    t2 = text2.lower().replace(" ", "")
    
    if not t1 or not t2:
        return False
    
    # Character set overlap (Jaccard-like)
    set1 = set(t1)
    set2 = set(t2)
    
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    
    return (intersection / union) >= threshold if union > 0 else False


def extract_leading_number(text: str) -> Optional[float]:
    """
    Extract leading numeric value from text.
    
    Examples:
        "123.45 USD" -> 123.45
        "Rs. 1,234" -> 1234.0
        "abc" -> None
    
    Args:
        text: Input text
        
    Returns:
        Numeric value or None
    """
    if not text:
        return None
    
    # Remove currency symbols and thousand separators
    cleaned = re.sub(r'[₹$€£Rs\.INR\s,]', '', text)
    
    match = re.match(r'^-?\d+\.?\d*', cleaned)
    if match:
        try:
            return float(match.group())
        except ValueError:
            return None
    
    return None


def mask_sensitive_data(text: str) -> str:
    """
    Mask potentially sensitive data for logging.
    
    Masks:
        - Email addresses
        - Phone numbers
        - Account numbers
    
    Args:
        text: Text potentially containing sensitive data
        
    Returns:
        Text with sensitive data masked
    """
    # Mask email
    text = re.sub(
        r'\b[\w\.-]+@[\w\.-]+\.\w+\b',
        '[EMAIL]',
        text
    )
    
    # Mask phone (10+ digits)
    text = re.sub(
        r'\b\d{10,}\b',
        '[PHONE/ACCOUNT]',
        text
    )
    
    return text


def detect_language_script(text: str) -> str:
    """
    Detect primary script/language of text.
    
    Currently supports:
        - 'latin': English and European languages
        - 'devanagari': Hindi
        - 'numeric': Predominantly numbers
        - 'mixed': Multiple scripts
    
    Args:
        text: Text to analyze
        
    Returns:
        Script identifier
    """
    if not text:
        return "unknown"
    
    latin_count = sum(1 for c in text if 'A' <= c <= 'Z' or 'a' <= c <= 'z')
    devanagari_count = sum(1 for c in text if '\u0900' <= c <= '\u097F')
    numeric_count = sum(1 for c in text if c.isdigit())
    
    total = len(text.replace(" ", ""))
    if total == 0:
        return "empty"
    
    if numeric_count / total > 0.7:
        return "numeric"
    if devanagari_count / total > 0.5:
        return "devanagari"
    if latin_count / total > 0.5:
        return "latin"
    
    return "mixed"
