import re

from src.preprocessing.pii_patterns import (
    PII_PATTERNS,
    REPLACEMENTS,
)


def redact_narrative(text: str) -> tuple[str, dict[str, int]]:
    """
    Redact common PII patterns from a complaint narrative.

    This applies the existing regex-based redaction rules.
    It is not comprehensive PII detection or anonymization.

    Args:
        text: Original complaint narrative.

    Returns:
        A tuple containing:
        - Redacted complaint narrative.
        - Number of replacements performed for each PII type.

    Raises:
        TypeError: If the input is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("Narrative must be a string.")

    replacement_counts = {
        key: 0 for key in PII_PATTERNS
    }

    for key, pattern in PII_PATTERNS.items():
        text, count = pattern.subn(REPLACEMENTS[key], text)
        replacement_counts[key] += count

    text = re.sub(r"\s+", " ", text).strip()

    return text, replacement_counts