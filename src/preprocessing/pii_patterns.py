import re


PII_PATTERNS = {
    "email": re.compile(
        r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"
    ),
    "ssn": re.compile(
        r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"
    ),
    "phone": re.compile(
        r"(?<!\w)(?:\+?1[-.\s]?)?"
        r"(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
    ),
    "long_number": re.compile(
        r"(?<!\d)(?:\d[ -]?){9,18}(?!\d)"
    ),
}


REPLACEMENTS = {
    "email": "[REDACTED_EMAIL]",
    "ssn": "[REDACTED_SSN]",
    "phone": "[REDACTED_PHONE]",
    "long_number": "[REDACTED_NUMBER]",
}