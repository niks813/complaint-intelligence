import pytest

from src.preprocessing.prepare_data import redact_narrative
from src.preprocessing.pii_patterns import PII_PATTERNS


TEST_CASES = [
    (
        "Email with plus sign and subdomain",
        "Contact alex+test@example.co.uk.",
        {"email": 1, "ssn": 0, "phone": 0, "long_number": 0},
    ),
    (
        "Phone with different separators",
        "Call 212-555-1234 or 212.555.6789.",
        {"email": 0, "ssn": 0, "phone": 2, "long_number": 0},
    ),
    (
        "Multiple PII types",
        "Email alex@example.com, SSN 123-45-6789, phone (212) 555-1234.",
        {"email": 1, "ssn": 1, "phone": 1, "long_number": 0},
    ),
    (
        "PII beside punctuation",
        "(alex@example.com), then call 212 555 1234!",
        {"email": 1, "ssn": 0, "phone": 1, "long_number": 0},
    ),
    (
        "Long numeric account number",
        "My account number is 123456789012.",
        {"email": 0, "ssn": 0, "phone": 0, "long_number": 1},
    ),
    (
        "Ordinary short numbers",
        "I paid $25 for 2 items in 2020.",
        {"email": 0, "ssn": 0, "phone": 0, "long_number": 0},
    ),
    (
        "Unformatted 10-digit number",
        "The number is 2125551234.",
        {"email": 0, "ssn": 0, "phone": 0, "long_number": 1},
    ),
    (
        "Name and street address",
        "My name is Alex Smith and I live at 10 Main Street.",
        {"email": 0, "ssn": 0, "phone": 0, "long_number": 0},
    ),
]


@pytest.mark.parametrize(
    "name, text, expected",
    TEST_CASES,
    ids=[
        "email-plus-sign-and-subdomain",
        "phone-different-separators",
        "multiple-pii-types",
        "pii-beside-punctuation",
        "long-numeric-account-number",
        "ordinary-short-numbers",
        "unformatted-10-digit-number",
        "name-and-street-address",
    ],
)
def test_redact_narrative(name, text, expected):
    cleaned_text, counts = redact_narrative(text)

    assert counts == expected, name

    for key, count in expected.items():
        if count > 0:
            assert not PII_PATTERNS[key].search(cleaned_text), (
                f"{name}: {key} was not fully redacted"
            )