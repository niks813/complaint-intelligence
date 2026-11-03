from src.prepare_data import redact_narrative

tests = [
    {
        "name": "Email with plus sign and subdomain",
        "text": "Contact alex+test@example.co.uk.",
        "expected": {"email": 1, "ssn": 0, "phone": 0, "long_number": 0},
    },
    {
        "name": "Phone with different separators",
        "text": "Call 212-555-1234 or 212.555.6789.",
        "expected": {"email": 0, "ssn": 0, "phone": 2, "long_number": 0},
    },
    {
        "name": "Multiple PII types",
        "text": "Email alex@example.com, SSN 123-45-6789, phone (212) 555-1234.",
        "expected": {"email": 1, "ssn": 1, "phone": 1, "long_number": 0},
    },
    {
        "name": "PII beside punctuation",
        "text": "(alex@example.com), then call 212 555 1234!",
        "expected": {"email": 1, "ssn": 0, "phone": 1, "long_number": 0},
    },
    {
        "name": "Long numeric account number",
        "text": "My account number is 123456789012.",
        "expected": {"email": 0, "ssn": 0, "phone": 0, "long_number": 1},
    },
    {
        "name": "Ordinary short numbers",
        "text": "I paid $25 for 2 items in 2020.",
        "expected": {"email": 0, "ssn": 0, "phone": 0, "long_number": 0},
    },
    {
        "name": "Unformatted 10-digit number",
        "text": "The number is 2125551234.",
        "expected": {"email": 0, "ssn": 0, "phone": 0, "long_number": 1},
    },
    {
        "name": "Name and street address",
        "text": "My name is Alex Smith and I live at 10 Main Street.",
        "expected": {"email": 0, "ssn": 0, "phone": 0, "long_number": 0},
    },
]

passed = 0

for test in tests:
    cleaned_text, counts = redact_narrative(test["text"])
    success = counts == test["expected"]

    print(f"\n{'PASS' if success else 'FAIL'}: {test['name']}")
    print(f"Original: {test['text']}")
    print(f"Cleaned:  {cleaned_text}")
    print(f"Counts:   {counts}")

    if not success:
        print(f"Expected: {test['expected']}")
    else:
        passed += 1

print(f"\nResult: {passed}/{len(tests)} tests passed.")
