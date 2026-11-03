import re
import zipfile
from pathlib import Path

import pandas as pd


ZIP_PATH = Path(
    "data/raw/CCDB_Export_2_May_2018_through_April_2021.zip"
)
OUTPUT_PATH = Path("data/processed/complaints_cleaned.csv")
CHUNK_SIZE = 20_000

# Keep fields useful for analysis. Exclude ZIP code and Complaint ID.
KEEP_COLUMNS = [
    "Date received",
    "Product",
    "Sub-product",
    "Issue",
    "Sub-issue",
    "Consumer complaint narrative",
    "Company",
    "State",
    "Tags",
    "Submitted via",
    "Date sent to company",
    "Company response to consumer",
    "Timely response?",
]

PATTERNS = {
    "email": re.compile(
        r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"
    ),
    "ssn": re.compile(
        r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"
    ),
    "phone": re.compile(
        r"(?<!\w)(?:\+?1[-.\s]?)?"
        r"\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
    ),
    # Conservative precaution for possible account/identifier numbers.
    "long_number": re.compile(
        r"(?<!\d)\d(?:[ -]?\d){8,17}(?!\d)"
    ),
}


REPLACEMENTS = {
    "email": "[REDACTED_EMAIL]",
    "ssn": "[REDACTED_SSN]",
    "phone": "[REDACTED_PHONE]",
    "long_number": "[REDACTED_NUMBER]",
}


def redact_narrative(text):
    """Redact common patterns; this is not comprehensive PII detection."""
    replacement_counts = {key: 0 for key in PATTERNS}

    for key, pattern in PATTERNS.items():
        text, count = pattern.subn(REPLACEMENTS[key], text)
        replacement_counts[key] += count
    
    text = re.sub(r"\s+", " ", text).strip()
    return text, replacement_counts


def main():
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"ZIP file not found: {ZIP_PATH}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    retained_rows = 0
    redaction_counts = {key: 0 for key in PATTERNS}

    # Ensure a previous output is not accidentally appended to.
    if OUTPUT_PATH.exists():
        OUTPUT_PATH.unlink()

    with zipfile.ZipFile(ZIP_PATH) as archive:
        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_files) != 1:
            raise ValueError(
                f"Expected one CSV in ZIP; found: {csv_files}"
            )

        with archive.open(csv_files[0]) as file:
            first_chunk = True

            for chunk in pd.read_csv(
                file,
                usecols=KEEP_COLUMNS,
                chunksize=CHUNK_SIZE,
                dtype=str,
                keep_default_na=False,
            ):
                total_rows += len(chunk)

                narrative = chunk[
                    "Consumer complaint narrative"
                ].str.strip()

                chunk = chunk.loc[narrative.ne("")].copy()
                if chunk.empty:
                    continue

                # Redact only retained narratives.
                cleaned_text = []

                for text in chunk[
                    "Consumer complaint narrative"
                ]:
                    cleaned_narrative, counts = redact_narrative(text)
                    cleaned_text.append(cleaned_narrative)

                    for key, count in counts.items():
                        redaction_counts[key] += count

                chunk["Consumer complaint narrative"] = cleaned_text

                chunk.to_csv(
                    OUTPUT_PATH,
                    mode="w" if first_chunk else "a",
                    header=first_chunk,
                    index=False,
                    encoding="utf-8",
                )

                retained_rows += len(chunk)
                first_chunk = False

    print(f"Input rows scanned: {total_rows:,}")
    print(f"Rows retained: {retained_rows:,}")
    print(f"Rows excluded for empty narratives: "
          f"{total_rows - retained_rows:,}")
    print("\nActual replacements performed")

    for key, count in redaction_counts.items():
        print(f"{key}: {count:,}")

    print(f"\nOutput saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
