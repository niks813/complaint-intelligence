import re
import zipfile
from pathlib import Path

import pandas as pd

from src.preprocessing.pii_patterns import PII_PATTERNS, REPLACEMENTS


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "CCDB_Export_2_May_2018_through_April_2021.zip"

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "complaints_cleaned.csv"

CHUNK_SIZE = 20_000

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


def redact_narrative(text):
    """
    Redact common PII patterns from a complaint narrative.

    This is not comprehensive PII detection.
    """
    replacement_counts = {
        key: 0 for key in PII_PATTERNS
    }

    for key, pattern in PII_PATTERNS.items():
        text, count = pattern.subn(
            REPLACEMENTS[key],
            text,
        )
        replacement_counts[key] += count

    text = re.sub(r"\s+", " ", text).strip()

    return text, replacement_counts


def main():
    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            "Raw CFPB ZIP file not found. "
            "Place the historical export in data/raw/."
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temporary file first so an existing
    # cleaned dataset is preserved if processing fails.
    temp_output_path = OUTPUT_PATH.with_name(
        f"{OUTPUT_PATH.stem}.tmp{OUTPUT_PATH.suffix}"
    )

    if temp_output_path.exists():
        temp_output_path.unlink()

    total_rows = 0
    retained_rows = 0

    redaction_counts = {
        key: 0 for key in PII_PATTERNS
    }

    try:
        with zipfile.ZipFile(ZIP_PATH) as archive:

            csv_files = [
                name
                for name in archive.namelist()
                if name.lower().endswith(".csv")
            ]

            if len(csv_files) != 1:
                raise ValueError(
                    "Expected exactly one CSV inside ZIP. "
                    f"Found: {csv_files}"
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

                    # Exclude complaints with empty narratives.
                    narratives = chunk["Consumer complaint narrative"].str.strip()

                    chunk = chunk.loc[narratives.ne("")].copy()

                    if chunk.empty:
                        continue

                    # Redaction is applied to complaint narratives only.
                    # It is preliminary regex-based filtering, not comprehensive anonymization.

                    # Redact retained narratives.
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
                        temp_output_path,
                        mode="w" if first_chunk else "a",
                        header=first_chunk,
                        index=False,
                        encoding="utf-8",
                    )

                    retained_rows += len(chunk)
                    first_chunk = False

        if retained_rows == 0:
            raise ValueError(
                "No complaints with non-empty narratives "
                "were retained. Output was not replaced."
            )

        # Replace the previous output only after successful processing.
        temp_output_path.replace(OUTPUT_PATH)

    finally:
        # Remove an incomplete temporary file if processing failed.
        if temp_output_path.exists():
            temp_output_path.unlink()

    print(f"Input rows scanned: {total_rows:,}")
    print(f"Rows retained: {retained_rows:,}")

    print(
        "Rows excluded for empty narratives: "
        f"{total_rows - retained_rows:,}"
    )

    print("\nActual replacements performed:")

    for key, count in redaction_counts.items():
        print(f"{key}: {count:,}")

    print(
        "\nOutput saved to: "
        f"{OUTPUT_PATH.relative_to(PROJECT_ROOT)}"
    )


if __name__ == "__main__":
    main()