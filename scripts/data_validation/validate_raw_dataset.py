import zipfile
from pathlib import Path

import pandas as pd

from src.preprocessing.pii_patterns import PII_PATTERNS


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "CCDB_Export_2_May_2018_through_April_2021.zip"

CHUNK_SIZE = 20_000

NARRATIVE_COLUMN = "Consumer complaint narrative"

PATTERN_LABELS = {
    "Email-like strings": "email",
    "US phone-like strings": "phone",
    "US SSN-like strings": "ssn",
    "Long numeric sequences": "long_number",
}


def validate_raw_dataset():
    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {ZIP_PATH}"
        )

    total_rows = 0
    narrative_count = 0

    pattern_counts = {
        label: 0
        for label in PATTERN_LABELS
    }

    missing_counts = {}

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

            for chunk in pd.read_csv(
                file,
                chunksize=CHUNK_SIZE,
                dtype=str,
                keep_default_na=False,
            ):
                if NARRATIVE_COLUMN not in chunk.columns:
                    raise ValueError(
                        f"Required column not found: "
                        f"{NARRATIVE_COLUMN}"
                    )

                total_rows += len(chunk)

                # Count empty values across all columns.
                for column in chunk.columns:
                    missing = int(chunk[column].str.strip().eq("").sum())

                    missing_counts[column] = (missing_counts.get(column, 0) + missing)

                # Keep only non-empty narratives for PII checks.
                narratives = (chunk[NARRATIVE_COLUMN].str.strip())

                narratives = narratives[narratives.ne("")]

                narrative_count += len(narratives)

                # Count narratives matching each shared PII pattern.
                for label, pattern_key in PATTERN_LABELS.items():

                    pattern = PII_PATTERNS[pattern_key]

                    matches = narratives.str.contains(
                        pattern,
                        regex=True,
                        na=False,
                    )

                    pattern_counts[label] += int(matches.sum())

    print(f"Dataset: {ZIP_PATH.name}")
    print(f"Total rows: {total_rows:,}")
    print(f"Non-empty narratives: {narrative_count:,}")

    coverage = (
        narrative_count / total_rows * 100
        if total_rows
        else 0
    )

    print(f"Narrative coverage: {coverage:.2f}%")

    print("\nEmpty values per column:")

    for column, count in missing_counts.items():
        print(f"{column}: {count:,}")

    print("\nNarratives matching common sensitive-data patterns:")

    for label, count in pattern_counts.items():
        percentage = (
            count / narrative_count * 100
            if narrative_count
            else 0
        )

        print(
            f"{label}: {count:,} "
            f"({percentage:.4f}% of non-empty narratives)"
        )

    print(
        "\nNote: Counts represent narratives containing at least "
        "one match, not individual occurrences or replacements."
    )

    print("Regex-based checks are not comprehensive PII detection.")


def main():
    validate_raw_dataset()


if __name__ == "__main__":
    main()