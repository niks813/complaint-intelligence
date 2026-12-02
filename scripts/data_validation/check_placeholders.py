import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "CCDB_Export_2_May_2018_through_April_2021.zip"

CHUNK_SIZE = 20_000

COLUMNS_TO_CHECK = [
    "Date received",
    "Sub-product",
    "Sub-issue",
    "Company public response",
    "State",
    "ZIP code",
    "Tags",
    "Date sent to company",
    "Company response to consumer",
    "Timely response?",
]

# Candidate missing-value and placeholder strings.
# These are inspected, not automatically treated as missing in every context.
PLACEHOLDERS = {
    "",
    "n/a",
    "na",
    "null",
    "none",
    "unknown",
    "not provided",
    "not available",
    "nan",
}


def inspect_placeholders():
    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            "Raw dataset not found. "
            "Place the CFPB ZIP archive in data/raw/."
        )

    counts = {
        column: Counter()
        for column in COLUMNS_TO_CHECK
    }

    with zipfile.ZipFile(ZIP_PATH) as archive:
        csv_files = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if not csv_files:
            raise ValueError("No CSV file found inside the ZIP archive.")

        with archive.open(csv_files[0]) as file:
            for chunk in pd.read_csv(
                file,
                chunksize=CHUNK_SIZE,
                dtype=str,
                keep_default_na=False,
            ):
                missing_columns = set(COLUMNS_TO_CHECK) - set(chunk.columns)

                if missing_columns:
                    raise ValueError(
                        f"Missing expected columns: {sorted(missing_columns)}"
                    )

                for column in COLUMNS_TO_CHECK:
                    values = chunk[column].str.strip().str.lower()

                    matched = values[values.isin(PLACEHOLDERS)]

                    counts[column].update(matched.value_counts().to_dict())

    print("Placeholder counts by column:")

    for column, counter in counts.items():
        total = sum(counter.values())

        print(f"\n{column}: {total:,}")

        for value, count in counter.most_common():
            label = value if value else "<empty string>"
            print(f"  {label}: {count:,}")


def main():
    inspect_placeholders()


if __name__ == "__main__":
    main()