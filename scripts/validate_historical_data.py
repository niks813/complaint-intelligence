import re
import zipfile
from pathlib import Path
import pandas as pd

zip_path = Path("data/raw/CCDB_Export_2_May_2018_through_April_2021.zip")

patterns = {
    "Email-like strings": r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
    "US phone-like strings": (
        r"(?<!\w)(?:\+?1[-.\s]?)?"
        r"\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
    ),
    "US SSN-like strings": r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)",
    "Long numeric sequences": r"(?<!\d)(?:\d[ -]?){9,18}(?!\d)",
}

total_rows = 0
narrative_count = 0
pattern_counts = {name: 0 for name in patterns}
missing_counts = {}

with zipfile.ZipFile(zip_path) as archive:
    csv_name = next(
        name for name in archive.namelist()
        if name.lower().endswith(".csv")
    )

    with archive.open(csv_name) as file:
        for chunk in pd.read_csv(
            file,
            chunksize=20_000,
            dtype=str,
            keep_default_na=False,
        ):
            total_rows += len(chunk)

            for column in chunk.columns:
                missing = int(
                    chunk[column].str.strip().eq("").sum()
                )
                missing_counts[column] = (
                    missing_counts.get(column, 0) + missing
                )

            narratives = chunk[
                "Consumer complaint narrative"
            ].str.strip()

            narratives = narratives[narratives.ne("")]
            narrative_count += len(narratives)

            for label, pattern in patterns.items():
                pattern_counts[label] += int(
                    narratives.str.contains(
                        pattern,
                        regex=True,
                        na=False,
                    ).sum()
                )

print(f"Total rows: {total_rows:,}")
print(f"Non-empty narratives: {narrative_count:,}")

print("\nEmpty values per column:")
for column, count in missing_counts.items():
    print(f"{column}: {count:,}")

print("\nNarratives matching common sensitive-data patterns:")
for label, count in pattern_counts.items():
    print(f"{label}: {count:,}")
