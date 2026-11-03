import zipfile
from pathlib import Path
from collections import Counter
import pandas as pd

zip_path = Path(
    "data/raw/CCDB_Export_2_May_2018_through_April_2021.zip"
)

columns_to_check = [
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

placeholders = {
    "", "n/a", "na", "null", "none", "unknown",
    "not provided", "not available", "nan"
}

counts = {col: Counter() for col in columns_to_check}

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
            for col in columns_to_check:
                values = chunk[col].str.strip().str.lower()
                matched = values[values.isin(placeholders)]
                counts[col].update(matched.value_counts().to_dict())

print("Placeholder counts by column:")

for col, counter in counts.items():
    total = sum(counter.values())
    print(f"\n{col}: {total:,}")
    for value, count in counter.most_common():
        label = value if value else "<empty string>"
        print(f"  {label}: {count:,}")
