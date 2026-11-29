from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "complaints_cleaned.csv"
OUTPUT_PATH = PROJECT_ROOT / "reports" / "label_analysis"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    DATA_PATH,
    usecols=["Product", "Issue", "Sub-issue"],
    dtype=str,
    keep_default_na=False,
)

for column in ["Product", "Issue", "Sub-issue"]:
    df[column] = df[column].str.strip()

for column in ["Product", "Issue", "Sub-issue"]:
    counts = df[column].value_counts()

    print(f"\n=== {column}: Class Distribution ===")
    print(f"Number of classes: {len(counts)}")
    print(f"Smallest class: {counts.min():,}")
    print(f"Largest class: {counts.max():,}")
    print(f"Classes with fewer than 100 examples: {(counts < 100).sum()}")
    print(f"Classes with fewer than 500 examples: {(counts < 500).sum()}")
    print("\n10 least frequent classes:")
    print(counts.tail(10).sort_values().to_string())

    counts.rename_axis(column).reset_index(name="count").to_csv(
        OUTPUT_PATH / f"{column.lower().replace(' ', '_')}_counts.csv",
        index=False,
    )

print("\nLabel counts saved to:", OUTPUT_PATH)
