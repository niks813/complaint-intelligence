from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "complaints_cleaned.csv"

if not DATA_PATH.is_file():
    raise FileNotFoundError(f"File not found: {DATA_PATH}")

df = pd.read_csv(
    DATA_PATH,
    usecols=["Consumer complaint narrative", "Product"],
    dtype=str,
    keep_default_na=False,
)

# Normalize whitespace and capitalization for duplicate detection.
df["normalized_narrative"] = (
    df["Consumer complaint narrative"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Identify all records belonging to duplicate narrative groups.
duplicate_mask = df["normalized_narrative"].duplicated(keep=False)
duplicate_rows = df.loc[duplicate_mask]

# Count the number of duplicate groups.
narrative_counts = df["normalized_narrative"].value_counts()
duplicate_groups = narrative_counts[narrative_counts > 1]

# Check whether identical narratives have conflicting Product labels.
label_counts = duplicate_rows.groupby("normalized_narrative")["Product"].nunique()

conflicting_groups = label_counts[label_counts > 1]

# Select all records belonging to conflicting groups.
conflicting_rows = df[df["normalized_narrative"].isin(conflicting_groups.index)]

print("=== Narrative Duplicate Analysis ===")
print(f"Total records: {len(df):,}")
print(f"Unique normalized narratives: {df['normalized_narrative'].nunique():,}")
print(f"Duplicate narrative groups: {len(duplicate_groups):,}")
print(
    "Records belonging to duplicate narrative groups:",
    f"{duplicate_mask.sum():,}",
)
print(
    "Duplicate groups with conflicting Product labels:",
    f"{len(conflicting_groups):,}",
)
print(
    "Rows belonging to conflicting groups:",
    f"{len(conflicting_rows):,}",
)

if not conflicting_groups.empty:
    print("\n=== Examples of Conflicting Groups ===")

    examples = (
        conflicting_rows[
            conflicting_rows["normalized_narrative"].isin(
                conflicting_groups.index[:5]
            )
        ]
        .groupby("normalized_narrative")["Product"]
        .agg(lambda labels: sorted(set(labels)))
    )

    print(examples.to_string())

    print("\n=== Product Distribution Among Conflicting Rows ===")
    print(conflicting_rows["Product"].value_counts().to_string())

    print("\n=== Distinct Product Labels Per Conflicting Group ===")
    print(
        conflicting_groups.value_counts()
        .sort_index()
        .to_string()
    )
else:
    print("\nNo conflicting Product labels found.")


print("\nDuplicate check completed.")
