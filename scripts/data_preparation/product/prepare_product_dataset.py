from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "complaints_cleaned.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "product" / "product_classification.csv"

if not DATA_PATH.is_file():
    raise FileNotFoundError(f"File not found: {DATA_PATH}")

df = pd.read_csv(
    DATA_PATH,
    usecols=["Consumer complaint narrative", "Product"],
    dtype=str,
    keep_default_na=False,
)

# Validate required fields.
if df.empty:
    raise ValueError("Source dataset is empty.")

if df["Consumer complaint narrative"].str.strip().eq("").any():
    raise ValueError("Missing or blank complaint narratives found.")

if df["Product"].str.strip().eq("").any():
    raise ValueError("Missing or blank Product labels found.")

original_rows = len(df)

# Normalize text only for duplicate detection.
df["normalized_narrative"] = (
    df["Consumer complaint narrative"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

if df["normalized_narrative"].eq("").any():
    raise ValueError("Empty normalized narratives found.")

# Identify narratives associated with multiple product labels.
labels_per_narrative = df.groupby("normalized_narrative")["Product"].nunique()

conflicting_narratives = labels_per_narrative[labels_per_narrative > 1].index

conflict_mask = df["normalized_narrative"].isin(conflicting_narratives)

conflicting_rows_removed = int(conflict_mask.sum())
df = df.loc[~conflict_mask].copy()

# Keep one record per normalized narrative.
# The original narrative is retained as the model input.
rows_before_deduplication = len(df)

df = df.drop_duplicates(subset="normalized_narrative", keep="first").copy()

duplicate_rows_removed = rows_before_deduplication - len(df)

# Validate the resulting dataset.
if df["normalized_narrative"].duplicated().any():
    raise ValueError("Duplicate normalized narratives remain.")

remaining_label_counts = df.groupby("normalized_narrative")["Product"].nunique()

if (remaining_label_counts > 1).any():
    raise ValueError("Conflicting Product labels remain.")

if df["Consumer complaint narrative"].str.strip().eq("").any():
    raise ValueError("Empty complaint narratives found.")

# Save only the model input and target.
model_df = df[["Consumer complaint narrative", "Product"]].copy()

if model_df.columns.tolist() != [
    "Consumer complaint narrative",
    "Product",
]:
    raise ValueError("Unexpected columns in modeling dataset.")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
model_df.to_csv(OUTPUT_PATH, index=False)

print("=== Modeling Dataset Preparation ===")
print(f"Original rows: {original_rows:,}")
print(f"Rows removed for conflicting labels: {conflicting_rows_removed:,}")
print(f"Additional duplicate rows removed: {duplicate_rows_removed:,}")
print(f"Final unique narratives: {len(model_df):,}")
print(f"Unique product classes: {model_df['Product'].nunique()}")

print("\nProduct distribution:")
print(model_df["Product"].value_counts().to_string())
print(
    "\nSaved to: "
    f"{OUTPUT_PATH.relative_to(PROJECT_ROOT)}"
)