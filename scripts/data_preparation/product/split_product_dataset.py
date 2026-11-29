from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "product" / "product_classification.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "product" / "split"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

REQUIRED_COLUMNS = [
    "Consumer complaint narrative",
    "Product"
]

# Validate input file
if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)

missing_columns = [
    column for column in REQUIRED_COLUMNS if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

if df.empty:
    raise ValueError("The input dataset is empty.")

if df["Consumer complaint narrative"].str.strip().eq("").any():
    raise ValueError("Empty complaint narratives found.")

if df["Product"].str.strip().eq("").any():
    raise ValueError("Empty Product labels found.")

# Normalize narratives for duplicate validation
def normalize_narratives(series):
    return (
        series.str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

normalized_narratives = normalize_narratives(df["Consumer complaint narrative"])

if normalized_narratives.duplicated().any():
    raise ValueError("Duplicate normalized narratives found.")

# Ensure every product has enough records for stratification
if (df["Product"].value_counts() < 3).any():
    raise ValueError("A product category has fewer than 3 records for three-way stratification.")

# First split off the test set
train_val_df, test_df = train_test_split(
    df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["Product"]
)

# Then split the remaining data into train and validation sets
relative_validation_size = VALIDATION_SIZE / (1 - TEST_SIZE)
train_df, validation_df = train_test_split(
    train_val_df, test_size=relative_validation_size,
    random_state=RANDOM_STATE, stratify=train_val_df["Product"]
)

original_categories = set(df["Product"].unique())

for split_name, split_df in [
    ("training", train_df),
    ("validation", validation_df),
    ("testing", test_df),
]:
    if set(split_df["Product"].unique()) != original_categories:
        raise ValueError(f"Not all Product categories are present in the {split_name} split.")
    if split_df.columns.tolist() != REQUIRED_COLUMNS:
        raise ValueError(f"Unexpected columns in {split_name} split.")

    if split_df[REQUIRED_COLUMNS].apply(
        lambda column: column.str.strip().eq("")
    ).any().any():
        raise ValueError(f"Blank values found in {split_name} split.")

# Validate split sizes
if len(train_df) + len(validation_df) + len(test_df) != len(df):
    raise ValueError("Split sizes do not add up to the original dataset.")

if train_df.empty or validation_df.empty or test_df.empty:
    raise ValueError("One or more splits are empty.")

# Check normalized narrative overlap
train_narratives = set(
    normalize_narratives(train_df["Consumer complaint narrative"])
)

validation_narratives = set(
    normalize_narratives(validation_df["Consumer complaint narrative"])
)

test_narratives = set(
    normalize_narratives(test_df["Consumer complaint narrative"])
)

overlap_train_val = train_narratives.intersection(validation_narratives)
overlap_train_test = train_narratives.intersection(test_narratives)
overlap_val_test = validation_narratives.intersection(test_narratives)

if overlap_train_val or overlap_train_test or overlap_val_test:
    raise ValueError("Normalized narrative overlap detected between splits.")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
validation_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

print("Data split summary:")

print(f"Total samples: {len(df):,}")
print(f"Train set: {len(train_df):,} samples")
print(f"Validation set: {len(validation_df):,} samples")
print(f"Test set: {len(test_df):,} samples")

print("\nProduct distribution in each set (%):")

for set_name, set_df in [
    ("Train", train_df), ("Validation", validation_df), ("Test", test_df)
]:
    print(f"\n{set_name} set:")

    print((set_df["Product"].value_counts(normalize=True) * 100)
          .round(2).sort_index().to_string())

# Print overlap validation
print("\n=== Narrative Overlap Check ===")

print(f"Train-Validation overlap: {len(overlap_train_val)}")
print(f"Train-Test overlap: {len(overlap_train_test)}")
print(f"Validation-Test overlap: {len(overlap_val_test)}")

print("\nAll validation checks passed.")

print("\nSplits saved to:", OUTPUT_DIR)
