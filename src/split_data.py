from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/processed/product_classification.csv")
OUTPUT_DIR = Path("data/processed/split")

RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

df = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)

#first split off the test set
train_val_df, test_df = train_test_split(
    df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["Product"]
)

#then split the remaining data into train and validation sets
relative_validation_size = VALIDATION_SIZE / (1 - TEST_SIZE)
train_df, validation_df = train_test_split(
    train_val_df, test_size=relative_validation_size,
    random_state=RANDOM_STATE, stratify=train_val_df["Product"]
)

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

print("\nNarrative overlap check:")

train_narratives = set(train_df["Consumer complaint narrative"])
validation_narratives = set(validation_df["Consumer complaint narrative"])
test_narratives = set(test_df["Consumer complaint narrative"])

overlap_train_val = train_narratives.intersection(validation_narratives)
overlap_train_test = train_narratives.intersection(test_narratives)
overlap_val_test = validation_narratives.intersection(test_narratives)

print(f"Overlap between train and validation sets: {len(overlap_train_val)} samples")
print(f"Overlap between train and test sets: {len(overlap_train_test)} samples")
print(f"Overlap between validation and test sets: {len(overlap_val_test)} samples")

print("\nNarrative overlap details:")
if overlap_train_val:
    print(f"\nTrain-Validation overlap ({len(overlap_train_val)} samples):")
    for narrative in overlap_train_val:
        print(f"- {narrative}")
if overlap_train_test:
    print(f"\nTrain-Test overlap ({len(overlap_train_test)} samples):")
    for narrative in overlap_train_test:
        print(f"- {narrative}")
if overlap_val_test:
    print(f"\nValidation-Test overlap ({len(overlap_val_test)} samples):")
    for narrative in overlap_val_test:
        print(f"- {narrative}")

print("\nSplits saved to:", OUTPUT_DIR)
