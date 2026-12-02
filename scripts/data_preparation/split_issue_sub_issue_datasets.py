from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# Configuration

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "issue": {
        "input": (PROJECT_ROOT / "data" / "processed" / "issue" / "issue_classification.csv"),
        "target": "Issue"
    },
    "sub_issue": {
        "input": (PROJECT_ROOT / "data" / "processed" / "sub_issue" / "sub_issue_classification.csv"),
        "target": "Sub-issue"
    },
}

RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15
MINIMUM_SAMPLES = 5


# Dataset splitting function

def split_dataset(dataset_name, input_path, target_column):

    print("\n" + "=" * 65)
    print(f"Preparing {dataset_name.upper()} dataset")
    print("=" * 65)

    df = pd.read_csv(
        input_path,
        dtype=str,
        keep_default_na=False,
    )

    required_columns = [
        "Consumer complaint narrative",
        target_column,
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if df.empty:
        raise ValueError(f"The {dataset_name} dataset is empty.")

    if df[list(required_columns)].apply(
        lambda column: column.str.strip().eq("")
    ).any().any():
        raise ValueError(f"Empty narratives or target labels found in {dataset_name} dataset.")

    print(f"Original records: {len(df):,}")

    # Identify rare categories
    category_counts = df[target_column].value_counts()

    rare_categories = category_counts[category_counts < MINIMUM_SAMPLES]

    print(f"Original categories: {len(category_counts)}")
    print(f"Rare categories excluded: {len(rare_categories)}")

    if not rare_categories.empty:
        print("\nExcluded categories:")
        print(rare_categories.to_string())

    # Remove rare categories from modeling dataset
    df = df[~df[target_column].isin(rare_categories.index)].copy()

    if df.empty:
        raise ValueError(
            f"No records remain after removing rare categories "
            f"from {dataset_name}."
        )

    print(f"\nRecords retained: {len(df):,}")
    print(f"Categories retained: {df[target_column].nunique()}")

    # Save filtered modeling dataset separately
    modeling_path = PROJECT_ROOT / "data" / "processed" / dataset_name / f"{dataset_name}_modeling.csv"

    modeling_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(modeling_path, index=False)

    # Separate features and target
    X = df["Consumer complaint narrative"]
    y = df[target_column]

    # First split: 70% training, 30% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=TEST_SIZE + VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Second split: 15% validation, 15% testing
    relative_test_size = TEST_SIZE / (TEST_SIZE + VALIDATION_SIZE)

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    # Build split DataFrames
    train_df = pd.DataFrame({
        "Consumer complaint narrative": X_train,
        target_column: y_train,
    })

    val_df = pd.DataFrame({
        "Consumer complaint narrative": X_val,
        target_column: y_val,
    })

    test_df = pd.DataFrame({
        "Consumer complaint narrative": X_test,
        target_column: y_test,
    })

    expected_columns = ["Consumer complaint narrative", target_column]

    for split_name, split_df in [
        ("training", train_df),
        ("validation", val_df),
        ("testing", test_df),
    ]:
        if split_df.empty:
            raise ValueError(f"{split_name} split is empty.")

        if split_df.columns.tolist() != expected_columns:
            raise ValueError(f"Unexpected columns in {split_name} split.")

        if split_df[expected_columns].apply(
            lambda column: column.str.strip().eq("")
        ).any().any():
            raise ValueError(f"Blank values found in {split_name} split.")

    # Verify split sizes
    if len(train_df) + len(val_df) + len(test_df) != len(df):
        raise ValueError("Split sizes do not match the modeling dataset.")

    # Check normalized narrative overlap
    def normalize_narratives(series):
        return (
            series.str.lower()
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    train_narratives = set(normalize_narratives(train_df["Consumer complaint narrative"]))

    val_narratives = set(normalize_narratives(val_df["Consumer complaint narrative"]))

    test_narratives = set(normalize_narratives(test_df["Consumer complaint narrative"]))

    if not train_narratives.isdisjoint(val_narratives):
        raise ValueError("Narrative leakage between training and validation sets.")

    if not train_narratives.isdisjoint(test_narratives):
        raise ValueError("Narrative leakage between training and test sets.")

    if not val_narratives.isdisjoint(test_narratives):
        raise ValueError("Narrative leakage between validation and test sets.")

    # Verify every retained category exists in all splits
    original_categories = set(y.unique())

    for split_name, split_target in [
        ("training", y_train),
        ("validation", y_val),
        ("testing", y_test),
    ]:
        if set(split_target.unique()) != original_categories:
            raise ValueError(f"Not all retained categories are present in the {split_name} split.")

    # Save splits
    output_dir = PROJECT_ROOT / "data" / "processed" / dataset_name / "split"

    output_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "validation.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    # Display results
    print("\nSplit summary")
    print("-" * 45)

    print(
        f"Training:   {len(train_df):,} "
        f"({len(train_df) / len(df):.2%})"
    )

    print(
        f"Validation: {len(val_df):,} "
        f"({len(val_df) / len(df):.2%})"
    )

    print(
        f"Testing:    {len(test_df):,} "
        f"({len(test_df) / len(df):.2%})"
    )

    print("\nNarrative overlap check: Passed")
    print("All retained categories present in all splits.")

    print(
        "\nModeling dataset saved: "
        f"{modeling_path.relative_to(PROJECT_ROOT)}"
    )

    print(
        "Split files saved: "
        f"{output_dir.relative_to(PROJECT_ROOT)}"
    )


# Process both datasets

if __name__ == "__main__":

    for dataset_name, config in DATASETS.items():

        input_path = config["input"]

        if not input_path.is_file():
            raise FileNotFoundError(f"Dataset not found: {input_path}")

        split_dataset(dataset_name, input_path, config["target"])

    print("\n" + "=" * 65)
    print("Both datasets split successfully.")
    print("=" * 65)