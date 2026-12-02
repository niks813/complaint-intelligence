from pathlib import Path

import pandas as pd


# Project paths and configuration

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "complaints_cleaned.csv"

OUTPUTS = {
    "Issue": (PROJECT_ROOT / "data" / "processed" / "issue" / "issue_classification.csv"),
    "Sub-issue": (PROJECT_ROOT / "data" / "processed" / "sub_issue" / "sub_issue_classification.csv")
}


# Dataset preparation function

def prepare_classification_dataset(target_column, output_path):

    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {DATA_PATH}")

    print("\n" + "=" * 65)
    print(f"Preparing {target_column} classification dataset")
    print("=" * 65)

    # Validate required columns before loading
    required_columns = [
        "Consumer complaint narrative",
        target_column,
    ]

    available_columns = set(pd.read_csv(DATA_PATH, nrows=0).columns)

    missing_columns = [
        column for column in required_columns
        if column not in available_columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns in source dataset: "
            f"{sorted(missing_columns)}"
        )

    # Load only the columns required for this task
    df = pd.read_csv(
        DATA_PATH,
        usecols=list(required_columns),
        dtype=str,
        keep_default_na=False,
    )

    # Validate loaded dataset
    if df.empty:
        raise ValueError(f"Source dataset contains no records for {target_column}.")

    original_rows = len(df)

    print(f"Original records: {original_rows:,}")

    # Remove rows with missing target labels
    missing_mask = df[target_column].str.strip().eq("")
    missing_rows = int(missing_mask.sum())

    df = df.loc[~missing_mask].copy()

    print(f"Rows with missing labels removed: {missing_rows:,}")

    # Normalize narratives for duplicate and conflict detection
    df["normalized_narrative"] = (
        df["Consumer complaint narrative"]
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # Remove empty narratives, if any
    empty_narrative_mask = df["normalized_narrative"].eq("")
    empty_narrative_rows = int(empty_narrative_mask.sum())

    df = df.loc[~empty_narrative_mask].copy()

    print(f"Rows with empty narratives removed: {empty_narrative_rows:,}")

    # Identify narratives associated with multiple target labels
    labels_per_narrative = (df.groupby("normalized_narrative")[target_column].nunique())

    conflicting_narratives = labels_per_narrative[labels_per_narrative > 1].index

    conflict_mask = df["normalized_narrative"].isin(conflicting_narratives)

    conflicting_rows_removed = int(conflict_mask.sum())

    df = df.loc[~conflict_mask].copy()

    print(f"Conflicting narrative groups: {len(conflicting_narratives):,}")
    print(f"Rows removed due to conflicts: {conflicting_rows_removed:,}")

    # Remove duplicate normalized narratives
    rows_before_deduplication = len(df)

    df = df.drop_duplicates(subset="normalized_narrative", keep="first").copy()

    duplicate_rows_removed = (rows_before_deduplication - len(df))

    print(f"Duplicate rows removed: {duplicate_rows_removed:,}")

    # Keep only original narrative and target label
    model_df = df[["Consumer complaint narrative", target_column]].copy()

    # Validate the resulting dataset
    if model_df.empty:
        raise ValueError(f"Prepared {target_column} dataset is empty.")

    if model_df["Consumer complaint narrative"].str.strip().eq("").any():
        raise ValueError("Empty narratives remain in the prepared dataset.")

    if model_df[target_column].str.strip().eq("").any():
        raise ValueError(f"Empty {target_column} labels remain.")

    normalized_check = (
        model_df["Consumer complaint narrative"]
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    if normalized_check.duplicated().any():
        raise ValueError("Duplicate normalized narratives remain.")

    labels_per_narrative = (
        model_df.assign(normalized_narrative=normalized_check)
        .groupby("normalized_narrative")[target_column]
        .nunique()
    )

    if labels_per_narrative.gt(1).any():
        raise ValueError("Conflicting target labels remain.")

    # Create output directory and save
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_df.to_csv(output_path, index=False)

    # Display final dataset information
    print("\nFinal dataset summary")
    print("-" * 45)

    print(f"Final records: {len(model_df):,}")
    print(f"Records removed overall: {original_rows - len(model_df):,}")
    print(f"Unique {target_column} categories: {model_df[target_column].nunique():,}")

    print("\nTop 10 categories:")

    print(model_df[target_column].value_counts().head(10).to_string())

    print(
    "\nSaved to: "
    f"{output_path.relative_to(PROJECT_ROOT)}"
    )


# Prepare both datasets independently

if __name__ == "__main__":

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}"
        )

    for target_column, output_path in OUTPUTS.items():
        prepare_classification_dataset(
            target_column,
            output_path,
        )

    print("\n" + "=" * 65)
    print("Both classification datasets prepared successfully.")
    print("=" * 65)