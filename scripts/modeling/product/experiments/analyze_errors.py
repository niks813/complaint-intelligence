from pathlib import Path

import joblib
import textwrap
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "product" / "split"

MODEL_DIR = PROJECT_ROOT / "models" / "product"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Product"

VALIDATION_PATH = DATA_DIR / "validation.csv"

BASELINE_MODEL_PATH = MODEL_DIR / "baseline_tfidf_logreg.joblib"

WEIGHTED_MODEL_PATH = MODEL_DIR / "experiments" / "weighted_tfidf_logreg.joblib"

# Check that required files exist
required_files = [VALIDATION_PATH, BASELINE_MODEL_PATH, WEIGHTED_MODEL_PATH]

for file_path in required_files:
    if not file_path.is_file():
        raise FileNotFoundError(f"Required file not found: {file_path}")

# Load the validation data
val_df = pd.read_csv(
    VALIDATION_PATH,
    dtype=str,
    keep_default_na=False,
)

if val_df.empty:
    raise ValueError("Validation dataset is empty.")

required_columns = [TEXT_COLUMN, TARGET_COLUMN]

for column in required_columns:
    if column not in val_df.columns:
        raise ValueError(f"Missing column in validation data: {column}")

# Load the models
baseline_model = joblib.load(BASELINE_MODEL_PATH)
weighted_model = joblib.load(WEIGHTED_MODEL_PATH)

print("Loaded models and validation data successfully.")
print(f"Validation data records: {len(val_df)}")

X_val = val_df[TEXT_COLUMN]
y_val = val_df[TARGET_COLUMN]

# Make predictions using both models
baseline_predictions = baseline_model.predict(X_val)
weighted_predictions = weighted_model.predict(X_val)

print("Predictions made successfully.")

# Create a DataFrame to compare predictions
comparison_df = pd.DataFrame({
    "Narrative": X_val,
    "Actual Product": y_val,
    "Baseline Prediction": baseline_predictions,
    "Weighted Prediction": weighted_predictions
})

# Add columns to indicate whether each prediction was correct
comparison_df["Baseline Correct"] = comparison_df["Actual Product"] == comparison_df["Baseline Prediction"]

comparison_df["Weighted Correct"] = comparison_df["Actual Product"] == comparison_df["Weighted Prediction"]

print("\n===Prediction Comparison===")
print(comparison_df.head(5))

print("\n Dataframe shape:", comparison_df.shape)

# Add a column to summarize the prediction results
comparison_df["result"] = "Both correct"

comparison_df.loc[
    (comparison_df["Baseline Correct"] & ~comparison_df["Weighted Correct"]),
    "result"
] = "Baseline correct, Weighted incorrect"

comparison_df.loc[
    (~comparison_df["Baseline Correct"] & comparison_df["Weighted Correct"]),
    "result"
] = "Baseline incorrect, Weighted correct"

comparison_df.loc[
    (~comparison_df["Baseline Correct"] & ~comparison_df["Weighted Correct"]),
    "result"
] = "Both incorrect"

print("\n===Prediction Results Summary===")
print(comparison_df["result"].value_counts())
print(comparison_df["result"].value_counts(normalize=True) * 100)

# Analyze the distribution of actual products and predictions for shared errors
both_wrong = comparison_df[comparison_df["result"] == "Both incorrect"].copy()

print("\n===Actual product distribution among shared errors===")
print(both_wrong["Actual Product"].value_counts())

print("\n===Baseline model predictions for shared errors===")
print(both_wrong["Baseline Prediction"].value_counts())

print("\n===Weighted model predictions for shared errors===")
print(both_wrong["Weighted Prediction"].value_counts())

# Analyze the most common errors for both models

baseline_errors = (
    both_wrong.groupby(["Actual Product", "Baseline Prediction"])
    .size()
    .sort_values(ascending=False)
)

weighted_errors = (
    both_wrong.groupby(["Actual Product", "Weighted Prediction"])
    .size()
    .sort_values(ascending=False)
)

print("\n===Top 10 Baseline model errors (Actual Product vs Baseline Prediction)===")
print(baseline_errors.head(10))

print("\n===Top 10 Weighted model errors (Actual Product vs Weighted Prediction)===")
print(weighted_errors.head(10))

# Analyze specific examples of shared errors between the two models

examples = both_wrong[
    (
        (both_wrong["Actual Product"] == "Credit reporting, credit repair services, or other personal consumer reports")
        & (both_wrong["Baseline Prediction"] == "Debt collection")
    )
    |
    (
        (both_wrong["Actual Product"] == "Debt collection")
        & (both_wrong["Baseline Prediction"] == "Credit reporting, credit repair services, or other personal consumer reports")
    )
]

print("\nNumber of examples:", len(examples))

print("\n=== Misclassified Complaint Examples ===")

for index, row in examples.head(5).iterrows():

    print("\n" + "=" * 90)
    print(f"Example: {index}")
    print(f"Actual Product: {row["Actual Product"]}")
    print(f"Baseline Prediction: {row["Baseline Prediction"]}")
    print(f"Weighted Prediction: {row["Weighted Prediction"]}")

    print("\nComplaint Narrative:")

    narrative = row["Narrative"]

    wrapped_text = textwrap.fill(
        narrative,
        width=80,
        break_long_words=False,
        break_on_hyphens=False
    )

    print(wrapped_text)

# Complaints corrected by the weighted model but misclassified by the baseline model
weighted_improvements = comparison_df[
    (~comparison_df["Baseline Correct"])
    & (comparison_df["Weighted Correct"])
].copy()

print("\nNumber of corrected complaints:", len(weighted_improvements))

for index, row in weighted_improvements.head(5).iterrows():

    print("\n" + "=" * 90)
    print(f"Example: {index}")
    print(f"Actual Product: {row["Actual Product"]}")
    print(f"Baseline Prediction: {row["Baseline Prediction"]}")
    print(f"Weighted Prediction: {row["Weighted Prediction"]}")

    print("\nComplaint Narrative:")

    narrative = row["Narrative"]

    print(
        textwrap.fill(
            narrative,
            width=80,
            break_long_words=False,
            break_on_hyphens=False
        )
    )