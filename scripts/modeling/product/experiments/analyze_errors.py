from pathlib import Path

import joblib
import pandas as pd


# PATHS AND CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "product" / "split"

MODEL_DIR = PROJECT_ROOT / "models" / "product"

REPORT_DIR = PROJECT_ROOT / "reports" / "product_classification" / "error_analysis"

VALIDATION_PATH = DATA_DIR / "validation.csv"

BASELINE_MODEL_PATH = MODEL_DIR / "baseline_tfidf_logreg.joblib"

WEIGHTED_MODEL_PATH = MODEL_DIR / "experiments" / "weighted_tfidf_logreg.joblib"

SUMMARY_PATH = REPORT_DIR / "model_error_summary.csv"

SHARED_ERRORS_PATH = REPORT_DIR / "top_shared_errors.csv"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Product"


# VALIDATE INPUT FILES

required_files = [
    VALIDATION_PATH,
    BASELINE_MODEL_PATH,
    WEIGHTED_MODEL_PATH,
]

for file_path in required_files:
    if not file_path.is_file():
        raise FileNotFoundError(f"Required file not found: {file_path}")


# LOAD VALIDATION DATA

print("Loading validation data...")

val_df = pd.read_csv(
    VALIDATION_PATH,
    dtype=str,
    keep_default_na=False,
)

if val_df.empty:
    raise ValueError("Validation dataset is empty.")

for column in [TEXT_COLUMN, TARGET_COLUMN]:
    if column not in val_df.columns:
        raise ValueError(f"Missing required validation column: {column}")

if val_df[TEXT_COLUMN].str.strip().eq("").any():
    raise ValueError("Validation data contains empty narratives.")

if val_df[TARGET_COLUMN].str.strip().eq("").any():
    raise ValueError("Validation data contains empty Product labels.")


X_val = val_df[TEXT_COLUMN]
y_val = val_df[TARGET_COLUMN]


# LOAD SAVED MODELS

print("Loading saved models...")

baseline_model = joblib.load(BASELINE_MODEL_PATH)

weighted_model = joblib.load(WEIGHTED_MODEL_PATH)

print("Models loaded successfully.")


# GENERATE PREDICTIONS

print("\nGenerating predictions...")

baseline_predictions = baseline_model.predict(X_val)

weighted_predictions = weighted_model.predict(X_val)

print("Predictions generated successfully.")


# COMPARE MODEL PREDICTIONS

comparison_df = pd.DataFrame({
    "Actual Product": y_val,
    "Baseline Prediction": baseline_predictions,
    "Weighted Prediction": weighted_predictions,
})

comparison_df["Baseline Correct"] = comparison_df["Actual Product"] == comparison_df["Baseline Prediction"]

comparison_df["Weighted Correct"] = comparison_df["Actual Product"] == comparison_df["Weighted Prediction"]


# SUMMARIZE PREDICTION RESULTS

total_records = len(comparison_df)

baseline_correct = comparison_df["Baseline Correct"]
baseline_incorrect = ~baseline_correct

weighted_correct = comparison_df["Weighted Correct"]
weighted_incorrect = ~weighted_correct

both_correct = baseline_correct & weighted_correct

baseline_only_correct = baseline_correct & weighted_incorrect

weighted_only_correct = baseline_incorrect & weighted_correct

both_incorrect = baseline_incorrect & weighted_incorrect

summary_results = {
    "Both correct": both_correct.sum(),
    "Baseline correct, Weighted incorrect": baseline_only_correct.sum(),
    "Baseline incorrect, Weighted correct": weighted_only_correct.sum(),
    "Both incorrect": both_incorrect.sum(),
}

# Verify that every validation record belongs to exactly one group.
if sum(summary_results.values()) != total_records:
    raise ValueError(
        "Prediction summary counts do not add up to "
        "the total validation records."
    )

summary_df = pd.DataFrame([
    {
        "Result": result,
        "Count": int(count),
        "Percentage": count / total_records * 100,
    }
    for result, count in summary_results.items()
])

summary_df = pd.concat(
    [
        pd.DataFrame([{
            "Result": "Total validation records",
            "Count": total_records,
            "Percentage": 100.0,
        }]),
        summary_df,
    ],
    ignore_index=True,
)


# ANALYZE SHARED ERRORS

both_wrong_df = comparison_df.loc[both_incorrect].copy()

shared_error_columns = [
    "Actual Product",
    "Baseline Prediction",
    "Weighted Prediction",
    "Count",
]

if both_wrong_df.empty:
    shared_errors_df = pd.DataFrame(columns=shared_error_columns)
else:
    shared_errors_df = (
        both_wrong_df
        .groupby([
            "Actual Product",
            "Baseline Prediction",
            "Weighted Prediction",
        ])
        .size()
        .reset_index(name="Count")
        .sort_values(by="Count", ascending=False)
        .reset_index(drop=True)
    )


# SAVE REPORTS

REPORT_DIR.mkdir(parents=True, exist_ok=True)

summary_df.to_csv(SUMMARY_PATH, index=False)

shared_errors_df.to_csv(SHARED_ERRORS_PATH, index=False)


# DISPLAY RESULTS

print("\nMODEL ERROR SUMMARY")
print("=" * 75)

print(summary_df.to_string(index=False, float_format=lambda value: f"{value:.2f}"))

print("\nTOP 10 SHARED ERROR PATTERNS")
print("=" * 75)

if shared_errors_df.empty:
    print("No shared errors found.")
else:
    print(shared_errors_df.head(10).to_string(index=False))

print("\nREPORTS SAVED")
print("=" * 75)

print(f"Model error summary: {SUMMARY_PATH}")
print(f"Top shared errors:   {SHARED_ERRORS_PATH}")

print("\nError analysis completed successfully.")