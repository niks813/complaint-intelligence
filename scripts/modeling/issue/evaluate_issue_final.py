import time
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


# Paths

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "issue" / "split" / "test.csv"

MODEL_PATH = PROJECT_ROOT / "models" / "issue" / "final" / "issue_linearsvc_300k_min_df5_c0.5.joblib"

REPORT_DIR = PROJECT_ROOT / "reports" / "issue_classification" / "final_evaluation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Issue"


# VALIDATE INPUT PATHS

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not TEST_PATH.exists():
    raise FileNotFoundError(f"Test dataset not found: {TEST_PATH}")


# LOAD MODEL AND TEST DATA

print("Loading selected Issue model...", flush=True)

pipeline = joblib.load(MODEL_PATH)

print("Loading untouched test dataset...", flush=True)

required_columns = {TEXT_COLUMN, TARGET_COLUMN}

test_columns = pd.read_csv(TEST_PATH, nrows=0).columns

missing_columns = required_columns - set(test_columns)

if missing_columns:
    raise ValueError(
        f"Test dataset is missing required columns: "
        f"{sorted(missing_columns)}"
    )

test_df = pd.read_csv(TEST_PATH)

if test_df.empty:
    raise ValueError("Test dataset is empty.")

# Check missing and blank values.
if test_df[[TEXT_COLUMN, TARGET_COLUMN]].isna().any().any():
    raise ValueError("Test dataset contains missing narratives or Issue labels.")

if test_df[TEXT_COLUMN].astype(str).str.strip().eq("").any():
    raise ValueError("Test dataset contains blank narratives.")

if test_df[TARGET_COLUMN].astype(str).str.strip().eq("").any():
    raise ValueError("Test dataset contains blank Issue labels.")

X_test = test_df[TEXT_COLUMN]
y_test = test_df[TARGET_COLUMN]

print(f"Test samples: {len(X_test):,}")
print(f"Test classes: {y_test.nunique()}")

model_labels = set(pipeline.named_steps["classifier"].classes_)
test_labels = set(y_test.unique())

if model_labels != test_labels:
    raise ValueError("Test-set labels do not match the classes learned by the model.")


# Generate predictions

print("\nGenerating test predictions...", flush=True)

start_time = time.time()

y_pred = pipeline.predict(X_test)

prediction_time = time.time() - start_time

print(f"Prediction time: {prediction_time:.2f} seconds")


# Calculate overall metrics

metrics = {
    "model": "LinearSVC_min_df5_C0.5_unweighted",
    "test_samples": len(y_test),
    "number_of_classes": y_test.nunique(),
    "accuracy": accuracy_score(y_test, y_pred),
    "macro_precision": precision_score( y_test, y_pred, average="macro", zero_division=0),
    "macro_recall": recall_score( y_test, y_pred, average="macro", zero_division=0),
    "macro_f1": f1_score( y_test, y_pred, average="macro", zero_division=0),
    "weighted_precision": precision_score( y_test, y_pred, average="weighted", zero_division=0),
    "weighted_recall": recall_score( y_test, y_pred, average="weighted", zero_division=0),
    "weighted_f1": f1_score( y_test, y_pred, average="weighted", zero_division=0),
    "prediction_time_sec": prediction_time,
}

metrics_df = pd.DataFrame([metrics])

print("\nFINAL ISSUE TEST RESULTS")
print("=" * 60)

for key, value in metrics.items():
    print(f"{key}: {value}")


# Classification report

labels = pipeline.named_steps["classifier"].classes_

report = classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)

report_df = pd.DataFrame(report).transpose()

report_path = REPORT_DIR / "issue_classification_report.csv"
report_df.to_csv(report_path)


# Confusion matrix

cm = confusion_matrix(y_test, y_pred, labels=labels)

cm_df = pd.DataFrame(cm, index=labels, columns=labels)

cm_path = REPORT_DIR / "issue_confusion_matrix.csv"
cm_df.to_csv(cm_path)


# Most frequent error pairs

error_df = pd.DataFrame({
    "actual_issue": y_test.to_numpy(),
    "predicted_issue": y_pred,
})

error_df = error_df[error_df["actual_issue"] != error_df["predicted_issue"]]

top_errors = (
    error_df
    .groupby(["actual_issue", "predicted_issue"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
    .head(20)
)

error_path = REPORT_DIR / "issue_top_20_error_pairs.csv"
top_errors.to_csv(error_path, index=False)


# Save overall metrics

metrics_path = REPORT_DIR / "issue_final_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)


# Display important results

print("\nTOP 20 ERROR PAIRS")
print("=" * 60)

print(top_errors.to_string(index=False))

print("\nSaved evaluation files:")
print(report_path)
print(cm_path)
print(error_path)
print(metrics_path)

print("\nFinal Issue evaluation completed.")