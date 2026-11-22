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

ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = ROOT / "data/processed/issue/split/test.csv"

MODEL_PATH = ROOT / "models/issue/issue_linearsvc_300k_min_df5_c0.5.joblib"

REPORT_DIR = ROOT / "reports/issue_classification/final_evaluation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Issue"


# Load model and test data

print("Loading selected Issue model...", flush=True)

pipeline = joblib.load(MODEL_PATH)

print("Loading untouched test dataset...", flush=True)

test_df = pd.read_csv(TEST_PATH)

X_test = test_df[TEXT_COLUMN].fillna("").astype(str)
y_test = test_df[TARGET_COLUMN]

print(f"Test samples: {len(X_test):,}")
print(f"Test classes: {y_test.nunique()}")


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
    "macro_precision": precision_score(
        y_test, y_pred, average="macro", zero_division=0
    ),
    "macro_recall": recall_score(
        y_test, y_pred, average="macro", zero_division=0
    ),
    "macro_f1": f1_score(
        y_test, y_pred, average="macro", zero_division=0
    ),
    "weighted_precision": precision_score(
        y_test, y_pred, average="weighted", zero_division=0
    ),
    "weighted_recall": recall_score(
        y_test, y_pred, average="weighted", zero_division=0
    ),
    "weighted_f1": f1_score(
        y_test, y_pred, average="weighted", zero_division=0
    ),
    "prediction_time_sec": prediction_time,
}

metrics_df = pd.DataFrame([metrics])

print("\nFINAL ISSUE TEST RESULTS")
print("=" * 60)

for key, value in metrics.items():
    print(f"{key}: {value}")


# Classification report

labels = pipeline.named_steps["classifier"].classes_

report = classification_report(
    y_test,
    y_pred,
    labels=labels,
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(report).transpose()

report_path = REPORT_DIR / "issue_classification_report.csv"
report_df.to_csv(report_path)


# Confusion matrix

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels,
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels,
)

cm_path = REPORT_DIR / "issue_confusion_matrix.csv"
cm_df.to_csv(cm_path)


# Most frequent error pairs

error_df = pd.DataFrame({
    "actual_issue": y_test.to_numpy(),
    "predicted_issue": y_pred,
})

error_df = error_df[
    error_df["actual_issue"] != error_df["predicted_issue"]
]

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