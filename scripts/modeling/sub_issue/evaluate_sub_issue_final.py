from pathlib import Path
import time

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "sub_issue" / "split" / "test.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "sub_issue" / "final" / "sub_issue_linearsvc.joblib"

REPORT_DIR = PROJECT_ROOT / "reports" / "sub_issue_classification" / "final_evaluation"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Sub-issue"

REQUIRED_COLUMNS = {TEXT_COLUMN, TARGET_COLUMN}


def main():

    # Validate input files
    if not TEST_PATH.is_file():
        raise FileNotFoundError(f"Test dataset not found: {TEST_PATH}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print("Loading Sub-issue test dataset...")

    test_df = pd.read_csv(
        TEST_PATH,
        dtype=str,
        keep_default_na=False,
    )

    missing_columns = REQUIRED_COLUMNS - set(test_df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if test_df.empty:
        raise ValueError("Test dataset is empty.")

    if test_df[TEXT_COLUMN].str.strip().eq("").any():
        raise ValueError("Test dataset contains blank narratives.")

    if test_df[TARGET_COLUMN].str.strip().eq("").any():
        raise ValueError("Test dataset contains blank Sub-issue labels.")

    X_test = test_df[TEXT_COLUMN]
    y_test = test_df[TARGET_COLUMN]

    print(f"Test samples: {len(X_test):,}")
    print(f"Number of classes: {y_test.nunique():,}")

    print("\nLoading selected baseline model...")

    model = joblib.load(MODEL_PATH)

    labels = model.classes_

    if set(y_test.unique()) != set(labels):
        raise ValueError("Test dataset classes do not match the model classes.")

    print("\nGenerating test predictions...")

    start_time = time.perf_counter()

    predictions = model.predict(X_test)

    prediction_time = time.perf_counter() - start_time

    print(f"Prediction time: {prediction_time:.2f} seconds")

    # Overall metrics
    accuracy = accuracy_score(y_test, predictions)

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(y_test, predictions, labels=labels, average="macro", zero_division=0)

    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(y_test, predictions, labels=labels, average="weighted", zero_division=0)

    print("\n" + "=" * 65)
    print("FINAL SUB-ISSUE CLASSIFICATION TEST RESULTS")
    print("=" * 65)

    print(f"Accuracy:           {accuracy:.4f}")
    print(f"Macro precision:    {macro_precision:.4f}")
    print(f"Macro recall:       {macro_recall:.4f}")
    print(f"Macro F1:           {macro_f1:.4f}")
    print(f"Weighted precision: {weighted_precision:.4f}")
    print(f"Weighted recall:    {weighted_recall:.4f}")
    print(f"Weighted F1:        {weighted_f1:.4f}")

    # Classification report
    report = classification_report(y_test, predictions, labels=labels, output_dict=True, zero_division=0)

    report_df = pd.DataFrame(report).transpose()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "sub_issue_classification_report.csv"
    report_df.to_csv(report_path)

    print(f"\nClassification report saved: {report_path}")

    # Confusion matrix
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    matrix_df = pd.DataFrame(matrix, index=labels, columns=labels)

    matrix_path = REPORT_DIR / "sub_issue_confusion_matrix.csv"
    matrix_df.to_csv(matrix_path)

    print(f"Confusion matrix saved: {matrix_path}")

    # Final metrics
    metrics_df = pd.DataFrame([{
        "test_samples": len(y_test),
        "number_of_classes": y_test.nunique(),
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "prediction_time_sec": prediction_time,
    }])

    metrics_path = REPORT_DIR / "sub_issue_final_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    print(f"Final metrics saved: {metrics_path}")

    print("\nFinal test evaluation completed.")


if __name__ == "__main__":
    main()