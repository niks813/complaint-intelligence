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


ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = ROOT / "data/processed/sub_issue/split/test.csv"
MODEL_PATH = ROOT / "models/sub_issue/sub_issue_linearsvc.joblib"

REPORT_DIR = ROOT / "reports/sub_issue_classification/final_evaluation"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Sub-issue"


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Sub-issue test dataset...")

    test_df = pd.read_csv(TEST_PATH)

    X_test = test_df[TEXT_COLUMN].fillna("").astype(str)
    y_test = test_df[TARGET_COLUMN].astype(str)

    print(f"Test samples: {len(X_test):,}")
    print(f"Number of classes: {y_test.nunique():,}")

    print("\nLoading selected baseline model...")

    model = joblib.load(MODEL_PATH)

    print("\nGenerating test predictions...")

    start_time = time.time()
    predictions = model.predict(X_test)
    prediction_time = time.time() - start_time

    print(f"Prediction time: {prediction_time:.2f} seconds")

    accuracy = accuracy_score(y_test, predictions)

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )
    )

    print("\n" + "=" * 65)
    print("FINAL SUB-ISSUE CLASSIFICATION TEST RESULTS")
    print("=" * 65)

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro precision:   {macro_precision:.4f}")
    print(f"Macro recall:      {macro_recall:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Weighted precision:{weighted_precision:.4f}")
    print(f"Weighted recall:   {weighted_recall:.4f}")
    print(f"Weighted F1:       {weighted_f1:.4f}")

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = REPORT_DIR / "sub_issue_classification_report.csv"
    report_df.to_csv(report_path)

    print(f"\nClassification report saved: {report_path}")

    labels = model.classes_

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    )

    matrix_path = REPORT_DIR / "sub_issue_confusion_matrix.csv"
    matrix_df.to_csv(matrix_path)

    print(f"Confusion matrix saved: {matrix_path}")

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