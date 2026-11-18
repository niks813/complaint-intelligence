from pathlib import Path
import time

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "trigram_tfidf_linearsvc_c1_weighted.joblib"
)

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "split" / "test.csv"

REPORT_DIR = PROJECT_ROOT / "reports" / "final_evaluation"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Product"


def main():

    print("Loading selected Product model...")
    model_pipeline = joblib.load(MODEL_PATH)

    print("Model loaded successfully.")

    print("\nLoading untouched test dataset...")
    test_df = pd.read_csv(TEST_PATH)

    X_test = test_df[TEXT_COLUMN]
    y_test = test_df[TARGET_COLUMN]

    print(f"Test samples: {len(test_df):,}")

    print("\nGenerating predictions...")
    start_time = time.time()

    y_pred = model_pipeline.predict(X_test)

    prediction_time = time.time() - start_time

    print(f"Prediction completed in {prediction_time:.2f} seconds.")

    print("\nCalculating final evaluation metrics...")

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")

    labels = model_pipeline.named_steps["classifier"].classes_

    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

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

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_df.to_csv(
        REPORT_DIR / "product_classification_report.csv"
    )

    cm_df.to_csv(
        REPORT_DIR / "product_confusion_matrix.csv"
    )

    metrics_df = pd.DataFrame([{
        "Accuracy": accuracy,
        "Macro-F1": macro_f1,
        "Weighted-F1": weighted_f1,
        "Prediction Time (seconds)": prediction_time,
        "Test Samples": len(test_df),
    }])

    metrics_df.to_csv(
        REPORT_DIR / "product_final_metrics.csv",
        index=False,
    )

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=labels,
            zero_division=0,
        )
    )

    print("\nAll final evaluation reports saved to:")
    print(REPORT_DIR)


if __name__ == "__main__":
    main()
