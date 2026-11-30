from pathlib import Path
import time

import joblib
import pandas as pd
import warnings

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)

from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.exceptions import ConvergenceWarning


PROJECT_ROOT = Path(__file__).resolve().parents[4]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "sub_issue" / "split" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "sub_issue" / "split" / "validation.csv"

BASELINE_MODEL_PATH = PROJECT_ROOT / "models" / "sub_issue" /"experiments" / "sub_issue_linearsvc.joblib"

REPORT_DIR = PROJECT_ROOT / "reports" / "sub_issue_classification" / "c_experiments"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Sub-issue"

RANDOM_STATE = 42
MAX_ITER = 1000

C_VALUES = [0.5, 2.0]


def evaluate_model(model, X_val, y_val):
    start_time = time.perf_counter()
    predictions = model.predict(X_val)
    prediction_time = time.perf_counter() - start_time

    accuracy = accuracy_score(y_val, predictions)

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(y_val, predictions, average="macro", zero_division=0)

    _, _, weighted_f1, _ = precision_recall_fscore_support(y_val, predictions, average="weighted", zero_division=0)

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "prediction_time_sec": prediction_time,
    }, predictions


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Sub-issue datasets...")

    for path in (TRAIN_PATH, VALIDATION_PATH, BASELINE_MODEL_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    train_df = pd.read_csv(
        TRAIN_PATH,
        dtype=str,
        keep_default_na=False,
    )

    val_df = pd.read_csv(
        VALIDATION_PATH,
        dtype=str,
        keep_default_na=False,
    )

    required_columns = {TEXT_COLUMN, TARGET_COLUMN}

    for name, df in [
        ("Training", train_df),
        ("Validation", val_df),
    ]:
        missing_columns = required_columns - set(df.columns)

        if missing_columns:
            raise ValueError(f"{name} data is missing columns: {sorted(missing_columns)}")

        if df.empty:
            raise ValueError(f"{name} dataset is empty.")

        for column in required_columns:
            if df[column].str.strip().eq("").any():
                raise ValueError(f"{name} data contains blank values in '{column}'.")

    X_train = train_df[TEXT_COLUMN]
    y_train = train_df[TARGET_COLUMN]

    X_val = val_df[TEXT_COLUMN]
    y_val = val_df[TARGET_COLUMN]

    if set(y_train.unique()) != set(y_val.unique()):
        raise ValueError("Training and validation datasets have different Sub-issue classes.")

    print(f"Training samples: {len(X_train):,}")
    print(f"Validation samples: {len(X_val):,}")
    print(f"Number of classes: {y_train.nunique():,}")

    print("\nLoading existing baseline pipeline...")

    baseline_pipeline = joblib.load(BASELINE_MODEL_PATH)

    if not isinstance(baseline_pipeline, Pipeline):
        raise TypeError("Baseline artifact is not an sklearn Pipeline.")

    if "tfidf" not in baseline_pipeline.named_steps:
        raise ValueError("Baseline pipeline does not contain a TF-IDF step.")

    if "classifier" not in baseline_pipeline.named_steps:
        raise ValueError("Baseline pipeline does not contain a classifier step.")

    vectorizer = baseline_pipeline.named_steps["tfidf"]
    baseline_classifier = baseline_pipeline.named_steps["classifier"]

    if not isinstance(baseline_classifier, LinearSVC):
        raise TypeError("Baseline classifier is not a LinearSVC.")

    labels = baseline_classifier.classes_

    if not hasattr(vectorizer, "vocabulary_"):
        raise ValueError("Baseline TF-IDF vectorizer is not fitted.")

    if set(baseline_classifier.classes_) != set(y_train.unique()):
        raise ValueError("Baseline model classes do not match training labels.")

    print("\nTransforming training data...")

    start_time = time.perf_counter()
    X_train_tfidf = vectorizer.transform(X_train)

    print(f"Training transform time: {time.perf_counter() - start_time:.2f} seconds")

    print("\nTransforming validation data...")
    start_time = time.perf_counter()
    X_val_tfidf = vectorizer.transform(X_val)

    print(f"Validation transform time: {time.perf_counter() - start_time:.2f} seconds")

    results = []

    print("\nEvaluating existing C=1.0 baseline...")

    baseline_metrics, baseline_predictions = evaluate_model(baseline_classifier, X_val_tfidf, y_val)

    results.append({
        "C": 1.0,
        **baseline_metrics,
        "training_time_sec": 875.42,
        "iterations": int(baseline_classifier.n_iter_),
        "model": "Existing baseline",
    })

    baseline_report = classification_report(y_val, baseline_predictions, labels=labels, output_dict=True, zero_division=0)

    pd.DataFrame(baseline_report).transpose().to_csv(REPORT_DIR / "linearsvc_c1.0_classification_report.csv")

    for c_value in C_VALUES:
        print(f"\n{'=' * 60}")
        print(f"Training LinearSVC with C={c_value}")
        print(f"{'=' * 60}")

        model = LinearSVC(
            C=c_value,
            class_weight=None,
            dual="auto",
            max_iter=MAX_ITER,
            random_state=RANDOM_STATE,
        )

        print("\nTraining LinearSVC...")

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", ConvergenceWarning)

            start_time = time.perf_counter()

            model.fit(X_train_tfidf, y_train)

            training_time = time.perf_counter() - start_time

        for warning in caught_warnings:
            if issubclass(warning.category, ConvergenceWarning):
                print(f"Convergence warning: {warning.message}", flush=True)

        print(f"Training time: {training_time:.2f} seconds")
        print(f"Iterations: {model.n_iter_}")

        metrics, predictions = evaluate_model(model, X_val_tfidf, y_val)

        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro-F1: {metrics['macro_f1']:.4f}")
        print(f"Weighted-F1: {metrics['weighted_f1']:.4f}")
        print(f"Prediction time: {metrics['prediction_time_sec']:.2f} seconds")

        results.append({
            "C": c_value,
            **metrics,
            "training_time_sec": training_time,
            "iterations": int(model.n_iter_),
            "model": "New experiment",
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(by="macro_f1", ascending=False)

    results_path = REPORT_DIR / "linearsvc_c_comparison.csv"
    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 70)
    print("SUB-ISSUE LINEARSVC C COMPARISON")
    print("=" * 70)

    print(
        results_df[
            [
                "C",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
                "training_time_sec",
                "iterations",
                "prediction_time_sec",
                "model",
            ]
        ].to_string(index=False)
    )

    print(f"\nComparison saved to: {results_path}")
    print("\nC tuning completed.")


if __name__ == "__main__":
    main()