from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)

from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning


PROJECT_ROOT = Path(__file__).resolve().parents[4]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "sub_issue" / "split" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "sub_issue" / "split" / "validation.csv"

BASELINE_MODEL_PATH = PROJECT_ROOT / "models" / "sub_issue" / "experiments" / "sub_issue_linearsvc.joblib"

MODEL_DIR = PROJECT_ROOT / "models" / "sub_issue" / "experiments"

REPORT_DIR = PROJECT_ROOT / "reports" / "sub_issue_classification" / "min_df_experiments"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Sub-issue"

RANDOM_STATE = 42
C_VALUE = 1.0
MAX_FEATURES = 300_000
MIN_DF_VALUES = [3, 5]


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
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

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
            raise ValueError(f"{name} dataset is missing columns: {sorted(missing_columns)}")

        if df.empty:
            raise ValueError(f"{name} dataset is empty.")

        for column in required_columns:
            if df[column].str.strip().eq("").any():
                raise ValueError(f"{name} dataset contains blank values in '{column}'.")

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

    baseline_vectorizer = baseline_pipeline.named_steps["tfidf"]
    baseline_classifier = baseline_pipeline.named_steps["classifier"]

    if not isinstance(baseline_vectorizer, TfidfVectorizer):
        raise TypeError("Baseline TF-IDF step is not a TfidfVectorizer.")

    if not hasattr(baseline_vectorizer, "vocabulary_"):
        raise ValueError("Baseline TF-IDF vectorizer is not fitted.")

    if set(baseline_classifier.classes_) != set(y_train.unique()):
        raise ValueError("Baseline model classes do not match training labels.")

    labels = baseline_classifier.classes_

    print("\nTransforming validation data with baseline vectorizer...")

    start_time = time.perf_counter()
    X_val_baseline = baseline_vectorizer.transform(X_val)
    print(f"Validation transform time: {time.perf_counter() - start_time:.2f} seconds")

    results = []

    print("\nEvaluating existing min_df=2 baseline...")

    baseline_metrics, baseline_predictions = evaluate_model(baseline_classifier, X_val_baseline, y_val)

    results.append({
        "min_df": 2,
        "vocabulary_size": len(baseline_vectorizer.vocabulary_),
        **baseline_metrics,
        "training_time_sec": 875.42,
        "iterations": int(baseline_classifier.n_iter_),
        "model": "Existing baseline",
    })

    baseline_report = classification_report(y_val, baseline_predictions, labels=labels, output_dict=True, zero_division=0)

    pd.DataFrame(baseline_report).transpose().to_csv(REPORT_DIR / "min_df2_classification_report.csv")

    for min_df_value in MIN_DF_VALUES:
        print("\n" + "=" * 60)
        print(f"Training model with min_df={min_df_value}")
        print("=" * 60)

        vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=min_df_value,
            max_df=0.95,
            max_features=MAX_FEATURES,
            sublinear_tf=True,
            dtype=np.float32,
        )

        print("\nFitting TF-IDF vectorizer...")

        start_time = time.perf_counter()
        X_train_tfidf = vectorizer.fit_transform(X_train)
        vectorization_time = time.perf_counter() - start_time

        print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}")
        print(f"Training matrix shape: {X_train_tfidf.shape}")
        print(f"Vectorization time: {vectorization_time:.2f} seconds")

        print("\nTransforming validation data...")

        start_time = time.perf_counter()
        X_val_tfidf = vectorizer.transform(X_val)
        validation_transform_time = time.perf_counter() - start_time

        print(
            f"Validation transform time: "
            f"{validation_transform_time:.2f} seconds"
        )

        model = LinearSVC(
            C=C_VALUE,
            class_weight=None,
            dual="auto",
            max_iter=1000,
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
            "min_df": min_df_value,
            "vocabulary_size": len(vectorizer.vocabulary_),
            **metrics,
            "training_time_sec": training_time,
            "iterations": int(model.n_iter_),
            "model": "New experiment",
        })

        report = classification_report(y_val, predictions, labels=labels, output_dict=True, zero_division=0)

        pd.DataFrame(report).transpose().to_csv(REPORT_DIR / f"min_df{min_df_value}_classification_report.csv")

        pipeline = Pipeline([
            ("tfidf", vectorizer),
            ("classifier", model),
        ])

        model_path = MODEL_DIR / f"sub_issue_linearsvc_min_df{min_df_value}.joblib"
        joblib.dump(pipeline, model_path)

        print(f"Saved model: {model_path}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(by="macro_f1", ascending=False)

    results_path = REPORT_DIR / "min_df_comparison.csv"
    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 80)
    print("SUB-ISSUE TF-IDF min_df COMPARISON")
    print("=" * 80)

    print(
        results_df[
            [
                "min_df",
                "vocabulary_size",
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
    print("\nmin_df experiment completed.")


if __name__ == "__main__":
    main()