import time
from pathlib import Path
import warnings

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

from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning


# PATHS AND CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parents[4]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "issue" / "split" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "issue" / "split" / "validation.csv"

BASELINE_MODEL_PATH = PROJECT_ROOT / "models" / "issue" / "experiments" / "issue_linearsvc_300k.joblib"

MODEL_DIR = PROJECT_ROOT / "models" / "issue" / "experiments"

REPORT_DIR = PROJECT_ROOT / "reports" / "issue_classification" / "c_experiments"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Issue"

C_VALUES = [0.1, 0.5, 2.0, 5.0]

RANDOM_STATE = 42
MAX_ITER = 1000


# CREATE OUTPUT DIRECTORIES
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# LOAD DATA

print("\nLoading Issue classification datasets...", flush=True)

if not TRAIN_PATH.is_file():
    raise FileNotFoundError(f"Training dataset not found: {TRAIN_PATH}")

if not VALIDATION_PATH.is_file():
    raise FileNotFoundError(
        f"Validation dataset not found: {VALIDATION_PATH}"
    )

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

required_columns = {
    TEXT_COLUMN,
    TARGET_COLUMN,
}

for name, dataset in [
    ("training", train_df),
    ("validation", val_df),
]:
    missing_columns = required_columns - set(dataset.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns in {name} dataset: "
            f"{sorted(missing_columns)}"
        )

    if dataset.empty:
        raise ValueError(f"The {name} dataset is empty.")

    if dataset[list(required_columns)].apply(
        lambda column: column.astype(str).str.strip().eq("")
    ).any().any():
        raise ValueError(f"Empty narratives or labels found in {name} dataset.")

X_train_text = train_df[TEXT_COLUMN]
y_train = train_df[TARGET_COLUMN]

X_val_text = val_df[TEXT_COLUMN]
y_val = val_df[TARGET_COLUMN]

labels = sorted(y_train.unique())

if set(y_train.unique()) != set(y_val.unique()):
    raise ValueError(
        "Training and validation datasets do not contain "
        "the same Issue categories."
    )

print(f"Training records: {len(train_df):,}")
print(f"Validation records: {len(val_df):,}")
print(f"Issue categories: {y_train.nunique()}")


# LOAD EXISTING FITTED VECTORIZER

print("\nLoading existing 300k LinearSVC pipeline...", flush=True)

baseline_pipeline = joblib.load(BASELINE_MODEL_PATH)

vectorizer = baseline_pipeline.named_steps["tfidf"]

print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}")


# TRANSFORM DATA ONCE

print("\nTransforming training data...", flush=True)

start_time = time.perf_counter()

X_train = vectorizer.transform(X_train_text)

print(f"Training matrix shape: {X_train.shape}")
print(f"Training transformation time: {time.perf_counter() - start_time:.2f} seconds")


print("\nTransforming validation data...", flush=True)

start_time = time.perf_counter()

X_val = vectorizer.transform(X_val_text)

print(f"Validation matrix shape: {X_val.shape}")
print(f"Validation transformation time: {time.perf_counter() - start_time:.2f} seconds")


# LOAD EXISTING C=1.0 BASELINE METRICS

# These values come from the previously completed
# 300k unweighted LinearSVC validation experiment.

results = [
    {
        "model": "LinearSVC",
        "C": 1.0,
        "accuracy": 0.6433705213473504,
        "macro_precision": 0.4258716877093581,
        "macro_recall": 0.30547401241558736,
        "macro_f1": 0.3277294221246232,
        "weighted_precision": 0.6299281100954094,
        "weighted_recall": 0.6433705213473504,
        "weighted_f1": 0.6298141273332843,
        "training_time_seconds": 335.07,
        "prediction_time_seconds": 2.35,
        "status": "Existing baseline",
    }
]


# TRAIN AND EVALUATE NEW C CONFIGURATIONS

for c_value in C_VALUES:

    print("\n" + "=" * 65)
    print(f"TRAINING LINEARSVC WITH C={c_value}")
    print("=" * 65, flush=True)

    classifier = LinearSVC(
        C=c_value,
        class_weight=None,
        dual="auto",
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE,
    )

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", ConvergenceWarning)

        start_time = time.perf_counter()

        classifier.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        for warning in caught_warnings:
            if issubclass(warning.category, ConvergenceWarning):
                print(
                    f"Convergence warning: {warning.message}",
                    flush=True,
                )

    print(f"\nTraining time: {training_time:.2f} seconds")
    print(f"Iterations: {classifier.n_iter_}")

    # VALIDATION PREDICTIONS

    print("\nGenerating validation predictions...", flush=True)

    start_time = time.perf_counter()

    y_pred = classifier.predict(X_val)

    prediction_time = time.perf_counter() - start_time

    print(f"Prediction time: {prediction_time:.2f} seconds")

    # CALCULATE METRICS

    accuracy = accuracy_score(y_val, y_pred)

    macro_precision = precision_score(y_val, y_pred, average="macro", zero_division=0)

    macro_recall = recall_score(y_val, y_pred, average="macro", zero_division=0)

    macro_f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)

    weighted_precision = precision_score(y_val, y_pred, average="weighted", zero_division=0)

    weighted_recall = recall_score(y_val, y_pred, average="weighted", zero_division=0)

    weighted_f1 = f1_score(y_val, y_pred, average="weighted", zero_division=0)

    print("\nValidation results:")
    print(f"Accuracy:           {accuracy:.4f}")
    print(f"Macro Precision:    {macro_precision:.4f}")
    print(f"Macro Recall:       {macro_recall:.4f}")
    print(f"Macro F1:           {macro_f1:.4f}")
    print(f"Weighted Precision: {weighted_precision:.4f}")
    print(f"Weighted Recall:    {weighted_recall:.4f}")
    print(f"Weighted F1:        {weighted_f1:.4f}")

    # SAVE CLASSIFICATION REPORT

    report = classification_report(
        y_val,
        y_pred,
        zero_division=0,
        output_dict=True,
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = REPORT_DIR / f"issue_linearsvc_300k_c{c_value}_report.csv"

    report_df.to_csv(report_path)

    # SAVE CONFUSION MATRIX

    cm = confusion_matrix(y_val, y_pred, labels=labels)

    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    cm_path = REPORT_DIR / f"issue_linearsvc_300k_c{c_value}_confusion_matrix.csv"

    cm_df.to_csv(cm_path)

    # SAVE EXPERIMENT METRICS

    metrics = {
        "model": "LinearSVC",
        "C": c_value,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "training_time_seconds": training_time,
        "prediction_time_seconds": prediction_time,
        "status": "New experiment",
    }

    metrics_df = pd.DataFrame([metrics])

    metrics_path = REPORT_DIR / f"issue_linearsvc_300k_c{c_value}_metrics.csv"

    metrics_df.to_csv(metrics_path, index=False)

    results.append(metrics)

    print(f"\nClassification report saved: {report_path}")
    print(f"Confusion matrix saved: {cm_path}")
    print(f"Metrics saved: {metrics_path}")


# SAVE COMBINED COMPARISON

print("\n" + "=" * 65)
print("C TUNING EXPERIMENT COMPLETED")
print("=" * 65)

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(by="macro_f1", ascending=False)

comparison_path = REPORT_DIR / "issue_linearsvc_c_comparison.csv"

results_df.to_csv(comparison_path, index=False)

print("\nFINAL C COMPARISON")
print("=" * 65)

print(
    results_df[
        [
            "C",
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
            "training_time_seconds",
            "status",
        ]
    ].to_string(index=False)
)

print(f"\nComparison saved: {comparison_path}")

best_result = results_df.iloc[0]

print("\nBest configuration by validation macro-F1:")
print(f"C: {best_result['C']}")
print(f"Macro F1: {best_result['macro_f1']:.4f}")