import time
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.exceptions import ConvergenceWarning


# Paths and configuration

PROJECT_ROOT = Path(__file__).resolve().parents[4]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "issue" / "split" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "issue" / "split" / "validation.csv"

MODEL_DIR = PROJECT_ROOT / "models" / "issue" / "experiments"

REPORT_DIR = PROJECT_ROOT / "reports" / "issue_classification" / "min_df_experiments"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Issue"

MIN_DF_VALUES = [3, 5]

MAX_FEATURES = 300_000
C_VALUE = 0.5
RANDOM_STATE = 42


# Existing min_df=2, C=0.5 validation baseline.
BASELINE_RESULTS = {
    "experiment": "baseline_min_df2",
    "min_df": 2,
    "max_features": MAX_FEATURES,
    "C": C_VALUE,
    "vocabulary_size": MAX_FEATURES,
    "accuracy": 0.6442108,
    "macro_precision": 0.457493,
    "macro_recall": 0.304875,
    "macro_f1": 0.327991,
    "weighted_precision": 0.632654,
    "weighted_recall": 0.644211,
    "weighted_f1": 0.628598,
    "training_time_sec": 231.77,
    "prediction_time_sec": 2.17,
}


# Load datasets

print("Loading Issue datasets...", flush=True)

if not TRAIN_PATH.is_file():
    raise FileNotFoundError(f"Training dataset not found: {TRAIN_PATH}")

if not VALIDATION_PATH.is_file():
    raise FileNotFoundError(f"Validation dataset not found: {VALIDATION_PATH}")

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

X_train = train_df[TEXT_COLUMN]
y_train = train_df[TARGET_COLUMN]

X_val = val_df[TEXT_COLUMN]
y_val = val_df[TARGET_COLUMN]

labels = sorted(y_train.unique())

if set(y_train.unique()) != set(y_val.unique()):
    raise ValueError(
        "Training and validation datasets do not contain "
        "the same Issue categories."
    )

print(f"Training samples: {len(X_train):,}")
print(f"Validation samples: {len(X_val):,}")
print(f"Number of classes: {len(labels)}")


# Experiment function

def run_experiment(min_df):

    experiment_name = f"min_df{min_df}"

    print("\n" + "=" * 65)
    print(f"Running experiment: {experiment_name}")
    print("=" * 65, flush=True)

    # Fit TF-IDF

    print("\nFitting TF-IDF vectorizer...", flush=True)

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=0.95,
        max_features=MAX_FEATURES,
        sublinear_tf=True,
        dtype=np.float32,
    )

    start_time = time.perf_counter()

    X_train_tfidf = vectorizer.fit_transform(X_train)

    vectorization_time = time.perf_counter() - start_time

    vocabulary_size = len(vectorizer.vocabulary_)

    print(f"Vocabulary size: {vocabulary_size:,}")
    print(f"Training matrix: {X_train_tfidf.shape}")
    print(f"Non-zero entries: {X_train_tfidf.nnz:,}")
    print(f"Vectorization time: {vectorization_time:.2f} seconds")

    # Transform validation data

    start_time = time.perf_counter()

    X_val_tfidf = vectorizer.transform(X_val)

    validation_transform_time = time.perf_counter() - start_time

    print(
        f"Validation transform time: "
        f"{validation_transform_time:.2f} seconds"
    )

    # Train LinearSVC

    print("\nTraining LinearSVC...", flush=True)

    model = LinearSVC(
        C=C_VALUE,
        class_weight=None,
        dual="auto",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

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

    # Validation predictions

    print("\nGenerating validation predictions...", flush=True)

    start_time = time.perf_counter()

    y_pred = model.predict(X_val_tfidf)

    prediction_time = time.perf_counter() - start_time

    # Calculate metrics

    accuracy = accuracy_score(y_val, y_pred)

    macro_precision = precision_score(y_val, y_pred, average="macro", zero_division=0)

    macro_recall = recall_score(y_val, y_pred, average="macro", zero_division=0)

    macro_f1 = f1_score( y_val, y_pred, average="macro", zero_division=0)

    weighted_precision = precision_score( y_val, y_pred, average="weighted", zero_division=0)

    weighted_recall = recall_score( y_val, y_pred, average="weighted", zero_division=0)

    weighted_f1 = f1_score( y_val, y_pred, average="weighted", zero_division=0)

    metrics = {
        "experiment": experiment_name,
        "min_df": min_df,
        "max_features": MAX_FEATURES,
        "C": C_VALUE,
        "vocabulary_size": vocabulary_size,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "vectorization_time_sec": vectorization_time,
        "validation_transform_time_sec": validation_transform_time,
        "training_time_sec": training_time,
        "prediction_time_sec": prediction_time,
        "iterations": model.n_iter_,
    }

    print("\nValidation results:")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    # Save model checkpoint

    pipeline = Pipeline([
        ("tfidf", vectorizer),
        ("classifier", model),
    ])

    model_path = MODEL_DIR / f"issue_linearsvc_300k_min_df{min_df}_c0.5.joblib"

    joblib.dump(pipeline, model_path)

    print(f"\nModel saved: {model_path}")

    # Save classification report

    report = classification_report(y_val, y_pred, labels=labels, output_dict=True, zero_division=0)

    report_df = pd.DataFrame(report).transpose()

    report_path = REPORT_DIR / f"issue_min_df{min_df}_classification_report.csv"

    report_df.to_csv(report_path)

    # Save confusion matrix

    cm = confusion_matrix(y_val, y_pred, labels=labels)

    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    cm_path = REPORT_DIR / f"issue_min_df{min_df}_confusion_matrix.csv"

    cm_df.to_csv(cm_path)

    # Save individual metrics

    metrics_path = REPORT_DIR / f"issue_min_df{min_df}_metrics.csv"

    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

    print("\nExperiment reports saved.")

    return metrics


# Run experiments

results = [BASELINE_RESULTS]

for min_df in MIN_DF_VALUES:
    result = run_experiment(min_df)
    results.append(result)


# Save combined comparison

comparison_df = pd.DataFrame(results)

comparison_path = REPORT_DIR / "issue_min_df_comparison.csv"

comparison_df.to_csv(comparison_path, index=False)

print("\n" + "=" * 65)
print("MIN_DF EXPERIMENT COMPARISON")
print("=" * 65)

display_columns = [
    "experiment",
    "vocabulary_size",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "training_time_sec",
]

print(comparison_df[display_columns].to_string(index=False))

print(f"\nComparison saved: {comparison_path}")
print("\nAll experiments completed.")