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

from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.linear_model import SGDClassifier
from sklearn.exceptions import ConvergenceWarning


# Paths and configuration

PROJECT_ROOT = Path(__file__).resolve().parents[4]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "sub_issue" / "split" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "sub_issue" / "split" / "validation.csv"

MODEL_DIR = PROJECT_ROOT / "models" / "sub_issue" / "experiments"
REPORT_DIR = PROJECT_ROOT / "reports" / "sub_issue_classification" / "baseline"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Sub-issue"

MAX_FEATURES = 300_000
RANDOM_STATE = 42


# Load datasets

print("Loading Sub-issue datasets...", flush=True)

for path in (TRAIN_PATH, VALIDATION_PATH):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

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

for name, df in [("Training", train_df), ("Validation", val_df)]:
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

labels = sorted(y_train.unique())

if set(labels) != set(y_val.unique()):
    raise ValueError("Training and validation datasets have different Sub-issue classes.")

print(f"Training samples: {len(X_train):,}")
print(f"Validation samples: {len(X_val):,}")
print(f"Number of classes: {len(labels)}")


# Fit TF-IDF once

print("\nFitting TF-IDF vectorizer...", flush=True)

vectorizer = TfidfVectorizer(
    lowercase=True,
    strip_accents="unicode",
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    max_features=MAX_FEATURES,
    sublinear_tf=True,
    dtype=np.float32,
)

start_time = time.perf_counter()

X_train_tfidf = vectorizer.fit_transform(X_train)

vectorization_time = time.perf_counter() - start_time

print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}")
print(f"Training matrix shape: {X_train_tfidf.shape}")
print(f"Training non-zero entries: {X_train_tfidf.nnz:,}")
print(f"Vectorization time: {vectorization_time:.2f} seconds")


# Transform validation data

print("\nTransforming validation data...", flush=True)

start_time = time.perf_counter()

X_val_tfidf = vectorizer.transform(X_val)

validation_transform_time = time.perf_counter() - start_time

print(f"Validation matrix shape: {X_val_tfidf.shape}")
print(
    f"Validation transform time: "
    f"{validation_transform_time:.2f} seconds"
)


# Define models

models = {
    "LinearSVC": LinearSVC(
        C=1.0,
        class_weight=None,
        dual="auto",
        max_iter=1000,
        random_state=RANDOM_STATE,
    ),

    "SGDClassifier": SGDClassifier(
        loss="hinge",
        penalty="l2",
        alpha=0.0001,
        max_iter=1000,
        tol=0.001,
        random_state=RANDOM_STATE,
    ),

    "MultinomialNB": MultinomialNB(
        alpha=1.0,
    ),
}


# Run model comparison

all_results = []

for model_name, classifier in models.items():

    print("\n" + "=" * 65)
    print(f"Training {model_name}")
    print("=" * 65, flush=True)

    # Train

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", ConvergenceWarning)

        start_time = time.perf_counter()

        classifier.fit(X_train_tfidf, y_train)

        training_time = time.perf_counter() - start_time

    for warning in caught_warnings:
        if issubclass(warning.category, ConvergenceWarning):
            print(f"Convergence warning: {warning.message}", flush=True)

    print(f"Training time: {training_time:.2f} seconds")

    if hasattr(classifier, "n_iter_"):
        print(f"Iterations: {classifier.n_iter_}")

    # Predict

    print("\nGenerating validation predictions...", flush=True)

    start_time = time.perf_counter()

    y_pred = classifier.predict(X_val_tfidf)

    prediction_time = time.perf_counter() - start_time

    print(f"Prediction time: {prediction_time:.2f} seconds")

    # Calculate metrics

    metrics = {
        "model": model_name,
        "vocabulary_size": len(vectorizer.vocabulary_),
        "accuracy": accuracy_score(y_val, y_pred),

        "macro_precision": precision_score(y_val, y_pred, average="macro", zero_division=0),

        "macro_recall": recall_score(y_val, y_pred, average="macro", zero_division=0),

        "macro_f1": f1_score(y_val, y_pred, average="macro", zero_division=0),

        "weighted_precision": precision_score(y_val, y_pred, average="weighted", zero_division=0),

        "weighted_recall": recall_score(y_val, y_pred, average="weighted", zero_division=0),

        "weighted_f1": f1_score(y_val, y_pred, average="weighted", zero_division=0),

        "vectorization_time_sec": vectorization_time,
        "validation_transform_time_sec": validation_transform_time,
        "training_time_sec": training_time,
        "prediction_time_sec": prediction_time,
    }

    all_results.append(metrics)

    print("\nValidation metrics:")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    # Save model with fitted vectorizer

    pipeline = Pipeline([
        ("tfidf", vectorizer),
        ("classifier", classifier),
    ])

    model_path = MODEL_DIR / f"sub_issue_{model_name.lower()}.joblib"

    joblib.dump(pipeline, model_path)

    print(f"\nModel saved: {model_path}")

    # Save classification report

    report = classification_report(y_val, y_pred, labels=labels, output_dict=True, zero_division=0)

    report_df = pd.DataFrame(report).transpose()

    report_path = REPORT_DIR / f"sub_issue_{model_name.lower()}_classification_report.csv"

    report_df.to_csv(report_path)

    # Save confusion matrix

    cm = confusion_matrix(y_val, y_pred, labels=labels)

    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    cm_path = REPORT_DIR / f"sub_issue_{model_name.lower()}_confusion_matrix.csv"

    cm_df.to_csv(cm_path)

    print("Classification report and confusion matrix saved.")


# Save combined comparison

comparison_df = pd.DataFrame(all_results)

comparison_path = REPORT_DIR / "sub_issue_baseline_comparison.csv"

comparison_df.to_csv(comparison_path, index=False)

print("\n" + "=" * 75)
print("SUB-ISSUE BASELINE COMPARISON")
print("=" * 75)

display_columns = [
    "model",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "training_time_sec",
    "prediction_time_sec",
]

print(comparison_df[display_columns].to_string(index=False))

print(f"\nComparison saved: {comparison_path}")
print("\nAll baseline experiments completed.")