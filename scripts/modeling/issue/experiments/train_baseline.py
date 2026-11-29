from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)


# Paths and configuration

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "issue" / "split"

MODEL_DIR = PROJECT_ROOT / "models" / "issue" / "experiments"

REPORT_DIR = PROJECT_ROOT / "reports" / "issue_classification" / "experiments"

TRAIN_PATH = DATA_DIR / "train.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"

MODEL_PATH = MODEL_DIR / "issue_tfidf_logistic_baseline.joblib"

TARGET_COLUMN = "Issue"
TEXT_COLUMN = "Consumer complaint narrative"

RANDOM_STATE = 42


# Load datasets

print("Loading Issue classification datasets...")

if not TRAIN_PATH.is_file():
    raise FileNotFoundError(f"Training dataset not found: {TRAIN_PATH}")

if not VALIDATION_PATH.is_file():
    raise FileNotFoundError(
        f"Validation dataset not found: {VALIDATION_PATH}"
    )

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VALIDATION_PATH)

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

print(f"Training records: {len(X_train):,}")
print(f"Validation records: {len(X_val):,}")
print(f"Number of Issue categories: {y_train.nunique()}")


# Build TF-IDF + Logistic Regression pipeline

print("\nBuilding baseline pipeline...")

pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            dtype=np.float32,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
    ),
])


# Train model

print("\nTraining Logistic Regression baseline...")

start_time = time.perf_counter()

pipeline.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

print(f"Training completed in {training_time:.2f} seconds.")

print(
    f"TF-IDF vocabulary size: "
    f"{len(pipeline.named_steps['tfidf'].vocabulary_):,}"
)


# Validation predictions

print("\nGenerating validation predictions...")

start_time = time.time()

y_pred = pipeline.predict(X_val)

prediction_time = time.time() - start_time


# Evaluate model

accuracy = accuracy_score(y_val, y_pred)

macro_f1 = f1_score(y_val, y_pred, average="macro")

weighted_f1 = f1_score(y_val, y_pred, average="weighted")

print("\n" + "=" * 65)
print("ISSUE CLASSIFICATION BASELINE RESULTS")
print("=" * 65)

print(f"Accuracy:       {accuracy:.4f}")
print(f"Macro-F1:       {macro_f1:.4f}")
print(f"Weighted-F1:    {weighted_f1:.4f}")
print(f"Training time:  {training_time:.2f} seconds")
print(f"Prediction time:{prediction_time:.2f} seconds")


# Classification report

report = classification_report(y_val, y_pred, output_dict=True, zero_division=0)

report_df = pd.DataFrame(report).transpose()

print("\nClassification report:")
print(classification_report(y_val, y_pred, zero_division=0))


# Save model and reports

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(pipeline, MODEL_PATH)

report_df.to_csv(REPORT_DIR / "issue_baseline_classification_report.csv")

metrics_df = pd.DataFrame([{
    "model": "Logistic Regression",
    "features": "TF-IDF unigrams and bigrams",
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1,
    "training_time_seconds": training_time,
    "prediction_time_seconds": prediction_time,
    "vocabulary_size": len(
        pipeline.named_steps["tfidf"].vocabulary_
    ),
}])

metrics_df.to_csv(REPORT_DIR / "issue_baseline_metrics.csv", index=False)

print("\nSaved model:", MODEL_PATH)
print("Saved classification report:", REPORT_DIR)
print("\nBaseline training and evaluation completed.")