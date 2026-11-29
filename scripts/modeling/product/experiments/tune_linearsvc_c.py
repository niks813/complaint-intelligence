import time
import warnings
import joblib

import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.svm import LinearSVC
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)
from sklearn.pipeline import Pipeline

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "product" / "split"
MODEL_DIR = PROJECT_ROOT / "models" / "product" / "experiments"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

LINEARSVC_PATH = MODEL_DIR / "trigram_tfidf_linearsvc_c1.joblib"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Product"

C_VALUES = [0.01, 0.1, 5, 10]

RANDOM_STATE = 42
MAX_ITER = 1000

# Load linearsvc pipeline
if not LINEARSVC_PATH.is_file():
    raise FileNotFoundError(f"Required file not found: {LINEARSVC_PATH}")

print("Loading LinearSVC pipeline...")
linearsvc_pipeline = joblib.load(LINEARSVC_PATH)

# Reuse the already fitted TF-IDF vectorizer
vectorizer = linearsvc_pipeline.named_steps["tfidf"]

# Get the original LinearSVC configuration
baseline_classifier = linearsvc_pipeline.named_steps["classifier"]

print("LinearSVC pipeline loaded successfully.")
print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}")

# Check that required files exist
TRAIN_PATH = DATA_DIR / "train.csv"
VAL_PATH = DATA_DIR / "validation.csv"

for file_path in [TRAIN_PATH, VAL_PATH]:
    if not file_path.is_file():
        raise FileNotFoundError(f"Required file not found: {file_path}")

# Load training and validation datasets

print("\nLoading datasets...")

train_df = pd.read_csv(
    DATA_DIR / "train.csv",
    dtype=str,
    keep_default_na=False,
)

val_df = pd.read_csv(
    DATA_DIR / "validation.csv",
    dtype=str,
    keep_default_na=False,
)

if train_df.empty:
    raise ValueError("Training dataset is empty.")

if val_df.empty:
    raise ValueError("Validation dataset is empty.")

# Validate required columns
required_columns = [TEXT_COLUMN, TARGET_COLUMN]

for column in required_columns:
    if column not in train_df.columns:
        raise ValueError(f"Missing column in training data: {column}")

    if column not in val_df.columns:
        raise ValueError(f"Missing column in validation data: {column}")


# Check for empty narratives and labels
for set_name, df in [("Training", train_df), ("Validation", val_df)]:
    empty_text = df[TEXT_COLUMN].str.strip().eq("").sum()
    empty_labels = df[TARGET_COLUMN].str.strip().eq("").sum()

    if empty_text > 0:
        raise ValueError(f"{set_name} data contains {empty_text} empty narratives.")

    if empty_labels > 0:
        raise ValueError(f"{set_name} data contains {empty_labels} empty Product labels.")

# Separate features and target.
X_train = train_df[TEXT_COLUMN]
y_train = train_df[TARGET_COLUMN]

X_val = val_df[TEXT_COLUMN]
y_val = val_df[TARGET_COLUMN]

# Check that training and validation sets contain the same classes.
labels = sorted(y_train.unique())

if set(labels) != set(y_val.unique()):
    raise ValueError("Training and validation data do not contain the same Product classes.")

# Transform text using existing TF-IDF vectorizer

print("\nTransforming training data...")

X_train_tfidf = vectorizer.transform(X_train)

print("Transforming validation data...")

X_val_tfidf = vectorizer.transform(X_val)

print("\nTF-IDF feature shapes:")
print(f"Training: {X_train_tfidf.shape}")
print(f"Validation: {X_val_tfidf.shape}")

# Store experiment results.
results = []

for C in C_VALUES:

    print("\n" + "=" * 60)
    print(f"TRAINING LINEARSVC WITH C={C}")
    print("=" * 60)

    # Initialize classifier.
    model = clone(baseline_classifier)
    model.set_params(C=C)

    # Capture convergence warnings.
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", ConvergenceWarning)

        start_time = time.perf_counter()
        model.fit(X_train_tfidf, y_train)
        training_time = time.perf_counter() - start_time

    convergence_warning = any(
        issubclass(w.category, ConvergenceWarning)
        for w in caught_warnings
    )

    print(f"Training time: {training_time:.2f} seconds")
    print(f"Convergence warning: {convergence_warning}")
    print(f"Iterations used: {model.n_iter_}")
    print(f"Converged: {model.n_iter_ < model.max_iter}")

    # Predict validation data.
    y_pred = model.predict(X_val_tfidf)

    # Calculate evaluation metrics.
    accuracy = accuracy_score(y_val, y_pred)
    macro_f1 = f1_score(y_val, y_pred, average="macro")
    weighted_f1 = f1_score(y_val, y_pred, average="weighted")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")

    # Store results.
    results.append({
        "C": C,
        "Accuracy": accuracy,
        "Macro-F1": macro_f1,
        "Weighted-F1": weighted_f1,
        "Training Time": training_time,
        "Iterations": model.n_iter_,
        "Convergence Warning": convergence_warning,
    })

    # Display individual class performance.
    print("\nClassification Report:")
    print(classification_report(
        y_val,
        y_pred,
        labels=labels,
        zero_division=0,
    ))