from pathlib import Path
import time
import warnings

import joblib
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "product" / "split"

MODEL_DIR = PROJECT_ROOT / "models" / "product" / "experiments"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Product"

RANDOM_STATE = 42

# Check that required files exist
TRAIN_PATH = DATA_DIR / "train.csv"
VAL_PATH = DATA_DIR / "validation.csv"

for file_path in [TRAIN_PATH, VAL_PATH]:
    if not file_path.is_file():
        raise FileNotFoundError(f"Required file not found: {file_path}")

# Load the three existing splits.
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
    raise ValueError("The training dataset is empty.")

if val_df.empty:
    raise ValueError("The validation dataset is empty.")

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

# Baseline pipeline.
trigram_model = Pipeline(
    steps=[
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 3),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
                dtype=np.float32,
            )
        ),
        (
            "classifier",
            LogisticRegression(
                C=20,
                max_iter=1000,
                random_state=RANDOM_STATE,
            )
        )
    ]
)

print("Training trigram model...")
start_time = time.perf_counter()

with warnings.catch_warnings(record=True) as caught_warnings:

    warnings.simplefilter("always", ConvergenceWarning)

    trigram_model.fit(X_train, y_train)

training_seconds = time.perf_counter() - start_time

print(f"Training completed in {training_seconds:.2f} seconds.")

convergence_warnings = any(
    issubclass(w.category, ConvergenceWarning)
    for w in caught_warnings
)

print(f"Convergence warnings during training: {convergence_warnings}")

vocabulary_size = len(trigram_model.named_steps["tfidf"].vocabulary_)

tfidf = trigram_model.named_steps["tfidf"]

X_train_tfidf = tfidf.transform(X_train)

print(f"Vocabulary size: {vocabulary_size:,} unique tokens.")
print(f"Training matrix shape: {X_train_tfidf.shape}")
print(
    f"Training matrix memory usage: "
    f"{X_train_tfidf.data.nbytes / (1024 ** 2):.2f} MB"
    "(non-zero entries only)"
)

# Predict on the validation set.
print("\nEvaluating on validation set...")
y_pred = trigram_model.predict(X_val)

accuracy = accuracy_score(y_val, y_pred)
macro_f1 = f1_score(y_val, y_pred, average="macro")
weighted_f1 = f1_score(y_val, y_pred, average="weighted")

print("\nTrigram Validation Metrics:")
print(f"Accuracy:    {accuracy:.4f}")
print(f"Macro-F1:    {macro_f1:.4f}")
print(f"Weighted-F1: {weighted_f1:.4f}")

# Classification report and confusion matrix.
print("\nClassification Report:")
print(classification_report(y_val, y_pred, labels=labels, zero_division=0))

confusion = confusion_matrix(y_val, y_pred, labels=labels)

confusion_df = pd.DataFrame(confusion, index=labels, columns=labels)

print("\nConfusion Matrix:")
print(confusion_df.to_string())

# Save the fitted pipeline.
MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / "trigram_tfidf_logreg_c20.joblib"
joblib.dump(trigram_model, model_path)

print(f"\nModel saved to: {model_path}")