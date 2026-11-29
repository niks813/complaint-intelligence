from pathlib import Path
import time
import warnings

import joblib
import pandas as pd

from sklearn.svm import LinearSVC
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

TRIGRAM_MODEL_PATH = MODEL_DIR / "trigram_tfidf_logreg_c20.joblib"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Product"

RANDOM_STATE = 42

if not TRIGRAM_MODEL_PATH.is_file():
    raise FileNotFoundError(f"Required file not found: {TRIGRAM_MODEL_PATH}")

trigram_pipeline = joblib.load(TRIGRAM_MODEL_PATH)

vectorizer = trigram_pipeline.named_steps["tfidf"]

print("Trigram TF-IDF Vectorizer Loaded")
print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}")

# Check that required files exist
TRAIN_PATH = DATA_DIR / "train.csv"
VAL_PATH = DATA_DIR / "validation.csv"

for file_path in [TRAIN_PATH, VAL_PATH]:
    if not file_path.is_file():
        raise FileNotFoundError(f"Required file not found: {file_path}")

# Load the existing splits.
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

# Transform the training and validation data using the loaded trigram TF-IDF vectorizer.
print("Transforming training data...")
X_train_tfidf = vectorizer.transform(X_train)

print("Transforming validation data...")
X_val_tfidf = vectorizer.transform(X_val)

print("\nTF-IDF feature matrix shapes:")
print(f"Training data: {X_train_tfidf.shape}")
print(f"Validation data: {X_val_tfidf.shape}")

# Initialize LinearSVC
linearsvc_model = LinearSVC(
    C=1.0,
    max_iter=1000,
    random_state=RANDOM_STATE,
)

# Train the LinearSVC model
print("\nTraining LinearSVC model...")
start_time = time.perf_counter()

with warnings.catch_warnings(record=True) as caught_warnings:

    warnings.simplefilter("always", ConvergenceWarning)

    linearsvc_model.fit(X_train_tfidf, y_train)

training_seconds = time.perf_counter() - start_time

print(f"Training completed in {training_seconds:.2f} seconds.")

convergence_warnings = any(
    issubclass(w.category, ConvergenceWarning)
    for w in caught_warnings
)

print(
    f"Converged within max iter: "
    f"{linearsvc_model.n_iter_ < linearsvc_model.max_iter}"
)

print(f"Converged within max iter: {linearsvc_model.n_iter_ < 1000}")
print(f"Number of iterations: {linearsvc_model.n_iter_}")

# Predict on the validation set.
print("\nEvaluating on validation set...")
y_pred = linearsvc_model.predict(X_val_tfidf)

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

# Save the trained LinearSVC model and the pipeline.
linearsvc_pipeline = Pipeline([
    ("tfidf", vectorizer),
    ("classifier", linearsvc_model),
])

MODEL_PATH = MODEL_DIR / "trigram_tfidf_linearsvc_c1.joblib"

joblib.dump(linearsvc_pipeline, MODEL_PATH)

print(f"\nTrained LinearSVC model saved to: {MODEL_PATH}")