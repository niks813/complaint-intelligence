from pathlib import Path
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline

DATA_DIR = Path("data/processed/split")
MODEL_DIR = Path("models")

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Product"

RANDOM_STATE = 42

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

# Separate features and target.
X_train = train_df[TEXT_COLUMN]
y_train = train_df[TARGET_COLUMN]

X_val = val_df[TEXT_COLUMN]
y_val = val_df[TARGET_COLUMN]

# Baseline pipeline.
baseline_model = Pipeline(
    steps=[
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
                dtype="float32",
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
            )
        )
    ]
)

print("Training baseline model...")
start_time = time.time()

baseline_model.fit(X_train, y_train)

training_seconds = time.time() - start_time

print(f"Training completed in {training_seconds:.2f} seconds.")

# Predict on the validation set.
print("\nEvaluating on validation set...")
y_pred = baseline_model.predict(X_val)

accuracy = accuracy_score(y_val, y_pred)
macro_f1 = f1_score(y_val, y_pred, average="macro")
weighted_f1 = f1_score(y_val, y_pred, average="weighted")

print("\nBaseline Validation Metrics:")
print(f"Accuracy:    {accuracy:.4f}")
print(f"Macro-F1:    {macro_f1:.4f}")
print(f"Weighted-F1: {weighted_f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_val, y_pred, zero_division=0))

labels = sorted(y_train.unique())

confusion = confusion_matrix(y_val, y_pred, labels=labels)

confusion_df = pd.DataFrame(confusion, index=labels, columns=labels)

print("\nConfusion Matrix:")
print(confusion_df.to_string())

# Save the fitted pipeline.
MODEL_DIR.mkdir(parents=True, exist_ok=True)

import joblib

model_path = MODEL_DIR / "baseline_tfidf_logreg.joblib"
joblib.dump(baseline_model, model_path)

print(f"\nModel saved to: {model_path}")