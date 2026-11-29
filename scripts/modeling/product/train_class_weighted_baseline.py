from pathlib import Path
import time

import joblib
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[3]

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

# Check for empty datasets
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
        raise ValueError(
            f"{set_name} data contains {empty_text} empty narratives."
        )

    if empty_labels > 0:
        raise ValueError(
            f"{set_name} data contains {empty_labels} empty Product labels."
        )

# Separate features and target.
X_train = train_df[TEXT_COLUMN]
y_train = train_df[TARGET_COLUMN]

X_val = val_df[TEXT_COLUMN]
y_val = val_df[TARGET_COLUMN]

# Check that training and validation sets contain the same classes.
labels = sorted(y_train.unique())

if set(labels) != set(y_val.unique()):
    raise ValueError(
        "Training and validation data do not contain the same Product classes."
    )

# Create class weighted tfidf vectorizer and logistic regression pipeline.
weighted_model = Pipeline(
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
                dtype=np.float32,
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
                class_weight="balanced",
            )
        )
    ]
)

print("Training class weighted model...")
start_time = time.time()

weighted_model.fit(X_train, y_train)

training_seconds = time.time() - start_time

print(f"Training completed in {training_seconds:.2f} seconds.")

# Predict on the validation set.
print("\nEvaluating on class weighted model...")
y_pred = weighted_model.predict(X_val)

accuracy = accuracy_score(y_val, y_pred)
macro_f1 = f1_score(y_val, y_pred, average="macro")
weighted_f1 = f1_score(y_val, y_pred, average="weighted")

print("\nClass Weighted Validation Metrics:")
print(f"Accuracy:    {accuracy:.4f}")
print(f"Macro-F1:    {macro_f1:.4f}")
print(f"Weighted-F1: {weighted_f1:.4f}")

# Classification report and confusion matrix.
print("\nClassification Report:")
print(classification_report(y_val, y_pred, labels=labels, target_names=labels, zero_division=0))

confusion = confusion_matrix(y_val, y_pred, labels=labels)

confusion_df = pd.DataFrame(confusion, index=labels, columns=labels)

print("\nConfusion Matrix:")
print(confusion_df.to_string())

# Save the fitted pipeline.
MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / "weighted_tfidf_logreg.joblib"
joblib.dump(weighted_model, model_path)

print(f"\nModel saved to: {model_path}")