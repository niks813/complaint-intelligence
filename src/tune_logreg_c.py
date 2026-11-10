from pathlib import Path
import time
import warnings

import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)
from sklearn.pipeline import Pipeline

# Configuration

DATA_DIR = Path("data/processed/split")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports/tuning")

BASELINE_PATH = MODEL_DIR / "baseline_tfidf_logreg.joblib"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Product"

C_VALUES = [0.01, 0.1, 1, 10, 100]

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load baseline pipeline

print("Loading baseline pipeline...")

baseline_pipeline = joblib.load(BASELINE_PATH)

# Reuse the already fitted TF-IDF vectorizer
vectorizer = baseline_pipeline.named_steps["tfidf"]

# Get the original Logistic Regression configuration
baseline_classifier = baseline_pipeline.named_steps["classifier"]

print("\nBaseline configuration:")
print(f"Original C: {baseline_classifier.C}")
print(f"Solver: {baseline_classifier.solver}")
print(f"Max iterations: {baseline_classifier.max_iter}")
print(f"Class weights: {baseline_classifier.class_weight}")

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

# Transform text using existing TF-IDF vectorizer

print("\nTransforming training data...")

X_train_tfidf = vectorizer.transform(X_train)

print("Transforming validation data...")

X_val_tfidf = vectorizer.transform(X_val)

print("\nTF-IDF feature shapes:")
print(f"Training: {X_train_tfidf.shape}")
print(f"Validation: {X_val_tfidf.shape}")

# Train and evaluate different C values

results = []

report_path = REPORT_DIR / "logreg_c_classification_reports.txt"

with open(report_path, "w", encoding="utf-8") as report_file:

    for C in C_VALUES:

        print(f"\n{'=' * 55}")
        print(f"Training Logistic Regression with C={C}")
        print("=" * 55)

        # Clone original classifier and change only C
        model = clone(baseline_classifier)
        model.set_params(C=C)

        start_time = time.time()

        with warnings.catch_warnings(record=True) as caught_warnings:

            warnings.simplefilter("always", ConvergenceWarning)

            model.fit(X_train_tfidf, y_train)

        training_time = time.time() - start_time

        convergence_warning = any(
            issubclass(w.category, ConvergenceWarning)
            for w in caught_warnings
        )

        # Validation predictions
        print("Evaluating on validation set...")

        y_pred = model.predict(X_val_tfidf)

        accuracy = accuracy_score(y_val, y_pred)

        macro_f1 = f1_score(
            y_val,
            y_pred,
            average="macro"
        )

        weighted_f1 = f1_score(
            y_val,
            y_pred,
            average="weighted"
        )

        iterations = int(max(model.n_iter_))

        # Store experiment results
        results.append({
            "C": C,
            "Accuracy": accuracy,
            "Macro_F1": macro_f1,
            "Weighted_F1": weighted_f1,
            "Training_Time": training_time,
            "Iterations": iterations,
            "Convergence_Warning": convergence_warning
        })

        # Save individual model
        model_path = MODEL_DIR / f"logreg_c_{C}.joblib"

        experiment_pipeline = Pipeline([
        ("tfidf", vectorizer),
        ("classifier", model)
        ])

        joblib.dump(experiment_pipeline, model_path)

        # Generate detailed classification report
        class_report = classification_report(
            y_val,
            y_pred,
            labels=labels,
            zero_division=0
        )

        report_file.write(f"\n{'=' * 65}\n")
        report_file.write(f"CLASSIFICATION REPORT: C={C}\n")
        report_file.write(f"{'=' * 65}\n")
        report_file.write(class_report)
        report_file.write("\n")

        print(f"Training time: {training_time:.2f} seconds")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro-F1: {macro_f1:.4f}")
        print(f"Weighted-F1: {weighted_f1:.4f}")
        print(f"Iterations: {iterations}")
        print(f"Convergence warning: {convergence_warning}")
        print(f"Model saved: {model_path}")

# Save experiment comparison

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro_F1",
    ascending=False
)

results_path = REPORT_DIR / "logreg_c_tuning_results.csv"

results_df.to_csv(results_path, index=False)

print("\n" + "=" * 65)
print("LOGISTIC REGRESSION C TUNING RESULTS")
print("=" * 65)

print(results_df.to_string(index=False))

print(f"\nResults saved: {results_path}")
print(f"Classification reports saved: {report_path}")

print("\nHyperparameter experiment completed.")