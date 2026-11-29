from pathlib import Path
import time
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

from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning

# PATHS AND CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parents[4]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "issue" / "split" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "issue" / "split" / "validation.csv"

ORIGINAL_MODEL_PATH = PROJECT_ROOT / "models" / "issue" / "experiments" / "issue_linearsvc_300k.joblib"

MODEL_DIR = PROJECT_ROOT / "models" / "issue" / "experiments"

REPORT_DIR = PROJECT_ROOT / "reports" / "issue_classification" / "experiments"

MODEL_NAME = "issue_linearsvc_balanced_300k"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Issue"

RANDOM_STATE = 42


# CREATE DIRECTORIES

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# LOAD DATA

print("Loading Issue classification datasets...", flush=True)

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
X_val_text = val_df[TEXT_COLUMN]

y_train = train_df[TARGET_COLUMN]
y_val = val_df[TARGET_COLUMN]

labels = sorted(y_train.unique())

if set(y_train.unique()) != set(y_val.unique()):
    raise ValueError(
        "Training and validation datasets do not contain "
        "the same Issue categories."
    )

print(f"Training records: {len(train_df):,}")
print(f"Validation records: {len(val_df):,}")
print(f"Issue categories: {len(labels)}")


# LOAD EXISTING 300K TF-IDF VECTORIZER

print("\nLoading existing 300k LinearSVC pipeline...", flush=True)

original_pipeline = joblib.load(ORIGINAL_MODEL_PATH)

vectorizer = original_pipeline.named_steps["tfidf"]

print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}",flush=True)


# TRANSFORM TRAINING AND VALIDATION DATA

print("\nTransforming training data...", flush=True)

start_time = time.perf_counter()

X_train = vectorizer.transform(X_train_text)

print(f"Training matrix shape: {X_train.shape}",flush=True)

print(f"Training transformation time: {time.perf_counter() - start_time:.2f} seconds",flush=True)


print("\nTransforming validation data...", flush=True)

start_time = time.perf_counter()

X_val = vectorizer.transform(X_val_text)

print(f"Validation matrix shape: {X_val.shape}",flush=True)

print(f"Validation transformation time: {time.perf_counter() - start_time:.2f} seconds",flush=True)


# Release original text references where possible
del X_train_text
del X_val_text


# BUILD AND TRAIN CLASS-WEIGHTED LINEARSVC

print("\nBuilding class-weighted LinearSVC...", flush=True)

classifier = LinearSVC(
    C=1.0,
    class_weight="balanced",
    dual="auto",
    max_iter=1000,
    random_state=RANDOM_STATE,
)

print("\nTraining LinearSVC...", flush=True)

with warnings.catch_warnings(record=True) as caught_warnings:
    warnings.simplefilter("always", ConvergenceWarning)

    start_time = time.perf_counter()

    classifier.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

for warning in caught_warnings:
    if issubclass(warning.category, ConvergenceWarning):
        print(f"Convergence warning: {warning.message}", flush=True)

print(f"\nTraining completed in {training_time:.2f} seconds",flush=True)

print(f"Iterations: {classifier.n_iter_}", flush=True)


# SAVE MODEL CHECKPOINT

pipeline = Pipeline([
        ("tfidf", vectorizer),
        ("classifier", classifier),
])

model_path = MODEL_DIR / f"{MODEL_NAME}.joblib"

joblib.dump(pipeline, model_path)

print(f"\nModel saved: {model_path}", flush=True)


# VALIDATION PREDICTIONS

print("\nGenerating validation predictions...", flush=True)

start_time = time.perf_counter()

y_pred = classifier.predict(X_val)

prediction_time = time.perf_counter() - start_time

print(f"Prediction time: {prediction_time:.2f} seconds",flush=True)


# CALCULATE METRICS

accuracy = accuracy_score(y_val, y_pred)

macro_precision = precision_score(y_val, y_pred, average="macro", zero_division=0)

macro_recall = recall_score(y_val, y_pred, average="macro", zero_division=0)

macro_f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)

weighted_precision = precision_score(y_val, y_pred, average="weighted", zero_division=0)

weighted_recall = recall_score(y_val, y_pred, average="weighted", zero_division=0)

weighted_f1 = f1_score(y_val, y_pred, average="weighted", zero_division=0)


# DISPLAY RESULTS

print("\n" + "=" * 65)
print("300K CLASS-WEIGHTED LINEARSVC VALIDATION RESULTS")
print("=" * 65)

print(f"Accuracy:           {accuracy:.4f}")
print(f"Macro Precision:    {macro_precision:.4f}")
print(f"Macro Recall:       {macro_recall:.4f}")
print(f"Macro F1:           {macro_f1:.4f}")
print(f"Weighted Precision: {weighted_precision:.4f}")
print(f"Weighted Recall:    {weighted_recall:.4f}")
print(f"Weighted F1:        {weighted_f1:.4f}")


# SAVE CLASSIFICATION REPORT

report = classification_report(y_val, y_pred, labels=labels, output_dict=True, zero_division=0)

report_df = pd.DataFrame(report).transpose()

report_path = REPORT_DIR / f"{MODEL_NAME}_report.csv"

report_df.to_csv(report_path)

print(f"\nClassification report saved: {report_path}")


# SAVE CONFUSION MATRIX

cm = confusion_matrix(y_val, y_pred, labels=labels)

cm_df = pd.DataFrame(cm, index=labels, columns=labels)

cm_path = REPORT_DIR / f"{MODEL_NAME}_confusion_matrix.csv"

cm_df.to_csv(cm_path)

print(f"Confusion matrix saved: {cm_path}")


# SAVE VALIDATION PREDICTIONS

predictions_df = pd.DataFrame(
    {
        "actual": y_val.to_numpy(),
        "predicted": y_pred,
    }
)

predictions_path = REPORT_DIR / f"{MODEL_NAME}_predictions.csv"

predictions_df.to_csv(predictions_path, index=False)

print(f"Predictions saved: {predictions_path}")


# SAVE METRICS

metrics = {
    "model": MODEL_NAME,
    "accuracy": accuracy,
    "macro_precision": macro_precision,
    "macro_recall": macro_recall,
    "macro_f1": macro_f1,
    "weighted_precision": weighted_precision,
    "weighted_recall": weighted_recall,
    "weighted_f1": weighted_f1,
    "training_time_seconds": training_time,
    "prediction_time_seconds": prediction_time,
    "iterations": classifier.n_iter_,
    "vocabulary_size": len(vectorizer.vocabulary_),
    "training_records": len(train_df),
    "validation_records": len(val_df),
}

metrics_df = pd.DataFrame([metrics])

metrics_path = REPORT_DIR / f"{MODEL_NAME}_metrics.csv"

metrics_df.to_csv(metrics_path, index=False)

print(f"Metrics saved: {metrics_path}")


# COMPLETION

print("\n" + "=" * 65)
print("300K CLASS-WEIGHTED LINEARSVC EXPERIMENT COMPLETED")
print("=" * 65)