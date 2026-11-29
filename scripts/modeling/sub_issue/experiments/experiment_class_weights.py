from pathlib import Path
import time
import joblib
import pandas as pd
import warnings

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from sklearn.exceptions import ConvergenceWarning


# Paths and configuration

PROJECT_ROOT = Path(__file__).resolve().parents[4]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "sub_issue" / "split" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "sub_issue" / "split" / "validation.csv"

BASELINE_MODEL_PATH = PROJECT_ROOT / "models" / "sub_issue" /"experiments" / "sub_issue_linearsvc.joblib"

MODEL_DIR = PROJECT_ROOT / "models" / "sub_issue" /"experiments"

REPORT_DIR = PROJECT_ROOT / "reports" / "sub_issue_classification" / "class_weight_experiments"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Sub-issue"

C_VALUE = 1.0
RANDOM_STATE = 42


# Load data

print("Loading training and validation data...", flush=True)

for path in (TRAIN_PATH, VALIDATION_PATH, BASELINE_MODEL_PATH):
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")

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
        raise ValueError(
            f"{name} data is missing columns: {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError(f"{name} dataset is empty.")

    for column in required_columns:
        if df[column].str.strip().eq("").any():
            raise ValueError(
                f"{name} data contains blank values in '{column}'."
            )

X_train = train_df[TEXT_COLUMN]
y_train = train_df[TARGET_COLUMN]

X_val = val_df[TEXT_COLUMN]
y_val = val_df[TARGET_COLUMN]

if set(y_train.unique()) != set(y_val.unique()):
    raise ValueError(
        "Training and validation datasets have different Sub-issue classes."
    )

print(f"Training samples: {len(X_train):,}")
print(f"Validation samples: {len(X_val):,}")
print(f"Training classes: {y_train.nunique()}")


# Load fitted baseline vectorizer

print("\nLoading baseline LinearSVC pipeline...", flush=True)

baseline_pipeline = joblib.load(BASELINE_MODEL_PATH)

if not isinstance(baseline_pipeline, Pipeline):
    raise TypeError("Baseline artifact is not an sklearn Pipeline.")

if "tfidf" not in baseline_pipeline.named_steps:
    raise ValueError("Baseline pipeline does not contain a TF-IDF step.")

if "classifier" not in baseline_pipeline.named_steps:
    raise ValueError("Baseline pipeline does not contain a classifier step.")

vectorizer = baseline_pipeline.named_steps["tfidf"]

if not isinstance(vectorizer, TfidfVectorizer):
    raise TypeError("The baseline TF-IDF step is not a TfidfVectorizer.")

if not hasattr(vectorizer, "vocabulary_"):
    raise ValueError("The baseline TF-IDF vectorizer is not fitted.")

baseline_classes = set(baseline_pipeline.named_steps["classifier"].classes_)

if baseline_classes != set(y_train.unique()):
    raise ValueError("Baseline model classes do not match training labels.")

print("Fitted TF-IDF vectorizer loaded.", flush=True)


# Transform training and validation data

print("\nTransforming training data...", flush=True)

start_time = time.perf_counter()
X_train_tfidf = vectorizer.transform(X_train)
train_transform_time = time.perf_counter() - start_time

print(
    f"Training transformation completed in "
    f"{train_transform_time:.2f} seconds.",
    flush=True,
)

print("\nTransforming validation data...", flush=True)

start_time = time.perf_counter()
X_val_tfidf = vectorizer.transform(X_val)
validation_transform_time = time.perf_counter() - start_time

print(
    f"Validation transformation completed in "
    f"{validation_transform_time:.2f} seconds.",
    flush=True,
)

print(f"Training matrix shape: {X_train_tfidf.shape}")
print(f"Validation matrix shape: {X_val_tfidf.shape}")


# Train class-weighted LinearSVC

print("\nTraining class-weighted LinearSVC...", flush=True)

weighted_model = LinearSVC(
    C=C_VALUE,
    class_weight="balanced",
    dual="auto",
    max_iter=1000,
    random_state=RANDOM_STATE,
)

with warnings.catch_warnings(record=True) as caught_warnings:
    warnings.simplefilter("always", ConvergenceWarning)

    start_time = time.perf_counter()

    weighted_model.fit(X_train_tfidf, y_train)

    training_time = time.perf_counter() - start_time

for warning in caught_warnings:
    if issubclass(warning.category, ConvergenceWarning):
        print(f"Convergence warning: {warning.message}", flush=True)

print(f"Training completed in {training_time:.2f} seconds.", flush=True)

print(f"Iterations: {weighted_model.n_iter_}", flush=True)


# Validation predictions

print("\nGenerating validation predictions...", flush=True)

start_time = time.perf_counter()

y_pred = weighted_model.predict(X_val_tfidf)

prediction_time = time.perf_counter() - start_time

print(f"Prediction completed in {prediction_time:.2f} seconds.", flush=True)


# Calculate metrics

print("\nCalculating evaluation metrics...", flush=True)

accuracy = accuracy_score(y_val, y_pred)

macro_precision = precision_score(y_val, y_pred, average="macro", zero_division=0)

macro_recall = recall_score(y_val, y_pred, average="macro", zero_division=0)

macro_f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)

weighted_precision = precision_score(y_val, y_pred, average="weighted", zero_division=0)

weighted_recall = recall_score(y_val, y_pred, average="weighted", zero_division=0)

weighted_f1 = f1_score(y_val, y_pred, average="weighted", zero_division=0)


# Display results

print("\n" + "=" * 60)
print("CLASS-WEIGHTED LINEARSVC RESULTS")
print("=" * 60)

print(f"Accuracy:          {accuracy:.4f}")
print(f"Macro Precision:   {macro_precision:.4f}")
print(f"Macro Recall:      {macro_recall:.4f}")
print(f"Macro F1:          {macro_f1:.4f}")
print(f"Weighted Precision:{weighted_precision:.4f}")
print(f"Weighted Recall:   {weighted_recall:.4f}")
print(f"Weighted F1:       {weighted_f1:.4f}")

print(f"\nTraining time:     {training_time:.2f} seconds")
print(f"Prediction time:   {prediction_time:.2f} seconds")
print(f"Iterations:        {weighted_model.n_iter_}")


# Save classification report

labels = weighted_model.classes_

report = classification_report(y_val, y_pred, labels=labels, output_dict=True, zero_division=0)

report_df = pd.DataFrame(report).transpose()

report_path = REPORT_DIR / "linearsvc_balanced_classification_report.csv"

report_df.to_csv(report_path)


# Save confusion matrix

cm = confusion_matrix(y_val, y_pred, labels=labels)

cm_df = pd.DataFrame(cm, index=labels, columns=labels)

cm_path = REPORT_DIR / "linearsvc_balanced_confusion_matrix.csv"

cm_df.to_csv(cm_path)


# Save overall metrics

metrics = {
    "model": "LinearSVC",
    "class_weight": "balanced",
    "C": C_VALUE,
    "accuracy": accuracy,
    "macro_precision": macro_precision,
    "macro_recall": macro_recall,
    "macro_f1": macro_f1,
    "weighted_precision": weighted_precision,
    "weighted_recall": weighted_recall,
    "weighted_f1": weighted_f1,
    "training_time_seconds": training_time,
    "prediction_time_seconds": prediction_time,
    "train_transform_time_seconds": train_transform_time,
    "validation_transform_time_seconds": validation_transform_time,
    "iterations": weighted_model.n_iter_,
    "train_samples": len(X_train),
    "validation_samples": len(X_val),
    "classes": y_train.nunique(),
}

metrics_df = pd.DataFrame([metrics])

metrics_path = REPORT_DIR / "linearsvc_balanced_metrics.csv"

metrics_df.to_csv(metrics_path, index=False)


# Save weighted model pipeline

print("\nSaving weighted model pipeline...", flush=True)

weighted_pipeline = Pipeline(
    steps=[
        ("tfidf", vectorizer),
        ("classifier", weighted_model),
    ]
)

model_path = MODEL_DIR / "sub_issue_linearsvc_balanced.joblib"

joblib.dump(weighted_pipeline, model_path)


# Completion

print("\n" + "=" * 60)
print("EXPERIMENT COMPLETED")
print("=" * 60)

print(f"Model: {model_path}")
print(f"Classification report: {report_path}")
print(f"Confusion matrix: {cm_path}")
print(f"Metrics: {metrics_path}")