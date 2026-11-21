from pathlib import Path
from time import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)


# PATHS AND CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data/processed/issue/split/train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data/processed/issue/split/validation.csv"

MODEL_DIR = PROJECT_ROOT / "models/issue"

REPORT_DIR = PROJECT_ROOT / "reports/issue_classification/experiments"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

ORIGINAL_MODEL_PATH = MODEL_DIR / "issue_linearsvc_150k.joblib"

MODEL_NAME = "issue_linearsvc_balanced_150k"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Issue"

RANDOM_STATE = 42


# LOAD DATA

print("\nLoading Issue classification datasets...", flush=True)

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)

X_train_text = train_df[TEXT_COLUMN].fillna("")
y_train = train_df[TARGET_COLUMN]

X_val_text = validation_df[TEXT_COLUMN].fillna("")
y_val = validation_df[TARGET_COLUMN]

labels = sorted(y_train.unique())

print(f"Training records: {len(train_df):,}", flush=True)
print(f"Validation records: {len(validation_df):,}", flush=True)
print(f"Issue categories: {len(labels)}", flush=True)


# LOAD PREVIOUSLY FITTED TF-IDF VECTORIZER

print("\nLoading existing unweighted LinearSVC model...", flush=True)

if not ORIGINAL_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Original model not found: {ORIGINAL_MODEL_PATH}"
    )

original_pipeline = joblib.load(ORIGINAL_MODEL_PATH)

vectorizer = original_pipeline.named_steps["tfidf"]

print("Previously fitted TF-IDF vectorizer loaded.", flush=True)
print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}", flush=True)

print("\nNo TF-IDF fitting will be performed.", flush=True)


# TRANSFORM TRAINING AND VALIDATION DATA

print("\nTransforming training data...", flush=True)

start_time = time()

X_train = vectorizer.transform(X_train_text)

training_transform_time = time() - start_time

print(f"Training matrix shape: {X_train.shape}", flush=True)
print(
    f"Training transformation time: "
    f"{training_transform_time:.2f} seconds",
    flush=True,
)

print("\nTransforming validation data...", flush=True)

start_time = time()

X_val = vectorizer.transform(X_val_text)

validation_transform_time = time() - start_time

print(f"Validation matrix shape: {X_val.shape}", flush=True)
print(
    f"Validation transformation time: "
    f"{validation_transform_time:.2f} seconds",
    flush=True,
)


# TRAIN CLASS-WEIGHTED LINEARSVC

print("\nBuilding class-weighted LinearSVC...", flush=True)

classifier = LinearSVC(
    C=1.0,
    class_weight="balanced",
    dual="auto",
    max_iter=1000,
    random_state=RANDOM_STATE,
)

print("\nTraining classifier...", flush=True)

start_time = time()

classifier.fit(X_train, y_train)

training_time = time() - start_time

print(f"\nTraining completed in {training_time:.2f} seconds", flush=True)
print(f"Iterations: {classifier.n_iter_}", flush=True)


# SAVE NEW PIPELINE

pipeline = Pipeline([
    ("tfidf", vectorizer),
    ("classifier", classifier),
])

model_path = MODEL_DIR / f"{MODEL_NAME}.joblib"

joblib.dump(pipeline, model_path)

print(f"\nModel saved: {model_path}", flush=True)


# VALIDATION PREDICTIONS

print("\nGenerating validation predictions...", flush=True)

start_time = time()

y_pred = classifier.predict(X_val)

prediction_time = time() - start_time

print(f"Prediction time: {prediction_time:.2f} seconds", flush=True)


# EVALUATION METRICS

accuracy = accuracy_score(y_val, y_pred)

macro_precision, macro_recall, macro_f1, _ = (
    precision_recall_fscore_support(
        y_val,
        y_pred,
        average="macro",
        zero_division=0,
    )
)

weighted_precision, weighted_recall, weighted_f1, _ = (
    precision_recall_fscore_support(
        y_val,
        y_pred,
        average="weighted",
        zero_division=0,
    )
)

print("\n" + "=" * 65)
print("CLASS-WEIGHTED LINEARSVC VALIDATION RESULTS")
print("=" * 65)

print(f"Accuracy:           {accuracy:.4f}")
print(f"Macro Precision:    {macro_precision:.4f}")
print(f"Macro Recall:       {macro_recall:.4f}")
print(f"Macro F1:           {macro_f1:.4f}")
print(f"Weighted Precision: {weighted_precision:.4f}")
print(f"Weighted Recall:    {weighted_recall:.4f}")
print(f"Weighted F1:        {weighted_f1:.4f}")


# CLASSIFICATION REPORT

report = classification_report(
    y_val,
    y_pred,
    labels=labels,
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(report).transpose()

report_path = REPORT_DIR / f"{MODEL_NAME}_report.csv"

report_df.to_csv(report_path)

print(f"\nClassification report saved: {report_path}", flush=True)


# CONFUSION MATRIX

cm = confusion_matrix(
    y_val,
    y_pred,
    labels=labels,
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels,
)

cm_path = REPORT_DIR / f"{MODEL_NAME}_confusion_matrix.csv"

cm_df.to_csv(cm_path)

print(f"Confusion matrix saved: {cm_path}", flush=True)


# SAVE VALIDATION PREDICTIONS

predictions_df = pd.DataFrame({
    "validation_row_index": validation_df.index,
    "actual_issue": y_val.to_numpy(),
    "predicted_issue": y_pred,
    "is_correct": y_val.to_numpy() == y_pred,
})

predictions_path = REPORT_DIR / f"{MODEL_NAME}_predictions.csv"

predictions_df.to_csv(predictions_path, index=False)

print(f"Predictions saved: {predictions_path}", flush=True)


# SAVE EXPERIMENT METRICS

metrics_df = pd.DataFrame([{
    "experiment": MODEL_NAME,
    "model": "LinearSVC",
    "class_weight": "balanced",
    "max_features": len(vectorizer.vocabulary_),
    "ngram_range": "(1, 2)",
    "C": 1.0,
    "accuracy": accuracy,
    "macro_precision": macro_precision,
    "macro_recall": macro_recall,
    "macro_f1": macro_f1,
    "weighted_precision": weighted_precision,
    "weighted_recall": weighted_recall,
    "weighted_f1": weighted_f1,
    "training_transform_time_seconds": training_transform_time,
    "validation_transform_time_seconds": validation_transform_time,
    "training_time_seconds": training_time,
    "prediction_time_seconds": prediction_time,
    "vocabulary_size": len(vectorizer.vocabulary_),
    "training_samples": len(train_df),
    "validation_samples": len(validation_df),
    "number_of_classes": len(labels),
    "random_state": RANDOM_STATE,
    "completed_at": datetime.now().isoformat(timespec="seconds"),
}])

metrics_path = REPORT_DIR / f"{MODEL_NAME}_metrics.csv"

metrics_df.to_csv(metrics_path, index=False)

print(f"Experiment metrics saved: {metrics_path}", flush=True)


# COMPLETION

print("\n" + "=" * 65)
print("CLASS-WEIGHTED LINEARSVC EXPERIMENT COMPLETED")
print("=" * 65)

print(f"Model: {model_path}")
print(f"Report: {report_path}")
print(f"Confusion matrix: {cm_path}")
print(f"Predictions: {predictions_path}")
print(f"Metrics: {metrics_path}")