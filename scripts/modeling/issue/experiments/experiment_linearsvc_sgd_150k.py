from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from sklearn.pipeline import Pipeline
from sklearn.exceptions import ConvergenceWarning


# CONFIGURATION

RANDOM_STATE = 42
MAX_FEATURES = 150_000

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Issue"

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "issue" / "split"

TRAIN_PATH = DATA_DIR / "train.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"

MODEL_DIR = PROJECT_ROOT / "models" / "issue" / "experiments"

REPORT_DIR = PROJECT_ROOT / "reports" / "issue_classification" / "experiments"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# HELPER FUNCTION: SAVE EXPERIMENT RESULTS

def save_experiment_results(
    model_name,
    pipeline,
    y_val,
    y_pred,
    training_time,
    prediction_time,
    experiment_id,
    labels,
):

    print(f"\nSaving results for {model_name}...", flush=True)

    # Calculate metrics
    accuracy = accuracy_score(y_val, y_pred)

    macro_f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)

    weighted_f1 = f1_score(y_val, y_pred, average="weighted", zero_division=0)

    # Classification report
    report = classification_report(y_val, y_pred, output_dict=True, zero_division=0)

    report_df = pd.DataFrame(report).transpose()

    report_path = REPORT_DIR / f"{model_name}_150k_report.csv"

    report_df.to_csv(report_path)

    # Confusion matrix
    cm = confusion_matrix(y_val, y_pred, labels=labels)

    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    cm_path = REPORT_DIR / f"{model_name}_150k_confusion_matrix.csv"

    cm_df.to_csv(cm_path)

    # Validation predictions
    predictions_df = pd.DataFrame({
        "actual_issue": np.asarray(y_val),
        "predicted_issue": np.asarray(y_pred),
        "correct": np.asarray(y_val) == np.asarray(y_pred),
    })

    predictions_path = REPORT_DIR / f"{model_name}_150k_predictions.csv"

    predictions_df.to_csv(predictions_path, index=False)

    # Experiment metrics
    metrics = {
        "experiment_id": experiment_id,
        "model": model_name,
        "features": "TF-IDF unigrams and bigrams",
        "max_features": MAX_FEATURES,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "training_time_seconds": training_time,
        "prediction_time_seconds": prediction_time,
        "vocabulary_size": len(pipeline.named_steps["tfidf"].vocabulary_),
        "validation_records": len(y_val),
        "number_of_categories": len(labels),
    }

    metrics_df = pd.DataFrame([metrics])

    metrics_path = REPORT_DIR / f"{model_name}_150k_metrics.csv"

    metrics_df.to_csv(metrics_path, index=False)

    # Update combined experiment results
    summary_path = REPORT_DIR / "issue_experiment_results.csv"

    if summary_path.exists():
        existing = pd.read_csv(summary_path)

        combined = pd.concat(
            [existing, metrics_df],
            ignore_index=True,
        )
    else:
        combined = metrics_df

    combined.to_csv(summary_path, index=False)

    print("\n" + "=" * 65, flush=True)
    print(f"{model_name.upper()} VALIDATION RESULTS", flush=True)
    print("=" * 65, flush=True)

    print(f"Accuracy:       {accuracy:.4f}", flush=True)
    print(f"Macro-F1:       {macro_f1:.4f}", flush=True)
    print(f"Weighted-F1:    {weighted_f1:.4f}", flush=True)
    print(f"Training time:  {training_time:.2f} seconds", flush=True)
    print(f"Prediction time:{prediction_time:.2f} seconds", flush=True)

    print(f"\nReport saved: {report_path}", flush=True)
    print(f"Confusion matrix saved: {cm_path}", flush=True)
    print(f"Predictions saved: {predictions_path}", flush=True)
    print(f"Metrics saved: {metrics_path}", flush=True)

    return metrics


# LOAD DATA

print("\nLoading Issue classification datasets...", flush=True)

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

    if dataset[[TEXT_COLUMN, TARGET_COLUMN]].apply(
        lambda column: column.str.strip().eq("")
    ).any().any():
        raise ValueError(f"Blank narratives or labels found in {name} dataset.")

X_train_text = train_df[TEXT_COLUMN]
y_train = train_df[TARGET_COLUMN]

X_val_text = val_df[TEXT_COLUMN]
y_val = val_df[TARGET_COLUMN]

labels = sorted(y_train.unique())

print(f"Training records: {len(X_train_text):,}", flush=True)
print(f"Validation records: {len(X_val_text):,}", flush=True)
print(f"Number of categories: {len(labels)}", flush=True)

if set(y_train.unique()) != set(y_val.unique()):
    raise ValueError(
        "Training and validation datasets do not contain the same Issue categories."
    )


# FIT TF-IDF ON TRAINING DATA ONLY

print("\nBuilding TF-IDF vectorizer...", flush=True)

vectorizer = TfidfVectorizer(
    lowercase=True,
    strip_accents="unicode",
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    max_features=MAX_FEATURES,
    sublinear_tf=True,
    dtype=np.float32,
)

print("\nFitting TF-IDF on training data...", flush=True)

start_time = time.perf_counter()

X_train = vectorizer.fit_transform(X_train_text)

vectorization_time = time.perf_counter() - start_time

print("Training TF-IDF transformation completed.", flush=True)
print(f"Training matrix: {X_train.shape}", flush=True)
print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}", flush=True)
print(f"Non-zero values: {X_train.nnz:,}", flush=True)
print(f"Vectorization time: {vectorization_time:.2f} seconds", flush=True)

# TRANSFORM VALIDATION DATA

print("\nTransforming validation data...", flush=True)

start_time = time.perf_counter()

X_val = vectorizer.transform(X_val_text)

validation_transform_time = time.perf_counter() - start_time

print(f"Validation matrix: {X_val.shape}", flush=True)
print(
    f"Validation transformation time: "
    f"{validation_transform_time:.2f} seconds", flush=True,
)


# MODEL CONFIGURATIONS

models = [
    (
        "issue_linearsvc",
        LinearSVC(
            C=1.0,
            dual="auto",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
    ),
    (
        "issue_sgd_hinge",
        SGDClassifier(
            loss="hinge",
            penalty="l2",
            alpha=0.0001,
            max_iter=1000,
            tol=0.001,
            random_state=RANDOM_STATE,
        ),
    ),
]


# TRAIN AND EVALUATE MODELS

experiment_results = []

for model_name, classifier in models:

    print("\n" + "=" * 65, flush=True)
    print(f"STARTING: {model_name.upper()}", flush=True)
    print("=" * 65, flush=True)

    pipeline = Pipeline([
        ("tfidf", vectorizer),
        ("classifier", classifier),
    ])

    # Training
    print("\nTraining classifier...", flush=True)

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", ConvergenceWarning)

        start_time = time.perf_counter()

        classifier.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

    for warning in caught_warnings:
        if issubclass(warning.category, ConvergenceWarning):
            print(f"Convergence warning for {model_name}: {warning.message}", flush=True)

    print(f"Training completed in {training_time:.2f} seconds.", flush=True)

    # Save the fitted pipeline BEFORE prediction
    model_path = MODEL_DIR / f"{model_name}_150k.joblib"

    joblib.dump(pipeline, model_path)

    print(f"Model checkpoint saved: {model_path}", flush=True)

    # Prediction
    print("\nGenerating validation predictions...", flush=True)

    start_time = time.perf_counter()

    y_pred = classifier.predict(X_val)

    prediction_time = time.perf_counter() - start_time

    print("Predictions generated.", flush=True)

    # Evaluation and saving
    metrics = save_experiment_results(
        model_name=model_name,
        pipeline=pipeline,
        y_val=y_val,
        y_pred=y_pred,
        training_time=training_time,
        prediction_time=prediction_time,
        labels=labels,
    )

    experiment_results.append(metrics)

    print(f"\n{model_name} completed and all results saved.", flush=True)


# FINAL COMPARISON

comparison_df = pd.DataFrame(experiment_results)

comparison_path = REPORT_DIR / "issue_150k_experiment_comparison.csv"

comparison_df.to_csv(comparison_path, index=False)

print("\n" + "=" * 65, flush=True)
print("ISSUE MODEL COMPARISON COMPLETED", flush=True)
print("=" * 65, flush=True)

print(
    comparison_df[
        [
            "model",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "training_time_seconds",
        ]
    ].to_string(index=False),
    flush=True,
)

print(f"\nFinal comparison saved: {comparison_path}", flush=True)
print("\nAll experiments completed successfully.", flush=True)