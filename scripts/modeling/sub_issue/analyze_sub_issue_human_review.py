import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import f1_score


# Project paths and configuration

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "sub_issue" / "split"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "sub_issue_classification" / "human_review"

MODEL_PATH = PROJECT_ROOT / "models" / "sub_issue" / "final" / "sub_issue_linearsvc.joblib"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VAL_PATH = DATA_DIR / "validation.csv"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Sub-issue"

THRESHOLDS = [0.25, 0.50, 0.75, 1.00]


# Validate model path

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")


# Load model

print("Loading Sub-issue LinearSVC pipeline...")

model_pipeline = joblib.load(MODEL_PATH)

if not hasattr(model_pipeline, "named_steps"):
    raise ValueError("Loaded model is not a valid sklearn pipeline.")

if not {"tfidf", "classifier"}.issubset(model_pipeline.named_steps):
    raise ValueError(
        "The model pipeline must contain 'tfidf' and 'classifier' steps."
    )

vectorizer = model_pipeline.named_steps["tfidf"]
model_classifier = model_pipeline.named_steps["classifier"]

if not hasattr(model_classifier, "decision_function"):
    raise ValueError("The classifier does not support decision_function.")

if len(model_classifier.classes_) < 2:
    raise ValueError("At least two classes are required for margin analysis.")

print("Pipeline loaded successfully.")
print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}")
print(f"Number of classes: {len(model_classifier.classes_)}")


# Load validation data

print("\nLoading Sub-issue validation data...")

if not VAL_PATH.is_file():
    raise FileNotFoundError(f"Validation dataset not found: {VAL_PATH}")

val_df = pd.read_csv(
    VAL_PATH,
    dtype=str,
    keep_default_na=False,
)

if val_df.empty:
    raise ValueError("Validation dataset is empty.")

required_columns = [TEXT_COLUMN, TARGET_COLUMN]

missing_columns = [
    column for column in required_columns
    if column not in val_df.columns
]

if missing_columns:
    raise ValueError(f"Missing validation columns: {missing_columns}")

if val_df[required_columns].apply(
    lambda column: column.str.strip().eq("")
).any().any():
    raise ValueError("Validation data contains empty text or labels.")

unknown_labels = set(val_df[TARGET_COLUMN].unique()) - set(model_classifier.classes_)

if unknown_labels:
    raise ValueError(
        f"Validation data contains labels unknown to the model: "
        f"{sorted(unknown_labels)}"
    )

print(f"Validation records: {len(val_df):,}")


# Calculate decision scores

print("\nEvaluating Sub-issue decision scores...")

all_scores = model_pipeline.decision_function(val_df[TEXT_COLUMN])

all_predictions = model_classifier.classes_[all_scores.argmax(axis=1)]

top_two_scores = np.partition(all_scores, -2, axis=1)[:, -2:]

all_margins = top_two_scores.max(axis=1) - top_two_scores.min(axis=1)

actual_labels = val_df[TARGET_COLUMN].to_numpy()

correct_predictions = all_predictions == actual_labels

print(f"Decision score matrix shape: {all_scores.shape}")
print(f"Validation samples: {len(all_margins):,}")
print(f"Correct predictions: {correct_predictions.sum():,}")
print(f"Incorrect predictions: {(~correct_predictions).sum():,}")


# Margin statistics

margin_statistics = (
    pd.DataFrame({
        "Margin": all_margins,
        "Prediction Status": np.where(
            correct_predictions,
            "Correct",
            "Incorrect",
        ),
    })
    .groupby("Prediction Status")["Margin"]
    .describe()
)

print("\nMargin statistics:")
print(margin_statistics.round(4).to_string())


# Human-review threshold analysis

total_samples = len(all_margins)
total_errors = int((~correct_predictions).sum())

results = []

for threshold in THRESHOLDS:

    needs_review = all_margins < threshold
    auto_accepted = ~needs_review

    reviewed_count = int(needs_review.sum())
    accepted_count = int(auto_accepted.sum())

    accepted_correct = int((correct_predictions & auto_accepted).sum())

    errors_captured = int(((~correct_predictions) & needs_review).sum())

    accepted_macro_f1 = (
        f1_score(
            actual_labels[auto_accepted],
            all_predictions[auto_accepted],
            labels=model_classifier.classes_,
            average="macro",
            zero_division=0,
        )
        if accepted_count
        else 0
    )

    results.append({
        "Threshold": threshold,
        "Coverage (%)": accepted_count / total_samples * 100,
        "Review Rate (%)": reviewed_count / total_samples * 100,
        "Accuracy of Auto-Accepted (%)": (
            accepted_correct / accepted_count * 100
            if accepted_count else 0
        ),
        "Errors Sent for Review (%)": (
            errors_captured / total_errors * 100
            if total_errors else 0
        ),
        "Macro-F1 of Auto-Accepted (%)": accepted_macro_f1 * 100,
    })

threshold_results = pd.DataFrame(results)

print("\nSub-issue Human Review Threshold Analysis:")
print(threshold_results.round(2).to_string(index=False))


# Save aggregate results

margin_statistics.to_csv(OUTPUT_DIR / "sub_issue_decision_margin_statistics.csv")

threshold_results.to_csv(OUTPUT_DIR / "sub_issue_human_review_threshold_analysis.csv", index=False)

print("\nHuman-review analysis results saved:")
print(f"Output directory: {OUTPUT_DIR.relative_to(PROJECT_ROOT)}")