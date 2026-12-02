import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.metrics import f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "product" / "split"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "product_classification" / "human_review"

MODEL_PATH = PROJECT_ROOT / "models" / "product" / "final" / "trigram_tfidf_linearsvc_c1_weighted.joblib"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

VAL_PATH = DATA_DIR / "validation.csv"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Product"

print("Loading class-weighted LinearSVC pipeline...")

model_pipeline = joblib.load(MODEL_PATH)

if not {"tfidf", "classifier"}.issubset(model_pipeline.named_steps):
    raise ValueError("The model pipeline must contain 'tfidf' and 'classifier' steps.")

vectorizer = model_pipeline.named_steps["tfidf"]
model_classifier = model_pipeline.named_steps["classifier"]

if not hasattr(model_classifier, "decision_function"):
    raise ValueError("The classifier does not support decision_function.")

if len(model_classifier.classes_) < 2:
    raise ValueError("At least two classes are required for margin analysis.")

print("Pipeline loaded successfully.")
print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}")
print(f"Number of classes: {len(model_classifier.classes_)}")

print("\nLoading validation data...")

if not VAL_PATH.is_file():
    raise FileNotFoundError(f"Validation dataset not found: {VAL_PATH}")

val_df = pd.read_csv(
    VAL_PATH,
    dtype=str,
    keep_default_na=False,
)

if val_df.empty:
    raise ValueError("Validation dataset is empty.")

if TEXT_COLUMN not in val_df.columns:
    raise ValueError(f"Missing column: {TEXT_COLUMN}")

if TARGET_COLUMN not in val_df.columns:
    raise ValueError(f"Missing column: {TARGET_COLUMN}")

unknown_labels = set(val_df[TARGET_COLUMN].unique()) - set(model_classifier.classes_)

if unknown_labels:
    raise ValueError(
        f"Validation data contains labels unknown to the model: "
        f"{sorted(unknown_labels)}"
    )

if val_df[[TEXT_COLUMN, TARGET_COLUMN]].apply(
    lambda column: column.str.strip().eq("")
).any().any():
    raise ValueError("Validation data contains empty text or labels.")

print("\nEvaluating decision scores across validation data...")

all_scores = model_pipeline.decision_function(val_df[TEXT_COLUMN])

all_predictions = model_classifier.classes_[all_scores.argmax(axis=1)]

top_two_scores = np.partition(all_scores, -2, axis=1)[:, -2:]

all_margins = top_two_scores.max(axis=1) - top_two_scores.min(axis=1)

correct_predictions = all_predictions == val_df[TARGET_COLUMN].to_numpy()

print(f"Validation samples: {len(all_margins):,}")
print(f"Correct predictions: {correct_predictions.sum():,}")
print(f"Incorrect predictions: {(~correct_predictions).sum():,}")

margin_statistics = (
    pd.DataFrame({
        "Margin": all_margins,
        "Prediction Status": np.where(correct_predictions, "Correct", "Incorrect"),
    })
    .groupby("Prediction Status")["Margin"]
    .describe()
)

print("\nMargin statistics:")
print(margin_statistics.round(4).to_string())

thresholds = [0.25, 0.50, 0.75, 1.00]

total_samples = len(all_margins)
total_errors = (~correct_predictions).sum()

results = []

for threshold in thresholds:

    needs_review = all_margins < threshold
    auto_accepted = ~needs_review

    reviewed_count = needs_review.sum()
    accepted_count = auto_accepted.sum()

    accepted_correct = (correct_predictions & auto_accepted).sum()

    errors_captured = ((~correct_predictions) & needs_review).sum()

    accepted_macro_f1 = (
        f1_score(
            val_df[TARGET_COLUMN].to_numpy()[auto_accepted],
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
            if total_errors else 0),
        "Macro-F1 of Auto-Accepted (%)": accepted_macro_f1 * 100,
    })

threshold_results = pd.DataFrame(results)

print("\nHuman Review Threshold Analysis:")
print(threshold_results.round(2).to_string(index=False))

# Save human-review analysis results

margin_statistics.to_csv(OUTPUT_DIR / "product_decision_margin_statistics.csv")

threshold_results.to_csv(OUTPUT_DIR / "product_human_review_threshold_analysis.csv", index=False)

print("\nHuman-review analysis results saved:")
print(f"Output directory: {OUTPUT_DIR.relative_to(PROJECT_ROOT)}")