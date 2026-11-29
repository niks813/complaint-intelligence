import joblib
import pandas as pd
import numpy as np

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "product" / "split"

MODEL_PATH = PROJECT_ROOT / "models" / "product" / "final" / "trigram_tfidf_linearsvc_c1_weighted.joblib"

RANDOM_STATE = 42

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

VAL_PATH = DATA_DIR / "validation.csv"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Product"

print("Loading class-weighted LinearSVC pipeline...")

model_pipeline = joblib.load(MODEL_PATH)

vectorizer = model_pipeline.named_steps["tfidf"]
model_classifier = model_pipeline.named_steps["classifier"]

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

if val_df[[TEXT_COLUMN, TARGET_COLUMN]].eq("").any().any():
    raise ValueError("Validation data contains empty text or labels.")

# Select five validation examples

if len(val_df) < 5:
    raise ValueError("Validation dataset must contain at least five samples.")

sample_df = val_df.sample(
    n=5,
    random_state=RANDOM_STATE,
).reset_index(drop=True)

X_sample = sample_df[TEXT_COLUMN]
y_actual = sample_df[TARGET_COLUMN]

print(f"Selected samples: {len(X_sample)}")
print("Validation data loaded successfully.")

print("\nCalculating decision scores...")

decision_scores = model_pipeline.decision_function(X_sample)

print(f"Decision score matrix shape: {decision_scores.shape}")
print("\nDecision scores:")
print(decision_scores)

print("\nAnalyzing decision scores...")

predicted_indices = decision_scores.argmax(axis=1)

predicted_products = model_classifier.classes_[predicted_indices]

sorted_scores = pd.DataFrame(decision_scores).apply(
    lambda row: row.nlargest(2).values,
    axis=1,
)

top_scores = sorted_scores.apply(lambda x: x[0])
second_scores = sorted_scores.apply(lambda x: x[1])

score_margin = top_scores - second_scores

results_df = pd.DataFrame({
    "Actual Product": y_actual,
    "Predicted Product": predicted_products,
    "Top Score": top_scores,
    "Second Score": second_scores,
    "Score Margin": score_margin,
})

results_df["Correct Prediction"] = (
    results_df["Actual Product"] == results_df["Predicted Product"]
)

print(results_df.to_string(index=False))

print("\nEvaluating decision scores across validation data...")

all_scores = model_pipeline.decision_function(val_df[TEXT_COLUMN])

all_predictions = model_classifier.classes_[all_scores.argmax(axis=1)]

top_two_scores = np.partition(all_scores, -2, axis=1,)[:, -2:]

all_margins = (
    top_two_scores.max(axis=1) -
    top_two_scores.min(axis=1)
)

correct_predictions = (
    all_predictions == val_df[TARGET_COLUMN].to_numpy()
)

print(f"Validation samples: {len(all_margins):,}")
print(f"Correct predictions: {correct_predictions.sum():,}")
print(f"Incorrect predictions: {(~correct_predictions).sum():,}")

print("\nMargin statistics:")

print(pd.DataFrame({
        "Margin": all_margins,
        "Prediction Status": np.where(
            correct_predictions,
            "Correct",
            "Incorrect",
        ),
    }).groupby("Prediction Status")["Margin"].describe()
)

thresholds = [0.25, 0.50, 0.75, 1.00]

total_samples = len(all_margins)
total_errors = (~correct_predictions).sum()

results = []

for threshold in thresholds:

    needs_review = all_margins < threshold
    auto_accepted = ~needs_review

    reviewed_count = needs_review.sum()
    accepted_count = auto_accepted.sum()

    accepted_correct = (
        correct_predictions & auto_accepted
    ).sum()

    errors_captured = (
        (~correct_predictions) & needs_review
    ).sum()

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
        ),
    })

threshold_results = pd.DataFrame(results)

print("\nHuman Review Threshold Analysis:")
print(threshold_results.round(2).to_string(index=False))