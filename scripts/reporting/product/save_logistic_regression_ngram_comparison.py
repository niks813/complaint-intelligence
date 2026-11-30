from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
)


# PATHS AND CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "product" / "split" / "validation.csv"

BASELINE_MODEL_DIR = PROJECT_ROOT / "models" / "product"

EXPERIMENT_MODEL_DIR = PROJECT_ROOT / "models" / "product" / "experiments"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "product_classification" / "experiments"

OUTPUT_PATH = OUTPUT_DIR / "logreg_ngram_comparison.csv"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Product"


# MODEL CONFIGURATIONS

MODEL_CONFIGS = [
    {
        "model_name": "Unigrams Logistic Regression",
        "filename": "tfidf_logreg_unigrams.joblib",
        "model_dir": EXPERIMENT_MODEL_DIR,
        "ngram_range": "(1, 1)",
        "min_df": 2,
        "C": 1,
        "class_weight": "None",
    },
    {
        "model_name": "Unigrams Weighted Logistic Regression",
        "filename": "tfidf_logreg_unigrams_weighted.joblib",
        "model_dir": EXPERIMENT_MODEL_DIR,
        "ngram_range": "(1, 1)",
        "min_df": 2,
        "C": 1,
        "class_weight": "balanced",
    },
    {
        "model_name": "Bigrams Logistic Regression",
        "filename": "baseline_tfidf_logreg.joblib",
        "model_dir": BASELINE_MODEL_DIR,
        "ngram_range": "(1, 2)",
        "min_df": 2,
        "C": 1,
        "class_weight": "None",
    },
    {
        "model_name": "Trigrams Logistic Regression",
        "filename": "trigram_tfidf_logreg_c20.joblib",
        "model_dir": EXPERIMENT_MODEL_DIR,
        "ngram_range": "(1, 3)",
        "min_df": 2,
        "C": 20,
        "class_weight": "None",
    },
]


# VALIDATE INPUT FILES

if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Validation dataset not found: {DATA_PATH}")

for config in MODEL_CONFIGS:
    model_path = config["model_dir"] / config["filename"]

    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")


# LOAD VALIDATION DATA

val_df = pd.read_csv(
    DATA_PATH,
    dtype=str,
    keep_default_na=False,
)

if val_df.empty:
    raise ValueError("Validation dataset is empty.")

for column in [TEXT_COLUMN, TARGET_COLUMN]:
    if column not in val_df.columns:
        raise ValueError(f"Missing required validation column: {column}")

if val_df[TEXT_COLUMN].str.strip().eq("").any():
    raise ValueError("Validation data contains empty narratives.")

if val_df[TARGET_COLUMN].str.strip().eq("").any():
    raise ValueError("Validation data contains empty Product labels.")

X_val = val_df[TEXT_COLUMN]
y_val = val_df[TARGET_COLUMN]


# EVALUATE SAVED MODELS

results = []

for config in MODEL_CONFIGS:

    model_path = config["model_dir"] / config["filename"]

    print(f"\nEvaluating: {config['model_name']}")

    model = joblib.load(model_path)

    y_pred = model.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)
    macro_f1 = f1_score(
        y_val,
        y_pred,
        average="macro",
    )
    weighted_f1 = f1_score(
        y_val,
        y_pred,
        average="weighted",
    )

    results.append(
        {
            "Model": config["model_name"],
            "N-gram Range": config["ngram_range"],
            "min_df": config["min_df"],
            "C": config["C"],
            "Class Weight": config["class_weight"],
            "Accuracy": accuracy,
            "Macro-F1": macro_f1,
            "Weighted-F1": weighted_f1,
        }
    )

    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Macro-F1:    {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")


# SAVE COMPARISON REPORT

results_df = pd.DataFrame(results)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results_df.to_csv(OUTPUT_PATH, index=False)

print("\nLOGISTIC REGRESSION N-GRAM COMPARISON")
print("=" * 75)

print(results_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

print(f"\nComparison report saved to: {OUTPUT_PATH}")