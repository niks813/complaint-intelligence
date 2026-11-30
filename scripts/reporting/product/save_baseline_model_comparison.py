from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "product" / "split" / "validation.csv"

BASELINE_MODEL_PATH = PROJECT_ROOT / "models" / "product" / "baseline_tfidf_logreg.joblib"

WEIGHTED_MODEL_PATH = PROJECT_ROOT / "models" / "product" / "experiments" / "weighted_tfidf_logreg.joblib"

OUTPUT_PATH = PROJECT_ROOT / "reports" / "product_classification" / "baseline" / "baseline_model_comparison.csv"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Product"


def main():

    # Check required files.
    required_files = [
        DATA_PATH,
        BASELINE_MODEL_PATH,
        WEIGHTED_MODEL_PATH,
    ]

    for file_path in required_files:
        if not file_path.is_file():
            raise FileNotFoundError(f"Required file not found: {file_path}")

    # Load validation data.
    val_df = pd.read_csv(
        DATA_PATH,
        dtype=str,
        keep_default_na=False,
    )

    if val_df.empty:
        raise ValueError("Validation dataset is empty.")

    for column in [TEXT_COLUMN, TARGET_COLUMN]:
        if column not in val_df.columns:
            raise ValueError(f"Missing required column: {column}")

    if val_df[TEXT_COLUMN].str.strip().eq("").any():
        raise ValueError("Validation data contains empty narratives.")

    if val_df[TARGET_COLUMN].str.strip().eq("").any():
        raise ValueError("Validation data contains empty labels.")

    X_val = val_df[TEXT_COLUMN]
    y_val = val_df[TARGET_COLUMN]

    # Load existing trained models.
    print("Loading baseline models...")

    models = {
        "Logistic Regression Baseline": BASELINE_MODEL_PATH,
        "Class-Weighted Logistic Regression": WEIGHTED_MODEL_PATH,
    }

    results = []

    for model_name, model_path in models.items():

        print(f"\nEvaluating: {model_name}")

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
                "Model": model_name,
                "Accuracy": accuracy,
                "Macro-F1": macro_f1,
                "Weighted-F1": weighted_f1,
            }
        )

    # Save comparison results.
    results_df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nBASELINE MODEL COMPARISON")
    print("=" * 65)
    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()