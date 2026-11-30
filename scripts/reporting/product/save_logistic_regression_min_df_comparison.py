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

MIN_DF_5_MODEL_PATH = PROJECT_ROOT / "models" / "product" / "experiments" / "tfidf_logreg_min_df_5.joblib"

OUTPUT_PATH = PROJECT_ROOT / "reports" / "product_classification" / "min_df_experiments" / "logreg_min_df_comparison.csv"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Product"


def main():

    # Check required files.
    required_files = [
        DATA_PATH,
        BASELINE_MODEL_PATH,
        MIN_DF_5_MODEL_PATH,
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
        raise ValueError("Validation data contains empty Product labels.")

    X_val = val_df[TEXT_COLUMN]
    y_val = val_df[TARGET_COLUMN]

    # Load existing trained models.
    models = [
        {
            "Model": "Logistic Regression",
            "min_df": 2,
            "Path": BASELINE_MODEL_PATH,
        },
        {
            "Model": "Logistic Regression",
            "min_df": 5,
            "Path": MIN_DF_5_MODEL_PATH,
        },
    ]

    results = []

    for model_info in models:

        print(
            f"\nEvaluating Logistic Regression "
            f"with min_df={model_info['min_df']}..."
        )

        model = joblib.load(model_info["Path"])

        y_pred = model.predict(X_val)

        results.append(
            {
                "Model": model_info["Model"],
                "min_df": model_info["min_df"],
                "Accuracy": accuracy_score(y_val, y_pred),
                "Macro-F1": f1_score(
                    y_val,
                    y_pred,
                    average="macro",
                ),
                "Weighted-F1": f1_score(
                    y_val,
                    y_pred,
                    average="weighted",
                ),
            }
        )

    # Save comparison report.
    results_df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nLOGISTIC REGRESSION min_df COMPARISON")
    print("=" * 65)
    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()