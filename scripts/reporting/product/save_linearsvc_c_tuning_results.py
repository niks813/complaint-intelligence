from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_PATH = PROJECT_ROOT / "reports" / "product_classification" / "c_experiments" / "linearsvc_c_tuning_results.csv"

RESULTS = [
    {
        "C": 0.01,
        "Accuracy": 0.8065,
        "Macro-F1": 0.6615,
        "Weighted-F1": 0.7938,
        "Training Time": 136.26,
        "Iterations": 12,
        "Convergence Warning": False,
    },
    {
        "C": 0.1,
        "Accuracy": 0.8526,
        "Macro-F1": 0.7790,
        "Weighted-F1": 0.8494,
        "Training Time": 114.29,
        "Iterations": 13,
        "Convergence Warning": False,
    },
    {
        "C": 1,
        "Accuracy": 0.8676,
        "Macro-F1": 0.8048,
        "Weighted-F1": 0.8659,
        "Training Time": 228.76,
        "Iterations": 49,
        "Convergence Warning": False,
    },
    {
        "C": 5,
        "Accuracy": 0.8653,
        "Macro-F1": 0.8023,
        "Weighted-F1": 0.8639,
        "Training Time": 834.45,
        "Iterations": 211,
        "Convergence Warning": False,
    },
    {
        "C": 10,
        "Accuracy": 0.8644,
        "Macro-F1": 0.8015,
        "Weighted-F1": 0.8630,
        "Training Time": 1521.37,
        "Iterations": 408,
        "Convergence Warning": False,
    },
]


def save_c_tuning_results():
    results_df = pd.DataFrame(RESULTS).sort_values("C")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(OUTPUT_PATH, index=False)

    print(results_df.to_string(index=False))
    print(f"\nResults saved to: {OUTPUT_PATH}")


def main():
    save_c_tuning_results()


if __name__ == "__main__":
    main()