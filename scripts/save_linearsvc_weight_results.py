from pathlib import Path
import pandas as pd

REPORT_DIR = Path("reports/tuning")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

results = [
    {
        "Model": "LinearSVC Unweighted",
        "Accuracy": 0.8676,
        "Macro-F1": 0.8048,
        "Weighted-F1": 0.8659,
        "Training Time": 228.76,
        "Iterations": 49,
        "Payday Precision": 0.76,
        "Payday Recall": 0.46,
        "Payday F1": 0.57,
        "Vehicle Precision": 0.78,
        "Vehicle Recall": 0.68,
        "Vehicle F1": 0.73,
    },
    {
        "Model": "LinearSVC Class Weighted",
        "Accuracy": 0.8668,
        "Macro-F1": 0.8079,
        "Weighted-F1": 0.8667,
        "Training Time": 317.46,
        "Iterations": 164,
        "Payday Precision": 0.68,
        "Payday Recall": 0.53,
        "Payday F1": 0.59,
        "Vehicle Precision": 0.71,
        "Vehicle Recall": 0.74,
        "Vehicle F1": 0.73,
    },
]

results_df = pd.DataFrame(results)

results_path = REPORT_DIR / "linearsvc_class_weight_comparison.csv"
results_df.to_csv(results_path, index=False)

print(results_df.to_string(index=False))
print(f"\nResults saved to: {results_path}")