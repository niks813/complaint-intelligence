from pathlib import Path
import pandas as pd

REPORT_DIR = Path("reports/tuning")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

results = [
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

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("C")

results_path = REPORT_DIR / "linearsvc_c_tuning_results.csv"
results_df.to_csv(results_path, index=False)

print(results_df.to_string(index=False))
print(f"\nResults saved to: {results_path}")