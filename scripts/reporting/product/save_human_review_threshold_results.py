from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = PROJECT_ROOT / "reports" / "product_classification" / "human_review" / "linearsvc_human_review_thresholds.csv"

RESULTS = [
    {
        "Threshold": 0.25,
        "Coverage (%)": 91.38,
        "Review Rate (%)": 8.62,
        "Auto-Accept Accuracy (%)": 90.26,
        "Errors Sent for Review (%)": 33.20,
    },
    {
        "Threshold": 0.50,
        "Coverage (%)": 83.42,
        "Review Rate (%)": 16.58,
        "Auto-Accept Accuracy (%)": 92.73,
        "Errors Sent for Review (%)": 54.49,
    },
    {
        "Threshold": 0.75,
        "Coverage (%)": 75.45,
        "Review Rate (%)": 24.55,
        "Auto-Accept Accuracy (%)": 94.54,
        "Errors Sent for Review (%)": 69.10,
    },
    {
        "Threshold": 1.00,
        "Coverage (%)": 67.05,
        "Review Rate (%)": 32.95,
        "Auto-Accept Accuracy (%)": 96.00,
        "Errors Sent for Review (%)": 79.88,
    },
]


def save_human_review_results():
    results_df = pd.DataFrame(RESULTS)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(OUTPUT_PATH, index=False)

    print(results_df.to_string(index=False))
    print(f"\nResults saved to: {OUTPUT_PATH}")


def main():
    save_human_review_results()


if __name__ == "__main__":
    main()