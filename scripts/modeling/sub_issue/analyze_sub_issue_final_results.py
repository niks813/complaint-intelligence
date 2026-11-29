from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

REPORT_DIR = PROJECT_ROOT / "reports" / "sub_issue_classification" / "final_evaluation"

CLASS_REPORT_PATH = REPORT_DIR / "sub_issue_classification_report.csv"
CONFUSION_MATRIX_PATH = REPORT_DIR / "sub_issue_confusion_matrix.csv"

OUTPUT_DIR = REPORT_DIR / "error_analysis"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading final classification report...")

    report = pd.read_csv(CLASS_REPORT_PATH, index_col=0)

    required_columns = {"precision", "recall", "f1-score", "support"}

    if not required_columns.issubset(report.columns):
        raise ValueError("Classification report is missing required columns.")

    # Keep only individual classes.
    class_report = report.loc[~report.index.isin(["accuracy", "macro avg", "weighted avg"])].copy()

    class_report = class_report[["precision", "recall", "f1-score", "support"]]

    class_report["support"] = class_report["support"].astype(int)

    print(f"Number of classes: {len(class_report)}")

    # Overall class performance groups

    print("\n" + "=" * 65)
    print("CLASS PERFORMANCE SUMMARY")
    print("=" * 65)

    print(f"Excellent (F1 >= 0.70): {(class_report['f1-score'] >= 0.70).sum()}")
    print(f"Good (0.50 <= F1 < 0.70): {((class_report['f1-score'] >= 0.50) & (class_report['f1-score'] < 0.70)).sum()}")
    print(f"Moderate (0.30 <= F1 < 0.50): {((class_report['f1-score'] >= 0.30) & (class_report['f1-score'] < 0.50)).sum()}")
    print(f"Poor (F1 < 0.30): {(class_report['f1-score'] < 0.30).sum()}")

    # Best-performing classes

    best_classes = class_report.sort_values(by="f1-score", ascending=False).head(15)

    print("\n" + "=" * 65)
    print("TOP 15 BEST-PERFORMING SUB-ISSUE CLASSES")
    print("=" * 65)

    print(best_classes.to_string())

    best_classes.to_csv(OUTPUT_DIR / "top_15_best_classes.csv")

    # Worst-performing classes

    worst_classes = class_report.sort_values(by="f1-score", ascending=True).head(20)

    print("\n" + "=" * 65)
    print("TOP 20 WORST-PERFORMING SUB-ISSUE CLASSES")
    print("=" * 65)

    print(worst_classes.to_string())

    worst_classes.to_csv(OUTPUT_DIR / "top_20_worst_classes.csv")

    # Low-recall classes

    low_recall = class_report.sort_values(by="recall", ascending=True).head(20)

    print("\n" + "=" * 65)
    print("20 CLASSES WITH LOWEST RECALL")
    print("=" * 65)

    print(low_recall.to_string())

    low_recall.to_csv(OUTPUT_DIR / "top_20_low_recall_classes.csv")

    # Class support analysis

    class_report["support_group"] = pd.cut(
        class_report["support"],
        bins=[0, 20, 50, 100, 500, float("inf")],
        labels=[
            "1-20",
            "21-50",
            "51-100",
            "101-500",
            "Above 500",
        ],
    )

    support_analysis = (
        class_report.groupby("support_group", observed=False)
        .agg(
            number_of_classes=("f1-score", "count"),
            average_f1=("f1-score", "mean"),
            average_precision=("precision", "mean"),
            average_recall=("recall", "mean"),
            total_support=("support", "sum"),
        )
        .reset_index()
    )

    print("\n" + "=" * 65)
    print("PERFORMANCE BY CLASS SUPPORT")
    print("=" * 65)

    print(support_analysis.to_string(index=False))

    support_analysis.to_csv(OUTPUT_DIR / "performance_by_support.csv", index=False)

    # Most frequent confusion pairs

    print("\nLoading confusion matrix...")

    confusion = pd.read_csv(CONFUSION_MATRIX_PATH, index_col=0)

    if confusion.empty:
        raise ValueError("Confusion matrix is empty.")

    if not confusion.index.equals(confusion.columns):
        raise ValueError("Confusion matrix row and column labels do not match.")

    # Exclude correct predictions (diagonal).
    for label in confusion.index.intersection(confusion.columns):
        confusion.loc[label, label] = 0

    confusion_pairs = confusion.stack().reset_index()

    confusion_pairs.columns = ["actual_sub_issue", "predicted_sub_issue", "error_count"]

    confusion_pairs = confusion_pairs[confusion_pairs["error_count"] > 0].sort_values(by="error_count", ascending=False)

    top_confusions = confusion_pairs.head(25)

    print("\n" + "=" * 65)
    print("TOP 25 MOST FREQUENT CONFUSION PAIRS")
    print("=" * 65)

    print(top_confusions.to_string(index=False))

    top_confusions.to_csv(OUTPUT_DIR / "top_25_confusion_pairs.csv", index=False)

    # Save complete class-level analysis

    class_report = class_report.drop(columns=["support_group"])

    class_report = class_report.sort_values(by="f1-score", ascending=False)

    class_report.to_csv(OUTPUT_DIR / "complete_class_analysis.csv")

    print("\n" + "=" * 65)
    print("ERROR ANALYSIS COMPLETED")
    print("=" * 65)

    print(f"Reports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()