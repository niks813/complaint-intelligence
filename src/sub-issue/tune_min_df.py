from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)

from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/processed/sub_issue/split/train.csv"
VALIDATION_PATH = ROOT / "data/processed/sub_issue/split/validation.csv"

BASELINE_MODEL_PATH = ROOT / "models/sub_issue/sub_issue_linearsvc.joblib"

MODEL_DIR = ROOT / "models/sub_issue"
REPORT_DIR = ROOT / "reports/sub_issue_classification/min_df_experiments"

TEXT_COLUMN = "Consumer complaint narrative"
TARGET_COLUMN = "Sub-issue"

RANDOM_STATE = 42
C_VALUE = 1.0
MAX_FEATURES = 300_000
MIN_DF_VALUES = [3, 5]


def evaluate_model(model, X_validation, y_validation):
    start_time = time.time()
    predictions = model.predict(X_validation)
    prediction_time = time.time() - start_time

    accuracy = accuracy_score(y_validation, predictions)

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_validation,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_validation,
        predictions,
        average="weighted",
        zero_division=0,
    )

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "prediction_time_sec": prediction_time,
    }, predictions


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Sub-issue datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    X_train = train_df[TEXT_COLUMN].fillna("").astype(str)
    y_train = train_df[TARGET_COLUMN].astype(str)

    X_validation = validation_df[TEXT_COLUMN].fillna("").astype(str)
    y_validation = validation_df[TARGET_COLUMN].astype(str)

    print(f"Training samples: {len(X_train):,}")
    print(f"Validation samples: {len(X_validation):,}")
    print(f"Number of classes: {y_train.nunique():,}")

    print("\nLoading existing baseline pipeline...")

    baseline_pipeline = joblib.load(BASELINE_MODEL_PATH)

    baseline_vectorizer = baseline_pipeline.named_steps["tfidf"]
    baseline_classifier = baseline_pipeline.named_steps["classifier"]

    print("\nTransforming validation data with baseline vectorizer...")

    start_time = time.time()
    X_validation_baseline = baseline_vectorizer.transform(X_validation)
    print(f"Validation transform time: {time.time() - start_time:.2f} seconds")

    results = []

    print("\nEvaluating existing min_df=2 baseline...")

    baseline_metrics, baseline_predictions = evaluate_model(
        baseline_classifier,
        X_validation_baseline,
        y_validation,
    )

    results.append({
        "min_df": 2,
        "vocabulary_size": len(baseline_vectorizer.vocabulary_),
        **baseline_metrics,
        "training_time_sec": 875.42,
        "iterations": int(baseline_classifier.n_iter_),
        "model": "Existing baseline",
    })

    baseline_report = classification_report(
        y_validation,
        baseline_predictions,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(baseline_report).transpose().to_csv(
        REPORT_DIR / "min_df2_classification_report.csv"
    )

    for min_df_value in MIN_DF_VALUES:
        print("\n" + "=" * 60)
        print(f"Training model with min_df={min_df_value}")
        print("=" * 60)

        vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=min_df_value,
            max_df=0.95,
            max_features=MAX_FEATURES,
            sublinear_tf=True,
            dtype=np.float32,
        )

        print("\nFitting TF-IDF vectorizer...")

        start_time = time.time()
        X_train_tfidf = vectorizer.fit_transform(X_train)
        vectorization_time = time.time() - start_time

        print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}")
        print(f"Training matrix shape: {X_train_tfidf.shape}")
        print(f"Vectorization time: {vectorization_time:.2f} seconds")

        print("\nTransforming validation data...")

        start_time = time.time()
        X_validation_tfidf = vectorizer.transform(X_validation)
        validation_transform_time = time.time() - start_time

        print(
            f"Validation transform time: "
            f"{validation_transform_time:.2f} seconds"
        )

        model = LinearSVC(
            C=C_VALUE,
            class_weight=None,
            dual="auto",
            max_iter=1000,
            random_state=RANDOM_STATE,
        )

        print("\nTraining LinearSVC...")

        start_time = time.time()
        model.fit(X_train_tfidf, y_train)
        training_time = time.time() - start_time

        print(f"Training time: {training_time:.2f} seconds")
        print(f"Iterations: {model.n_iter_}")

        metrics, predictions = evaluate_model(
            model,
            X_validation_tfidf,
            y_validation,
        )

        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro-F1: {metrics['macro_f1']:.4f}")
        print(f"Weighted-F1: {metrics['weighted_f1']:.4f}")
        print(f"Prediction time: {metrics['prediction_time_sec']:.2f} seconds")

        results.append({
            "min_df": min_df_value,
            "vocabulary_size": len(vectorizer.vocabulary_),
            **metrics,
            "training_time_sec": training_time,
            "iterations": int(model.n_iter_),
            "model": "New experiment",
        })

        report = classification_report(
            y_validation,
            predictions,
            output_dict=True,
            zero_division=0,
        )

        pd.DataFrame(report).transpose().to_csv(
            REPORT_DIR / f"min_df{min_df_value}_classification_report.csv"
        )

        pipeline = Pipeline([
            ("tfidf", vectorizer),
            ("classifier", model),
        ])

        model_path = MODEL_DIR / f"sub_issue_linearsvc_min_df{min_df_value}.joblib"
        joblib.dump(pipeline, model_path)

        print(f"Saved model: {model_path}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(by="macro_f1", ascending=False)

    results_path = REPORT_DIR / "min_df_comparison.csv"
    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 80)
    print("SUB-ISSUE TF-IDF min_df COMPARISON")
    print("=" * 80)

    print(
        results_df[
            [
                "min_df",
                "vocabulary_size",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
                "training_time_sec",
                "iterations",
                "prediction_time_sec",
                "model",
            ]
        ].to_string(index=False)
    )

    print(f"\nComparison saved to: {results_path}")
    print("\nmin_df experiment completed.")


if __name__ == "__main__":
    main()