from functools import lru_cache
from pathlib import Path

import joblib


# Resolve paths relative to the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATHS = {
    "product": (
        PROJECT_ROOT
        / "models"
        / "product"
        / "final"
        / "trigram_tfidf_linearsvc_c1_weighted.joblib"
    ),
    "issue": (
        PROJECT_ROOT
        / "models"
        / "issue"
        / "final"
        / "issue_linearsvc_300k_min_df5_c0.5.joblib"
    ),
    "sub_issue": (
        PROJECT_ROOT
        / "models"
        / "sub_issue"
        / "final"
        / "sub_issue_linearsvc.joblib"
    ),
}


@lru_cache(maxsize=1)
def load_models() -> dict:
    """
    Load and cache all three final classification pipelines.

    Returns:
        dict: Loaded Product, Issue, and Sub-issue pipelines.
    """
    models = {}

    for target, model_path in MODEL_PATHS.items():
        if not model_path.is_file():
            raise FileNotFoundError(f"Final {target} model not found: {model_path}")

        pipeline = joblib.load(model_path)

        if not hasattr(pipeline, "named_steps"):
            raise TypeError(f"The {target} artifact is not a Scikit-learn pipeline.")

        required_steps = {"tfidf", "classifier"}

        if not required_steps.issubset(pipeline.named_steps):
            raise ValueError(
                f"The {target} pipeline must contain "
                f"these steps: {required_steps}"
            )

        models[target] = pipeline

    return models