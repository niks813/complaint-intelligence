import logging
from functools import lru_cache

from fastapi import FastAPI, HTTPException

from src.api.schemas import (
    ComplaintPredictionResponse,
    ComplaintRequest,
)
from src.inference.complaint_classifier import ComplaintClassifier


logger = logging.getLogger(__name__)


app = FastAPI(
    title="Consumer Complaint Intelligence API",
    description=(
        "Classifies consumer complaint narratives into "
        "Product, Issue, and Sub-issue categories."
    ),
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_classifier() -> ComplaintClassifier:
    """Create and cache the complaint classifier."""
    return ComplaintClassifier()


@app.get("/")
def root():
    """Return basic API information."""
    return {
        "message": "Consumer Complaint Intelligence API",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    """Check whether the API process is running."""
    return {"status": "alive"}


@app.get("/ready")
def readiness():
    """Check whether all classification models are available."""

    try:
        classifier = get_classifier()

        required_targets = {
            "product",
            "issue",
            "sub_issue",
        }

        if not required_targets.issubset(classifier.models):
            raise RuntimeError(
                "One or more classification models are unavailable."
            )

        return {
            "status": "ready",
            "models": {
                "product": "loaded",
                "issue": "loaded",
                "sub_issue": "loaded",
            },
        }

    except Exception as exc:
        logger.exception("Model readiness check failed.")

        raise HTTPException(
            status_code=503,
            detail="Classification models are not ready.",
        ) from exc


@app.post(
    "/predict",
    response_model=ComplaintPredictionResponse,
)
def predict_complaint(request: ComplaintRequest):
    """Classify a consumer complaint narrative."""

    # Handle classifier initialization and model-loading failures.
    try:
        classifier = get_classifier()

    except Exception as exc:
        logger.exception("Failed to initialize the complaint classifier.")

        raise HTTPException(
            status_code=503,
            detail="Classification service is currently unavailable.",
        ) from exc

    # Handle unexpected prediction failures separately.
    try:
        predictions = classifier.predict(request.narrative)

        return predictions

    except Exception as exc:
        logger.exception("Complaint classification failed.")

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during classification.",
        ) from exc