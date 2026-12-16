import logging
from functools import lru_cache

from fastapi import FastAPI, HTTPException

from src.api.schemas import (
    ComplaintAssistanceRequest,
    ComplaintPredictionResponse,
    ComplaintRequest,
)
from src.inference.complaint_classifier import ComplaintClassifier
from src.llm.provider_factory import get_llm_provider
from src.llm.schemas import ComplaintAssistanceResponse
from src.llm.service import (
    ComplaintAssistantService,
    LLMProviderError,
    LLMResponseError,
)


logger = logging.getLogger(__name__)


app = FastAPI(
    title="Consumer Complaint Intelligence API",
    description=(
        "Classifies consumer complaint narratives into "
        "Product, Issue, and Sub-issue categories and "
        "provides AI-assisted complaint guidance."
    ),
    version="1.1.0",
)


@lru_cache(maxsize=1)
def get_classifier() -> ComplaintClassifier:
    """Create and cache the complaint classifier."""
    return ComplaintClassifier()


@lru_cache(maxsize=1)
def get_assistant() -> ComplaintAssistantService:
    """Create and cache the complaint assistance service."""
    return ComplaintAssistantService(
        classifier=get_classifier(),
        provider=get_llm_provider(),
    )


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
            raise RuntimeError("One or more classification models are unavailable.")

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

    try:
        classifier = get_classifier()

    except Exception as exc:
        logger.exception("Failed to initialize the complaint classifier.")

        raise HTTPException(
            status_code=503,
            detail="Classification service is currently unavailable.",
        ) from exc

    try:
        predictions = classifier.predict(request.narrative)
        return predictions

    except Exception as exc:
        logger.exception("Complaint classification failed.")

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during classification.",
        ) from exc


@app.post(
    "/assist",
    response_model=ComplaintAssistanceResponse,
)
def assist_complaint(request: ComplaintAssistanceRequest):
    """Classify a complaint and generate context-aware AI guidance."""

    try:
        assistant = get_assistant()

    except Exception as exc:
        logger.exception("Failed to initialize the complaint assistant.")

        raise HTTPException(
            status_code=503,
            detail="Complaint assistance service is currently unavailable.",
        ) from exc

    try:
        return assistant.assist(
            narrative=request.narrative,
            handling_context=request.handling_context,
        )

    except LLMProviderError as exc:
        logger.exception("LLM provider request failed.")

        raise HTTPException(
            status_code=502,
            detail="AI assistance provider is currently unavailable.",
        ) from exc

    except LLMResponseError as exc:
        logger.exception("LLM returned an invalid response.")

        raise HTTPException(
            status_code=502,
            detail="AI assistance returned an invalid response.",
        ) from exc

    except Exception as exc:
        logger.exception("Complaint assistance failed.")

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during complaint assistance.",
        ) from exc