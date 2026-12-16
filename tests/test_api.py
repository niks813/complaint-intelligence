import pytest

from unittest.mock import Mock

from fastapi.testclient import TestClient

from src.api import main
from src.api.main import app

from src.llm.schemas import ComplaintAssistanceResponse
from src.llm.service import (
    LLMProviderError,
    LLMResponseError,
)


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_readiness_endpoint():
    response = client.get("/ready")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "ready"
    assert result["models"] == {
        "product": "loaded",
        "issue": "loaded",
        "sub_issue": "loaded",
    }


def test_predict_endpoint():
    response = client.post(
        "/predict",
        json={
            "narrative": (
                "I noticed an unfamiliar charge on my "
                "credit card statement."
            )
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert set(result.keys()) == {
        "product",
        "issue",
        "sub_issue",
    }

    for prediction in result.values():
        assert isinstance(prediction["predicted_label"], str)
        assert isinstance(prediction["runner_up_label"], str)
        assert isinstance(prediction["decision_margin"], float)


def test_predict_returns_503_when_model_loading_fails(monkeypatch):
    def raise_model_error():
        raise FileNotFoundError("Model artifact not found.")

    monkeypatch.setattr(
        main,
        "get_classifier",
        raise_model_error,
    )

    response = client.post(
        "/predict",
        json={"narrative": "My credit card dispute remains unresolved."},
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Classification service is currently unavailable."
    }


def test_predict_returns_500_when_inference_fails(monkeypatch):
    mock_classifier = Mock()
    mock_classifier.predict.side_effect = RuntimeError(
        "Unexpected inference failure."
    )

    monkeypatch.setattr(
        main,
        "get_classifier",
        lambda: mock_classifier,
    )

    response = client.post(
        "/predict",
        json={"narrative": "My credit card dispute remains unresolved."},
    )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "An internal error occurred during classification."
    }



def test_predict_rejects_empty_narrative():
    response = client.post(
        "/predict",
        json={"narrative": "   "},
    )

    assert response.status_code == 422


def test_predict_rejects_missing_narrative():
    response = client.post(
        "/predict",
        json={},
    )

    assert response.status_code == 422


def test_predict_rejects_non_string_narrative():
    response = client.post(
        "/predict",
        json={"narrative": 123},
    )

    assert response.status_code == 422


def test_predict_rejects_narrative_exceeding_maximum_length():
    response = client.post(
        "/predict",
        json={"narrative": "A" * 10_001},
    )

    assert response.status_code == 422


def test_predict_accepts_narrative_at_maximum_length():
    response = client.post(
        "/predict",
        json={"narrative": "A" * 10_000},
    )

    assert response.status_code == 200


def make_assistance_response():
    """Build a valid mocked assistance response."""

    return ComplaintAssistanceResponse(
        predictions={
            "product": {
                "predicted_label": "Credit card or prepaid card",
                "runner_up_label": "Checking or savings account",
                "decision_margin": 1.25,
            },
            "issue": {
                "predicted_label": "Incorrect charges",
                "runner_up_label": "Fees or interest",
                "decision_margin": 0.85,
            },
            "sub_issue": {
                "predicted_label": "Fees charged for a purchase",
                "runner_up_label": "Other fees",
                "decision_margin": 0.45,
            },
        },
        guidance={
            "complaint_summary": (
                "The consumer reports an incorrect credit card fee."
            ),
            "issue_explanation": (
                "The complaint concerns a potentially incorrect fee."
            ),
            "recommended_steps": [
                "Review the credit card statement.",
                "Contact the card issuer for an explanation.",
            ],
            "information_to_prepare": [
                "Relevant credit card statement",
                "Details of the disputed fee",
            ],
            "important_notes": [
                "Check the card agreement for applicable fee terms."
            ],
        },
    )


def test_assist_endpoint_returns_successful_response(monkeypatch):
    assistant = Mock()
    assistant.assist.return_value = make_assistance_response()

    monkeypatch.setattr(
        main,
        "get_assistant",
        lambda: assistant,
    )

    response = client.post(
        "/assist",
        json={"narrative": "I was charged an incorrect fee."},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["predictions"]["product"]["predicted_label"] == (
        "Credit card or prepaid card"
    )
    assert data["predictions"]["issue"]["predicted_label"] == (
        "Incorrect charges"
    )
    assert data["guidance"]["complaint_summary"] == (
        "The consumer reports an incorrect credit card fee."
    )
    assert len(data["guidance"]["recommended_steps"]) == 2

    assistant.assist.assert_called_once_with(
        narrative="I was charged an incorrect fee.",
        handling_context="unspecified",
    )


def test_assist_endpoint_rejects_empty_narrative():
    response = client.post(
        "/assist",
        json={"narrative": ""},
    )

    assert response.status_code == 422


def test_assist_endpoint_rejects_whitespace_narrative():
    response = client.post(
        "/assist",
        json={"narrative": "   "},
    )

    assert response.status_code == 422


def test_assist_endpoint_rejects_missing_narrative():
    response = client.post(
        "/assist",
        json={},
    )

    assert response.status_code == 422


def test_assist_endpoint_rejects_non_string_narrative():
    response = client.post(
        "/assist",
        json={"narrative": 123},
    )

    assert response.status_code == 422


def test_assist_endpoint_rejects_excessively_long_narrative():
    response = client.post(
        "/assist",
        json={"narrative": "A" * 10_001},
    )

    assert response.status_code == 422


def test_assist_endpoint_accepts_maximum_length_narrative(monkeypatch):
    assistant = Mock()
    assistant.assist.return_value = make_assistance_response()

    monkeypatch.setattr(
        main,
        "get_assistant",
        lambda: assistant,
    )

    narrative = "A" * 10_000

    response = client.post(
        "/assist",
        json={"narrative": narrative},
    )

    assert response.status_code == 200
    assistant.assist.assert_called_once_with(
        narrative=narrative,
        handling_context="unspecified",
    )


def test_assist_endpoint_returns_503_when_initialization_fails(
    monkeypatch,
):
    def raise_initialization_error():
        raise RuntimeError("Assistant initialization failed")

    monkeypatch.setattr(
        main,
        "get_assistant",
        raise_initialization_error,
    )

    response = client.post(
        "/assist",
        json={"narrative": "I was charged an incorrect fee."},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Complaint assistance service is currently unavailable."
    )


def test_assist_endpoint_returns_502_when_provider_fails(monkeypatch):
    assistant = Mock()
    assistant.assist.side_effect = LLMProviderError(
        "The LLM provider failed to generate a response."
    )

    monkeypatch.setattr(
        main,
        "get_assistant",
        lambda: assistant,
    )

    response = client.post(
        "/assist",
        json={"narrative": "I was charged an incorrect fee."},
    )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "AI assistance provider is currently unavailable."
    )


def test_assist_endpoint_returns_502_when_llm_response_is_invalid(
    monkeypatch,
):
    assistant = Mock()
    assistant.assist.side_effect = LLMResponseError(
        "The LLM returned an invalid structured response."
    )

    monkeypatch.setattr(
        main,
        "get_assistant",
        lambda: assistant,
    )

    response = client.post(
        "/assist",
        json={"narrative": "I was charged an incorrect fee."},
    )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "AI assistance returned an invalid response."
    )


def test_assist_endpoint_returns_500_on_unexpected_error(monkeypatch):
    assistant = Mock()
    assistant.assist.side_effect = RuntimeError(
        "Unexpected assistance failure"
    )

    monkeypatch.setattr(
        main,
        "get_assistant",
        lambda: assistant,
    )

    response = client.post(
        "/assist",
        json={"narrative": "I was charged an incorrect fee."},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "An internal error occurred during complaint assistance."
    )


@pytest.mark.parametrize(
    "handling_context",
    [
        "regulator",
        "financial_company",
        "consumer_support",
        "unspecified",
    ],
)
def test_assist_endpoint_passes_handling_context(
    monkeypatch,
    handling_context,
):
    assistant = Mock()
    assistant.assist.return_value = make_assistance_response()

    monkeypatch.setattr(
        main,
        "get_assistant",
        lambda: assistant,
    )

    response = client.post(
        "/assist",
        json={
            "narrative": "I was charged an incorrect fee.",
            "handling_context": handling_context,
        },
    )

    assert response.status_code == 200

    assistant.assist.assert_called_once_with(
        narrative="I was charged an incorrect fee.",
        handling_context=handling_context,
    )


def test_assist_endpoint_rejects_invalid_handling_context():
    response = client.post(
        "/assist",
        json={
            "narrative": "I was charged an incorrect fee.",
            "handling_context": "unknown",
        },
    )

    assert response.status_code == 422


def test_predict_endpoint_does_not_require_handling_context():
    response = client.post(
        "/predict",
        json={
            "narrative": "I noticed an unfamiliar credit card charge."
        },
    )

    assert response.status_code == 200