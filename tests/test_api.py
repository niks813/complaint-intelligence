from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.api.main import app
from src.llm.schemas import ComplaintAssistanceResponse
from src.llm.service import LLMProviderError, LLMResponseError


client = TestClient(app)

NARRATIVE = "I was charged an incorrect credit card fee."

INVALID_PAYLOADS = [
    {},
    {"narrative": ""},
    {"narrative": "   "},
    {"narrative": None},
    {"narrative": 123},
    {"narrative": "A" * 10_001},
]


def make_assistance_response():
    return ComplaintAssistanceResponse(
        predictions={
            "product": {
                "predicted_label": "Credit card",
                "runner_up_label": "Other",
                "decision_margin": 1.0,
            },
            "issue": {
                "predicted_label": "Incorrect charges",
                "runner_up_label": "Fees",
                "decision_margin": 0.8,
            },
            "sub_issue": {
                "predicted_label": "Incorrect fee",
                "runner_up_label": "Other",
                "decision_margin": 0.5,
            },
        },
        guidance={
            "complaint_summary": "Incorrect credit card fee reported.",
            "issue_explanation": "The consumer disputes a fee.",
            "recommended_steps": ["Review the statement."],
            "information_to_prepare": ["Credit card statement"],
            "important_notes": ["Check the card agreement."],
        },
    )


def mock_assistant(monkeypatch, error=None):
    assistant = Mock()
    assistant.assist.return_value = make_assistance_response()

    if error is not None:
        assistant.assist.side_effect = error

    monkeypatch.setattr(main, "get_assistant", lambda: assistant)
    return assistant


# Basic endpoints

def test_root_and_health_endpoints():
    assert client.get("/").json()["status"] == "running"
    assert client.get("/health").json() == {"status": "alive"}


def test_readiness_endpoint(monkeypatch):
    classifier = Mock()
    classifier.models = {
        "product": Mock(),
        "issue": Mock(),
        "sub_issue": Mock(),
    }

    monkeypatch.setattr(main, "get_classifier", lambda: classifier)

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"


# Classification endpoint

def test_predict_endpoint(monkeypatch):
    classifier = Mock()
    classifier.predict.return_value = {
        target: {
            "predicted_label": "Class A",
            "runner_up_label": "Class B",
            "decision_margin": 0.5,
        }
        for target in ("product", "issue", "sub_issue")
    }

    monkeypatch.setattr(main, "get_classifier", lambda: classifier)

    response = client.post("/predict", json={"narrative": NARRATIVE})

    assert response.status_code == 200
    assert set(response.json()) == {"product", "issue", "sub_issue"}
    classifier.predict.assert_called_once_with(NARRATIVE)


@pytest.mark.parametrize("payload", INVALID_PAYLOADS)
@pytest.mark.parametrize("endpoint", ["/predict", "/assist"])
def test_endpoints_reject_invalid_narratives(endpoint, payload):
    response = client.post(endpoint, json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize(
    ("failure", "status", "detail"),
    [
        ("loading", 503, "Classification service is currently unavailable."),
        ("inference", 500, "An internal error occurred during classification."),
    ],
)
def test_predict_handles_errors(monkeypatch, failure, status, detail):
    if failure == "loading":
        def fail_loading():
            raise FileNotFoundError()

        monkeypatch.setattr(main, "get_classifier", fail_loading)
    else:
        classifier = Mock()
        classifier.predict.side_effect = RuntimeError()
        monkeypatch.setattr(main, "get_classifier", lambda: classifier)

    response = client.post("/predict", json={"narrative": NARRATIVE})

    assert response.status_code == status
    assert response.json()["detail"] == detail


# Complaint assistance endpoint

def test_assist_endpoint(monkeypatch):
    assistant = mock_assistant(monkeypatch)

    response = client.post("/assist", json={"narrative": NARRATIVE})

    assert response.status_code == 200
    assert response.json()["predictions"]
    assert response.json()["guidance"]["complaint_summary"]

    assistant.assist.assert_called_once_with(
        narrative=NARRATIVE,
        handling_context="unspecified",
    )


@pytest.mark.parametrize(
    ("error", "status", "detail"),
    [
        (
            LLMProviderError("Provider failed."),
            502,
            "AI assistance provider is currently unavailable.",
        ),
        (
            LLMResponseError("Invalid response."),
            502,
            "AI assistance returned an invalid response.",
        ),
        (
            RuntimeError("Unexpected failure."),
            500,
            "An internal error occurred during complaint assistance.",
        ),
    ],
)
def test_assist_handles_errors(monkeypatch, error, status, detail):
    mock_assistant(monkeypatch, error=error)

    response = client.post("/assist", json={"narrative": NARRATIVE})

    assert response.status_code == status
    assert response.json()["detail"] == detail


def test_assist_returns_503_when_initialization_fails(monkeypatch):
    def fail_initialization():
        raise RuntimeError()

    monkeypatch.setattr(main, "get_assistant", fail_initialization)

    response = client.post("/assist", json={"narrative": NARRATIVE})

    assert response.status_code == 503


@pytest.mark.parametrize(
    "handling_context",
    ["regulator", "financial_company", "consumer_support", "unspecified"],
)
def test_assist_passes_handling_context(monkeypatch, handling_context):
    assistant = mock_assistant(monkeypatch)

    response = client.post(
        "/assist",
        json={
            "narrative": NARRATIVE,
            "handling_context": handling_context,
        },
    )

    assert response.status_code == 200
    assistant.assist.assert_called_once_with(
        narrative=NARRATIVE,
        handling_context=handling_context,
    )


def test_assist_rejects_invalid_handling_context():
    response = client.post(
        "/assist",
        json={"narrative": NARRATIVE, "handling_context": "unknown"},
    )

    assert response.status_code == 422