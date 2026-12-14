from unittest.mock import Mock

from fastapi.testclient import TestClient

from src.api import main
from src.api.main import app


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