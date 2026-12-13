import numpy as np
import pytest

import src.inference.complaint_classifier as classifier_module
from src.inference.complaint_classifier import ComplaintClassifier


class FakeClassifier:
    classes_ = np.array(["Class A", "Class B", "Class C"])


class FakePipeline:
    named_steps = {
        "classifier": FakeClassifier(),
    }

    def predict(self, narratives):
        return np.array(["Class B"])

    def decision_function(self, narratives):
        return np.array([[0.1, 0.8, 0.3]])


@pytest.fixture
def complaint_classifier(monkeypatch):
    fake_models = {
        "product": FakePipeline(),
        "issue": FakePipeline(),
        "sub_issue": FakePipeline(),
    }

    monkeypatch.setattr(
        classifier_module,
        "load_models",
        lambda: fake_models,
    )

    return ComplaintClassifier()


def test_predict_returns_all_three_targets(complaint_classifier):
    result = complaint_classifier.predict(
        "There is an unfamiliar transaction on my account."
    )

    assert set(result) == {"product", "issue", "sub_issue"}


def test_predict_returns_expected_labels(complaint_classifier):
    result = complaint_classifier.predict(
        "There is an unfamiliar transaction on my account."
    )

    for target in ("product", "issue", "sub_issue"):
        assert result[target]["predicted_label"] == "Class B"
        assert result[target]["runner_up_label"] == "Class C"


def test_predict_calculates_decision_margin(complaint_classifier):
    result = complaint_classifier.predict(
        "There is an unfamiliar transaction on my account."
    )

    for target in ("product", "issue", "sub_issue"):
        assert result[target]["decision_margin"] == pytest.approx(0.5)


def test_predict_rejects_empty_narrative(complaint_classifier):
    with pytest.raises(ValueError, match="cannot be empty"):
        complaint_classifier.predict("")


def test_predict_rejects_whitespace_narrative(complaint_classifier):
    with pytest.raises(ValueError, match="cannot be empty"):
        complaint_classifier.predict("   ")


@pytest.mark.parametrize("invalid_input", [None, 123, [], {}])
def test_predict_rejects_non_string_input(
    complaint_classifier,
    invalid_input,
):
    with pytest.raises(TypeError, match="must be a string"):
        complaint_classifier.predict(invalid_input)