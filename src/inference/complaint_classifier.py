import numpy as np

from src.inference.model_loader import load_models


class ComplaintClassifier:
    """
    Unified inference interface for Product, Issue, and Sub-issue models.
    """

    def __init__(self):
        self.models = load_models()

    @staticmethod
    def _predict_one(pipeline, narrative: str) -> dict:
        """
        Generate one prediction and calculate its decision margin.

        The decision margin is the difference between the highest
        and second-highest class decision scores. It is not a
        calibrated probability.
        """
        prediction = pipeline.predict([narrative])[0]
        decision_scores = np.asarray(pipeline.decision_function([narrative]))

        if decision_scores.ndim != 2 or decision_scores.shape[0] != 1:
            raise ValueError(
                "Expected a two-dimensional decision-score array "
                "for one complaint."
            )

        scores = decision_scores[0]
        classes = pipeline.named_steps["classifier"].classes_

        if len(scores) != len(classes):
            raise ValueError(
                "The number of decision scores does not match "
                "the number of model classes."
            )

        if len(scores) < 2:
            raise ValueError(
                "At least two classes are required to calculate "
                "a decision margin."
            )

        ranked_indices = np.argsort(scores)[::-1]

        top_index = ranked_indices[0]
        second_index = ranked_indices[1]

        margin = float(scores[top_index] - scores[second_index])

        return {
            "predicted_label": str(prediction),
            "runner_up_label": str(classes[second_index]),
            "decision_margin": margin,
        }

    def predict(self, narrative: str) -> dict:
        """
        Predict Product, Issue, and Sub-issue for one complaint.

        Args:
            narrative: Non-empty consumer complaint narrative.

        Returns:
            dict: Predictions and decision margins for all targets.
        """
        if not isinstance(narrative, str):
            raise TypeError("Complaint narrative must be a string.")

        narrative = narrative.strip()

        if not narrative:
            raise ValueError("Complaint narrative cannot be empty.")

        results = {}

        for target, pipeline in self.models.items():
            results[target] = self._predict_one(pipeline, narrative)

        return results