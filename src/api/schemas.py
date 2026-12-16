from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ComplaintRequest(BaseModel):
    """Request schema for complaint classification."""

    narrative: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description="Consumer complaint narrative to classify (maximum 10,000 characters).",
        examples=["I noticed an unfamiliar charge on my credit card statement."],
    )

    @field_validator("narrative")
    @classmethod
    def validate_narrative(cls, value: str) -> str:
        """Reject narratives containing only whitespace."""
        value = value.strip()

        if not value:
            raise ValueError("Complaint narrative cannot be empty.")

        return value


class ComplaintAssistanceRequest(ComplaintRequest):
    """Request schema for context-aware complaint assistance."""

    handling_context: Literal[
        "regulator",
        "financial_company",
        "consumer_support",
        "unspecified",
    ] = Field(
        default="unspecified",
        description="Organisation context for generating complaint guidance.",
    )


class TargetPrediction(BaseModel):
    """Prediction details for one classification target."""

    predicted_label: str
    runner_up_label: str
    decision_margin: float = Field(
        description=(
            "Difference between the highest and second-highest "
            "decision scores. Not a calibrated probability."
        )
    )


class ComplaintPredictionResponse(BaseModel):
    """Response schema containing all three target predictions."""

    product: TargetPrediction
    issue: TargetPrediction
    sub_issue: TargetPrediction