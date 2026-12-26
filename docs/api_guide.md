# API Guide

## 1. Overview

The Consumer Complaint Intelligence API provides two main capabilities:

- **Complaint classification:** Predicts Product, Issue, and Sub-issue categories using trained machine learning models.
- **Complaint assistance:** Combines classification results with structured, context-aware guidance from a configured LLM provider.

Interactive API documentation is available through Swagger UI.

## 2. Prerequisites

- Python 3.14.x
- Git
- pip
- Trained classification model artifacts
- Ollama for local LLM inference, or an OpenAI API key for hosted inference

## 3. Install Dependencies

From the repository root, activate your virtual environment and run:
```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
## 4. Prepare Model Artifacts

The API requires trained Product, Issue, and Sub-issue model artifacts under models/.

Training scripts are located in:
```
scripts/modeling/
```

Refer to the [Model Card](/docs/model_card.md) for model configurations and evaluation results.

The model loader verifies that all three artifacts exist and contain the expected Scikit-learn pipeline steps (tfidf and classifier). Loaded models are cached for subsequent requests.

## 5. Configure the LLM Provider

Create a `.env` file in the repository root.

### Option A: Ollama

Install Ollama separately and download the model:
```
ollama pull qwen2.5:3b
```
Configure .env:
```
LLM_PROVIDER=local
LLM_TIMEOUT_SECONDS=120

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:3b
```
Ensure Ollama is running before using the **/assist** endpoint.

### Option B: OpenAI

Configure .env:
```
LLM_PROVIDER=hosted
LLM_TIMEOUT_SECONDS=120

OPENAI_API_KEY=your_api_key
OPENAI_MODEL=gpt-4o-mini
```
Replace the API key placeholder with your actual API key.
Keep .env private. Never commit API keys or other credentials to Git.
Only one provider is selected through **LLM_PROVIDER**.

## 6. Run the API

From the repository root:
```
python -m uvicorn src.api.main:app --reload
```
- API: http://127.0.0.1:8000
- Swagger UI: http://127.0.0.1:8000/docs

## 7. API Endpoints

| **Method** | **Endpoint** | **Purpose** |
| :-- | --- | --- |
| GET | / | Returns basic API information |
| GET | /health | Checks whether the API process is running |
| GET | /ready | Checks whether all three classification models loaded successfully |
| POST | /predict | Returns Product, Issue, and Sub-issue predictions |
| POST | /assist | Returns classification results and LLM-generated guidance |

**Classification request — POST /predict**
```
{
  "narrative": "I was charged twice for the same purchase on my credit card."
}
```
Each prediction includes:

- **predicted_label:** Highest-scoring category.
- **runner_up_label:** Second-highest category.
- **decision_margin:** Difference between the two highest decision scores.

Decision margins are raw model scores, not calibrated probabilities.

**Assistance request — POST /assist**
```
{
  "narrative": "I was charged twice for the same purchase on my credit card.",
  "handling_context": "consumer_support"
}
```
Supported handling contexts:

| **Context** | **Purpose** |
| :-- | --- |
| regulator | Impartial complaint assessment |
| financial_company | Internal complaint investigation |
| consumer_support | Consumer-oriented guidance |
| unspecified | Neutral guidance without assuming the user's role |

The context defaults to unspecified when omitted.

The response contains classification predictions and structured guidance:

- Complaint summary.
- Issue explanation.
- Recommended steps.
- Information to prepare.
- Important notes.

Guidance is validated against Pydantic schemas before being returned. Structural validation does not guarantee factual accuracy.

## 8. Processing, Errors and Limitations

### Request processing

- **/predict:** validates the narrative, generates three classifier predictions, and returns the structured result.
- **/assist:** performs classification, builds a context-aware prompt, calls the configured LLM provider, validates the generated guidance, and returns both results.

### Common HTTP status codes

| **Status** | **Description** |
| :-- | --- |
| 200 | Request processed successfully |
| 422 | Request validation failed |
| 500 | Internal processing error |
| 502 | LLM provider failure or invalid LLM response |
| 503 | Required classification or assistance service unavailable |

### Troubleshooting

- **Models not found:** Check the artifacts under models/ and run the required training workflows if missing.
- **Dependencies missing:** Activate the intended environment and reinstall requirements.txt.
- **Ollama unavailable:** Check that Ollama is running, verify ollama list, and confirm the .env settings.
- **OpenAI unavailable:** Verify the API key, model configuration, and provider connectivity.
- **Invalid LLM response:** Check provider output and Pydantic validation errors.

Stop the application with Ctrl + C.

### Limitations

- This is a research and portfolio prototype, not a production complaint-handling system.
- Classification predictions are suggestions, not verified facts.
- Decision margins are not calibrated probabilities.
- LLM guidance may contain inaccurate or unsupported information.
- Retrieval-augmented generation and verified source citations are not implemented.
- Privacy safeguards are preliminary and do not guarantee complete PII removal.
- Human review and independent verification are necessary before acting on generated guidance.