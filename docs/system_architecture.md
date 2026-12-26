# System Architecture

## 1. Overview

The Consumer Complaint Intelligence project uses three independent machine learning classifiers to predict Product, Issue and Sub-issue categories from historical CFPB complaint narratives.

A FastAPI application combines these predictions with context-aware LLM assistance to provide structured complaint guidance.

## 2. High-Level Architecture

The system consists of two main workflows: offline model development and application inference.
```
flowchart TD
    A["CFPB Complaint Dataset"] --> B["Data Preparation"]
    B --> C["Target-Specific Datasets"]
    C --> D["Model Training and Evaluation"]
    D --> E["Product Classifier"]
    D --> F["Issue Classifier"]
    D --> G["Sub-issue Classifier"]
    E --> H["Saved Model Pipelines"]
    F --> H
    G --> H
    H --> I["Model Loader"]
    I --> J["ComplaintClassifier"]
    K["Complaint Narrative"] --> J
    J --> L["Structured Predictions"]
```
Each classifier independently predicts its target from the original complaint narrative. Predictions from one classifier are not used as inputs to another.

## 3. Data Preparation and Model Inference

The CFPB dataset is processed into separate target-specific datasets. Preparation includes narrative cleaning, preliminary regex-based PII redaction, duplicate handling, category filtering and stratified data splitting.

Each target uses an independent scikit-learn pipeline containing:

1. **TF-IDF Vectorizer:** Converts complaint text into numerical features.
2. **LinearSVC:** Performs multiclass text classification.

Trained pipelines are saved as Joblib artifacts containing the fitted vectorizer and classifier.

The inference layer uses:

- `src/inference/model_loader.py`: Loads and caches trained pipelines using lru_cache.
- `src/inference/complaint_classifier.py`: Validates input and generates predictions.

Each prediction includes the predicted category, runner-up category and raw decision-score margin. The margin is not a calibrated probability.

See [Dataset Documentation](/docs/dataset.md) and [Model Card](/docs/model_card.md) for detailed preparation methods, configurations and evaluation results.

## 4. LLM Complaint Assistance

The LLM workflow combines the complaint narrative, classifier predictions and selected handling context to generate structured guidance.
```
flowchart TD
    A["Complaint Narrative"] --> B["Complaint Classification"]
    B --> C["Structured Predictions"]
    A --> D["LLM Assistance Service"]
    C --> D
    E["Handling Context"] --> D
    D --> F["Structured Guidance"]
    F --> G["Pydantic Validation"]
    G --> H["API Response"]
```
Supported contexts are Regulator, Financial Company, Consumer Support and Unspecified.

The guidance includes a complaint summary, issue explanation, recommended steps, information to prepare and important notes.

OpenAI and Ollama are integrated through a common provider interface. Pydantic validates response structure but does not guarantee factual accuracy.

5. Limitations

- LLM responses are not independently verified against authoritative external sources.
- Pydantic validates response structure, not factual accuracy.
- Decision-score margins are not calibrated probabilities.