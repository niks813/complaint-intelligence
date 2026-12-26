# AI-Powered Consumer Complaint Intelligence & Resolution Assistant

An NLP and machine learning project that classifies consumer financial complaint narratives and generates structured, context-aware complaint guidance using Large Language Models (LLMs).

The system combines three independently trained classification models, a unified inference interface, a FastAPI application, and LLM integration supporting four complaint-handling contexts.

## Overview

The project classifies historical consumer complaint narratives into three categories:

- **Product:** Financial product associated with the complaint.
- **Issue:** Primary problem reported.
- **Sub-issue:** More specific problem category.

An LLM-based assistance component uses the complaint narrative, classification results, and selected handling context to generate:

- Complaint summaries and issue explanations.
- Recommended steps.
- Information to prepare.
- Important notes.

Supported handling contexts are Regulator, Financial Company, Consumer Support, and Unspecified.
This is a research and portfolio prototype demonstrating NLP, machine learning, API development, and LLM integration.

See [API guide](/docs/api_guide.md) for api setup and implementation related information.

### Implemented

- Historical CFPB dataset preparation, validation, and exploratory analysis.
- Preliminary PII redaction and duplicate/conflicting-label handling.
- Independent Product, Issue, and Sub-issue classification pipelines.
- Model evaluation and prediction-margin analysis.
- Unified inference interface and FastAPI endpoints.
- Provider-independent LLM integration supporting Ollama and OpenAI.
- Context-aware structured guidance with Pydantic validation.
- Automated tests for classification, API, and LLM components.
- Initial qualitative LLM evaluation using synthetic complaint scenarios.

## Dataset

The project uses a historical export of the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/).

| Dataset detail | Value |
| :--- | ---: |
| Data period | May 2018 – April 2021 |
| Original records | 1,041,632 |
| Non-empty narratives | 439,860 |
| Narrative coverage | 42.23% |

Data preparation includes narrative filtering, preliminary regex-based PII redaction, target-specific duplicate and conflicting-label handling, and stratified dataset splitting.

See [Dataset Documentation](/docs/dataset.md) for the preparation methodology, validation results, and reproducibility instructions.

## Model Performance

The three LinearSVC classifiers were evaluated independently on their respective held-out test datasets.

| **Classification task** | **Model** | **Accuracy** | **Macro-F1** | **Weighted-F1** |
| :-- | --- | --- | --- | --- |
| Product | LinearSVC | 86.66% | 80.83% | 86.67% |
| Issue | LinearSVC | 64.32% | 32.92% | 62.78% |
| Sub-issue | LinearSVC | 55.04% | 29.88% | 53.47% |

Product classification achieves the strongest results. The lower Macro-F1 scores for Issue and Sub-issue indicate uneven performance across their larger number of categories.
The inference interface returns predicted labels, runner-up labels, and raw LinearSVC decision-score margins. These margins are not calibrated probabilities. Human-review threshold analysis is preliminary.

See the [Model Card](/docs/model_card.md) for model configurations, evaluation details, intended use, and limitations.

## Technology Stack

| **Category** | **Technologies** |
| :-- | :-- |
| Programming Language | Python|
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, TF-IDF, LinearSVC |
| Data Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| API | FastAPI, Uvicorn |
| Validation | Pydantic |
| LLM Integration | Ollama, OpenAI API |
| HTTP Client | HTTPX |
| Configuration | python-dotenv |
| Testing | pytest |
| Version Control | Git and GitHub |

## Project Structure

```text
complaint-intelligence/
├── data/
│    ├──raw/
│    └── processed/
├── docs/
├── reports/
│   └── figures/
├── scripts/
│   ├── data_preparation/
│   ├── data_validation/
│   ├── eda/
│   ├── modeling/
│   └── reporting/
│
├── src/
│   ├── api/
│   ├── inference/
│   ├── llm/
│   ├── preprocessing/
│   └── privacy/
│
├── tests/
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Getting Started

### 1. Clone the repository
```
git clone https://github.com/niks813/complaint-intelligence.git
cd complaint-intelligence
```
### 2. Create and activate a virtual environment
```
python -m venv .venv
```
#### Windows PowerShell
```
.venv\Scripts\Activate.ps1
```
#### Windows Command Prompt
```
.venv\Scripts\activate
```
#### Linux / macOS
```
source .venv/bin/activate
```
### 3. Install dependencies
```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
Python 3.14.x was used for development and testing. Package versions are specified in requirements.txt.

### 4. Prepare the dataset

Download the historical CFPB export:
```
CCDB_Export_2_May_2018_through_April_2021.zip
```
Place it in:
```
data/raw/CCDB_Export_2_May_2018_through_April_2021.zip
```
The dataset is not included in the repository.

Run the preparation scripts from the repository root:
```
# Initial cleaning and narrative redaction
python src/preprocessing/prepare_data.py

# Product dataset preparation and splitting
python scripts/data_preparation/product/prepare_product_dataset.py
python scripts/data_preparation/product/split_product_dataset.py

# Issue and Sub-issue dataset preparation and splitting
python scripts/data_preparation/prepare_issue_sub_issue_datasets.py
python scripts/data_preparation/split_issue_sub_issue_datasets.py
```
The resulting datasets are stored under `data/processed/`.

### 5. Prepare trained models and configure the LLM

The API requires the trained Product, Issue, and Sub-issue model artifacts under models/. Follow the training workflows under scripts/modeling/ if the artifacts are not available.
Configure the LLM provider using .env.example as a reference. For local inference, install Ollama and download the configured model. For hosted inference, provide an OpenAI API key.

Keep credentials in .env and never commit secrets to Git.

### 6. Start the API
```
python -m uvicorn src.api.main:app --reload
```
Open the interactive documentation:
```
http://127.0.0.1:8000/docs
```
The API exposes health and readiness checks, complaint classification, and LLM-based complaint assistance.

## Repository Documentation

| **Document** | **Description** |
| :-- | --- |
| [Dataset Documentation](/docs/dataset.md) | Dataset source, preparation, validation, filtering, and splits |
| [Model Card](/docs/model_card.md) | Model configurations, evaluation, intended use, and limitations |
| [System Architecture](docs/system_architecture.md) | Component responsibilities and system data flow |
| [LLM Response Evaluation](/docs/llm_response_evaluation.md) | Evaluation methodology, prompt comparisons, findings, and limitation |
| [API Guide](docs/api_guide.md) | Setup, provider configuration, endpoints, and troubleshooting |

## Privacy and Responsible Use

The preprocessing pipeline applies preliminary regex-based redaction to selected patterns, including email addresses, US-style phone numbers, SSN-like strings, and long numeric sequences. This is not comprehensive anonymization and does not guarantee removal of all personally identifiable information.

Classification predictions are suggestions, not verified facts. LLM-generated guidance may contain inaccuracies or unsupported assumptions. The current implementation does not independently verify guidance against authoritative external sources.

This project is an experimental portfolio prototype, not a production-validated financial decision system. It does not replace qualified human review or provide professional financial or legal advice.

Raw and processed datasets, trained model artifacts, prediction outputs, and environment secrets are excluded from Git version control.