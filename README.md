# AI-Powered Consumer Complaint Intelligence & Resolution Assistant

An NLP and machine learning project that transforms consumer financial complaint narratives into structured classifications and AI-generated complaint guidance.

The project combines three independently trained classification models with a unified inference interface, a FastAPI service, and an LLM-based assistance component supporting multiple handling contexts.

## Overview

Consumer financial complaints contain valuable information, but their unstructured narratives can be difficult to categorize and analyze consistently.

This project uses Natural Language Processing (NLP) and Machine Learning to classify complaint narratives into:

- **Product:** The financial product associated with the complaint.
- **Issue:** The primary problem described in the complaint.
- **Sub-issue:** A more specific category of the problem.

An LLM-based assistance component builds on these classifications to generate structured complaint summaries, issue explanations, recommended steps, and relevant information to prepare.
The system supports four handling contexts: Regulator, Financial Company, Consumer Support, and Unspecified.

The project is designed as a research and portfolio prototype demonstrating NLP, machine learning, API development, and LLM integration.

## Current Status

Implemented Classification, inference, FastAPI and LLM assistance

### Completed

- Historical CFPB dataset preparation and validation.
- Preliminary PII redaction and exploratory data analysis.
- Duplicate and conflicting-label handling.
- Independent Product, Issue, and Sub-issue classification datasets.
- TF-IDF-based model experiments and evaluation.
- Prediction-margin analysis for preliminary human-review assessment.
- Unified inference interface integrating all three classifiers.
- FastAPI endpoints for classification and complaint assistance.
- Provider-independent LLM integration supporting local and hosted providers.
- Context-aware structured complaint guidance.
- Pydantic validation of structured LLM responses.
- Automated tests covering classification, API, and LLM components.
- Initial qualitative LLM evaluation using synthetic complaint scenarios.

### Planned

- Retrieval-augmented generation (RAG) using authoritative consumer protection resources.
- Source-grounded recommendations with references that allow users to verify the information.
- Further evaluation of LLM response quality, factual consistency, and context suitability.
- Evaluation of the integrated system and its limitations before considering deployment.

### Model Performance

The final models were evaluated independently on their respective held-out test datasets.

| **Classification task** | **Model** | **Accuracy** | **Macro-F1** | **Weighted-F1** |
| :-- | --- | --- | --- | --- |
| Product | LinearSVC | 86.66% | 80.83% | 86.67% |
| Issue | LinearSVC | 64.32% | 32.92% | 62.78% |
| Sub-issue | LinearSVC | 55.04% | 29.88% | 53.47% |

Product classification achieves the strongest results. The lower Macro-F1 scores for Issue and Sub-issue indicate uneven performance across their larger number of categories.

The inference interface returns predicted labels, runner-up labels, and raw LinearSVC decision-score margins. These margins are not calibrated probabilities. Human-review threshold analysis is preliminary; an operational review workflow has not yet been implemented.

For model configurations, evaluation details, limitations, and intended use, see the [Model Card](/docs/model_card.md).

## Dataset

The project uses a historical export of the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/).

| Dataset detail | Value |
| :--- | ---: |
| Data period | May 2018 – April 2021 |
| Original records | 1,041,632 |
| Records with non-empty narratives | 439,860 |
| Narrative coverage | 42.23% |

The data preparation workflow includes narrative filtering, preliminary regex-based PII redaction, target-specific duplicate and conflicting-label handling, and stratified dataset splitting.

For the complete dataset description, preparation methodology, validation results, and reproducibility instructions, see the [Dataset Documentation](/docs/dataset.md).

## Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the structure, distribution, and characteristics of the historical CFPB complaint dataset before model development.

EDA scripts are organised uneder `scripts/eda/`

## Getting Started

### 1. Clone the repository
```
git clone https://github.com/niks813/complaint-intelligence.git
cd complaint-intelligence
```
### 2. Prerequisites

- Python 3.14.x (development and testing environment)
- Git
- pip
- Ollama (required for local LLM inference)
- OpenAI (required for hosted LLM inference)

### 3. Create a virtual environment
```
python -m venv .venv
```
Activate it:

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
### 4. Install dependencies
```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
The project uses Pandas, NumPy, Scikit-learn, SciPy, Matplotlib, Seaborn, Joblib, FastAPI, Pydantic, HTTPX, OpenAI, python-dotenv, Jupyter, and pytest. Exact package versions are listed in requirements.txt.

The LLM component supports local inference through Ollama and hosted inference through the OpenAI API. Ollama and its selected model must be installed separately when using the local provider.

### 5. Download the dataset

Download the historical CFPB export:
```
CCDB_Export_2_May_2018_through_April_2021.zip
```
Place it in:
```
data/raw/CCDB_Export_2_May_2018_through_April_2021.zip
```
The dataset is not included in this repository and must be obtained separately. Using a different export may change the resulting dataset sizes and evaluation results.

### 6. Run the data preparation workflow

Execute scripts from the repository root.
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

Model training, experimentation, and evaluation scripts are organized under `scripts/modeling/`. Refer to the [Model Card](/docs/model_card.md) for the selected model configurations and evaluation results.

### 7. Run the API

Start the FastAPI application from the repository root:
```
python -m uvicorn src.api.main:app --reload
```
The interactive API documentation is available at:
```
http://127.0.0.1:8000/docs
```
The API provides health and readiness checks, complaint classification, and LLM-based complaint assistance.
The LLM provider and model configuration are managed through environment variables. Refer to `.env.example` for the available configuration options. Keep API credentials and other secrets in .env, which must not be committed.

For local LLM inference, start Ollama and ensure the configured model is available before using the assistance endpoint. Refer to [API Guide](docs/api_guide.md) for detailed setup instructions, provider configuration, endpoint usage, and troubleshooting.

## Repository Documentation

| **Document** | **Description** |
| :-- | --- |
| [Dataset Documentation](/docs/dataset.md) | Dataset source, preparation, validation, filtering, and splits |
| [Model Card](/docs/model_card.md) | Model configurations, evaluation, intended use, and limitations |
| [System Architecture](docs/system_architecture.md) | Project components, their responsibilities, and how data flows through the system |
| [LLM Response Evaluation](/docs/llm_response_evaluation.md) | Evaluation methodology, prompt comparisons, findings, and limitation |
| [API Guide](docs/api_guide.md) | Environment configuration, execution workflow, API endpoints, and troubleshooting |

## Privacy and Responsible Use

The preprocessing pipeline applies preliminary regex-based redaction to selected patterns, including email addresses, US-style phone numbers, SSN-like patterns, and long numeric sequences.
This is not comprehensive anonymization and does not guarantee removal of all personally identifiable information.

he LLM component generates structured complaint guidance based on the supplied narrative and classification results. Its responses may contain inaccuracies, unsupported assumptions, or inappropriate recommendations. The current implementation does not independently verify generated guidance against authoritative external sources.

The classifiers produce predictions that should be treated as suggestions, not verified facts or decisions. The system is an experimental portfolio prototype, not a production-validated financial decision system. It does not replace qualified human review or provide professional financial or legal advice.

Raw and processed datasets, trained model artifacts, prediction output files, and environment secrets are excluded from Git version control.

## Technology Stack

| **Category** | **Technologies** |
| :-- | :-- |
| Programming Language | Python|
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Natural Language Processing | TF-IDF, text preprocessing |
| Data Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| API Framework | FastAPI, Uvicorn |
| Data Validation | Pydantic |
| LLM Integration | OpenAI API, Ollama |
| HTTP Client | HTTPX |
| Configuration | python-dotenv |
| Testing | pytest |
| Development Environment | VS Code |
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
Raw data, processed data, and trained model artifacts are generated locally and are not committed to the repository.

## Future Direction

Future development will focus on:

1. Exploring retrieval-augmented generation (RAG) using authoritative consumer protection resources.
2. Developing source-grounded complaint guidance with verifiable references.
3. Further evaluating LLM response quality, factual consistency, and context suitability.
4. Assessing the complete system's limitations and suitability for potential deployment.

The project is being developed incrementally, with emphasis on reproducibility, transparent evaluation, modular architecture, and responsible use of machine learning and language models.