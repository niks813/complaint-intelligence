# AI-Powered Consumer Complaint Intelligence & Resolution Assistant

An NLP and machine learning project that transforms consumer financial complaint narratives into structured classifications.
The project currently includes three independently trained classification models and a unified inference interface. The broader complaint assistance system is planned future work.

## Overview

Consumer financial complaints contain valuable information, but their unstructured narratives can be difficult to categorize and analyze consistently.

This project uses Natural Language Processing (NLP) and Machine Learning to classify complaint narratives into:

- **Product:** The financial product associated with the complaint.
- **Issue:** The primary problem described in the complaint.
- **Sub-issue:** A more specific category of the problem.

The longer-term goal is to build on these classification capabilities to support complaint understanding, human review, summarization, and resolution guidance.

## Current Status

Classification models and unified inference implemented

### Completed

- Historical CFPB dataset preparation and validation.
- Preliminary PII redaction and exploratory data analysis.
- Duplicate and conflicting-label handling.
- Independent Product, Issue, and Sub-issue classification datasets.
- TF-IDF-based model experiments and evaluation.
- Prediction-margin analysis for preliminary human-review assessment.
- Unified inference interface integrating all three classifiers.
- Automated tests, with all 17 tests passing.

### Planned

- Validation-informed human-review routing.
- Complaint summarization and source-grounded support recommendations.
- Integrated application development and deployment.
- Further privacy and model-reliability improvements.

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

### EDA Visualizations

**1. Top Financial Products**

![Top Financial Products](reports/figures/top_products.png)

**2. Top Complaint Issues**

![Top Complaint Issues](reports/figures/top_issues.png)

**3. Top Complaint Sub-issues**

![Top Complaint Sub-issues](reports/figures/top_sub_issues.png)

**4. Complaint Narrative Length Distribution**

![Complaint Narrative Lengths](reports/figures/narrative_lengths.png)

**5. Monthly Complaint Distribution**

![Monthly Complaint Distribution](reports/figures/monthly_complaints.png)

EDA scripts are organized under `scripts/eda/`.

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
The project uses Pandas, NumPy, Scikit-learn, SciPy, Matplotlib, Seaborn, Joblib, Jupyter, and pytest. Exact package versions are listed in requirements.txt.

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

## Repository Documentation

| **Document** | **Description** |
| :-- | --- |
| [Dataset Documentation](/docs/dataset.md) | Dataset source, preparation, validation, filtering, and splits |
| [Model Card](/docs/model_card.md) | Model configurations, evaluation, intended use, and limitations |
| [System Architecture](docs/system_architecture.md) | Project components, their responsibilities, and how data flows through the system |

## Privacy and Responsible Use

The preprocessing pipeline applies preliminary regex-based redaction to selected patterns, including email addresses, US-style phone numbers, SSN-like patterns, and long numeric sequences.
This is not comprehensive anonymization and does not guarantee removal of all personally identifiable information.
The classifiers are experimental portfolio models. Their predictions should be treated as suggestions, not verified facts or decisions. They are not intended to provide financial or legal advice or replace qualified human review.
Raw and processed datasets, trained model artifacts, and prediction output files are excluded from Git version control.

## Technology Stack

| **Category** | **Technologies** |
| :-- | :-- |
| Programming Language | Python|
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Natural Language Processing | TF-IDF, text preprocessing |
| Data Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Notebook Environment | Jupyter, ipykernel |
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
│   ├── inference/
│   └── preprocessing/
│
├── tests/
├── .gitignore
├── README.md
└── requirements.txt
```
Raw data, processed data, and trained model artifacts are generated locally and are not committed to the repository.

## Future Direction

The next development phase will focus on:

1. Building a human-review workflow for uncertain predictions.
2. Improving Issue and Sub-issue classification reliability.
3. Exploring complaint summarization and source-grounded resolution assistance.
4. Integrating the components into an application.
5. Strengthening privacy safeguards and evaluating deployment requirements.
6. The project is being developed incrementally, with emphasis on reproducibility, transparent evaluation, and responsible use of machine learning.