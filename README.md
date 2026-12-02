# AI-Powered Consumer Complaint Intelligence & Resolution Assistant

## Overview

This project aims to develop an AI-powered system that analyzes consumer financial complaints, identifies the financial products and issues involved, and eventually assists users in understanding complaints and exploring appropriate resolution steps.

Using Natural Language Processing (NLP) and Machine Learning, the system converts unstructured consumer complaint narratives into structured information.

The planned system will support:

- Financial product classification.
- Complaint issue and sub-issue classification.
- Prediction confidence and uncertainty assessment.
- Human-review recommendations for uncertain predictions.
- Complaint summarization and suggested support next steps.
- Integration of classification results into a unified complaint assistance workflow.

Development is being carried out incrementally. The current work focuses on building and evaluating independent text classification models, with the broader complaint analysis and assistance workflow planned as a subsequent stage.

## Getting the Project

### 1. Clone the Repository

Clone the repository to your local machine:
```
git clone https://github.com/niks813/complaint-intelligence
```
Navigate to the project directory:
```
cd complaint-intelligence
```
### 2. Prerequisites

Make sure the following software is installed:

- **Python 3.14.x** - The version used for project development and testing.
- **Git** - For cloning and managing the repository.
- **pip** - Python's package installer (included with standard Python installations).

### 3. Create and Activate a Virtual Environment

Creating a virtual environment keeps the project's dependencies isolated from other Python projects.

Create the environment:
```
python -m venv .venv
```
Activate the environment.

Windows(Command Prompt):
```
.venv\Scripts\activate
```
Windows (PowerShell):
```
.venv\Scripts\Activate.ps1
```
Linux / macOS:
```
source .venv/bin/activate
```
### 4. Install Dependencies

Upgrade pip and install the required packages:
```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
The main dependencies include:
| **Dependency** | **Purpose** |
| :--- | :--- |
| Pandas | Data processing and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |
| Scikit-learn | TF-IDF feature extraction, model training, and evaluation |
| SciPy | Scientific computing |
| Joblib | Saving and loading trained models |
| Jupyter | Notebook support |
| ipykernel | Running notebooks in Jupyter and VS Code |
| pytest | Automated testing |

The exact package versions are specified in `requirements.txt`.

### 5. Download the Dataset

This project uses historical consumer complaint data from the Consumer Financial Protection Bureau (CFPB).

**Source:** [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)

**Required dataset:** CCDB_Export_2_May_2018_through_April_2021.zip

Download the historical export and place the ZIP file in the following directory:

`data/raw/CCDB_Export_2_May_2018_through_April_2021.zip`

The preprocessing script uses this file as its raw data source.

Note: The dataset is not included in this repository. You must download it separately. Using a different export may produce different dataset sizes and model evaluation results.

### 6. Run the Project

The project is organized into individual scripts. Run the relevant scripts in the following general order:

1. **Data preprocessing:** Clean the raw complaint data, perform preliminary narrative redaction, and prepare the cleaned dataset.
2. **Classification dataset preparation:** Prepare separate datasets for Product, Issue, and Sub-issue classification.
3. **Data splitting:** Create training, validation, and test datasets for each classification task.
4. **Model training:** Train the classification models using the training datasets.
5. **Model evaluation:** Evaluate the trained models using the held-out test datasets and metrics such as Accuracy, Macro-F1, and Weighted-F1.
6. **Human-review analysis:** Analyze prediction margins and evaluate preliminary review thresholds using validation data.

Refer to the corresponding scripts under the `scripts/` and `src/` directories. Execute individual scripts from the repository root so that project paths resolve correctly.

### Important Notes

- Raw datasets, processed datasets, and trained model files are excluded from the repository.
- These files must be generated locally by following the project workflow.
- Model evaluation results documented in this README are based on held-out test datasets.
- The project currently focuses on the development and evaluation of classification models. The integrated complaint assistance application and its additional features are planned future work.

## Problem Statement

Consumer financial complaints contain valuable information about the issues customers experience with financial products and services. However, these complaints are typically submitted as unstructured natural language, making them difficult to categorize, analyze, and process consistently at scale.

Manually identifying the financial product involved and classifying the specific issue and sub-issue can be time-consuming and challenging, particularly across large volumes of complaints.

This project aims to address these challenges by developing an intelligent complaint analysis system that transforms unstructured complaint narratives into structured information using Natural Language Processing (NLP) and Machine Learning. The broader goal is to build on these classification capabilities to help users understand complaints and explore relevant resolution guidance.

## Dataset

| Dataset detail | Value |
| :--- | ---: |
| Data period | May 2018 – April 2021 |
| Original records | 1,041,632 |
| Records with non-empty narratives | 439,860 |
| Classification targets | Product, Issue, Sub-issue |

The dataset contains consumer complaint narratives and associated information, including product, issue, sub-issue, company, submission method, and company response details.

### Data Preparation

The raw dataset was processed to:

- Retain complaints with non-empty narratives.
- Remove unnecessary fields, including Complaint ID and ZIP code.
- Apply preliminary regex-based redaction to selected potentially sensitive patterns in complaint narratives.
- Prepare separate datasets for Product, Issue, and Sub-issue classification.

## Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the structure, distribution, and characteristics of the historical CFPB complaint dataset before model development.

The analysis included:

- Monthly complaint volume and narrative availability over time.
- Distribution of complaints across financial products.
- Distribution of complaints across Issue and Sub-issue categories.
- Complaint narrative length distribution.
- Product class imbalance in the training dataset.
- TF-IDF vocabulary size, document frequency, and sparse matrix characteristics for Product classification.

### EDA Visualizations

**1. Top Financial Products**

![Top Financial Products](reports/figures/top_products.png)

**2. Top Complaint Issues**

![Top Complaint Issues](reports/figures/top_issues.png)

**3. Top Complaint Sub-issues**

![Top Complaint Sub-issues](reports/figures/top_sub_issues.png)

**4. Complaint Narrative Length Distribution**

![Complaint Narrative Length Distribution](reports/figures/narrative_lengths.png)

**5. Monthly Complaint Distribution**

![Monthly Complaint Distribution](reports/figures/monthly_complaints.png)

### EDA Scripts

EDA scripts are organized under `scripts/eda/`, with additional Product-specific analysis under `scripts/eda/product/`.

The exploratory analysis helped guide dataset preparation, identify class imbalance, and inform feature configuration and subsequent classification experiments.

## Project Workflow

The project follows an incremental workflow, progressing from data preparation and exploratory analysis to independent classification models and, eventually, an integrated complaint assistance system.

### Completed Work

1. **Data inspection:** Examine the historical CFPB dataset to understand its structure, completeness, and characteristics.
2. **Data cleaning and preprocessing:** Clean complaint records and prepare the narrative data for analysis.
3. **Preliminary PII redaction:** Apply regex-based redaction to selected potentially sensitive patterns in complaint narratives.
4. **Exploratory Data Analysis (EDA):** Analyze complaint trends, category distributions, narrative lengths, and class imbalance.
5. **Target-label analysis:** Examine Product, Issue, and Sub-issue labels and their distributions.
6. **Duplicate and conflicting-label analysis:** Identify and handle duplicate narratives and inconsistent target labels.
7. **Modeling dataset preparation:** Create separate classification datasets for Product, Issue, and Sub-issue.
8. **Data splitting:** Generate stratified training, validation, and test sets.
9. **Feature extraction:** Apply TF-IDF vectorization to convert complaint narratives into numerical features.
10. **Baseline model development and comparison:** Establish baseline classification performance.
11. **Model experiments:** Evaluate different feature configurations, hyperparameters, and class-weighting strategies.
12. **Performance and error analysis:** Examine overall metrics, class-level performance, and classification errors.
13. **Prediction uncertainty analysis:** Use LinearSVC decision-score margins to assess prediction uncertainty.
14. **Human-review threshold analysis:** Evaluate preliminary review thresholds using validation data for Product, Issue, and Sub-issue classification.
15. **Independent model evaluation:** Evaluate the selected classification models on their respective held-out test datasets.

### Planned Work

16. **Model integration:** Combine the Product, Issue, and Sub-issue classifiers into a unified complaint analysis workflow.
17. **Complaint summarization and resolution assistance:** Explore complaint summarization and relevant support next steps.
18. **Application development and deployment:** Develop, test, and deploy an application that brings the classification and assistance capabilities together.

## Work Completed

### Data Preparation and Analysis

- Inspected the original CFPB dataset and selected the historical export covering May 2018 to April 2021.
- Processed the dataset in chunks to manage memory usage.
- Removed records with empty complaint narratives.
- Applied preliminary regex-based redaction to selected email addresses, phone numbers, SSN-like patterns, and long numeric sequences.
- Validated the cleaned dataset, including required columns, missing narratives, and date values.
- Conducted exploratory data analysis to understand complaint trends, product distribution, issue and sub-issue categories, narrative lengths, and response patterns.
- Evaluated Product, Issue, and Sub-issue as separate classification targets.
- Analyzed duplicate narratives and conflicting target labels for each classification task.
- Prepared independent modeling datasets for Product, Issue, and Sub-issue classification.
- Created stratified training, validation, and test splits for each target.
- Prevented normalized complaint narratives from overlapping across the training, validation, and test splits.
- Excluded Issue and Sub-issue categories with fewer than five examples from their initial modeling datasets rather than merging unrelated labels.

### Modeling Dataset Summary

The following table presents the final dataset sizes after target-specific filtering and before model training.

| Target | Modeling records | Categories retained | Training records | Validation records | Test records |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Product | 373,159 | 9 | 261,211 | 55,974 | 55,974 |
| Issue | 372,880 | 77 | 261,016 | 55,932 | 55,932 |
| Sub-issue | 316,398 | 161 | 221,478 | 47,460 | 47,460 |

Each classification target has its own independently prepared dataset and stratified splits. The resulting datasets use a 70% training, 15% validation, and 15% test allocation.

## Product Classification

Developed and compared TF-IDF-based text classification models using Logistic Regression and LinearSVC.

Experiments included:

- Unigram, bigram, and trigram feature configurations.
- Logistic Regression regularization tuning.
- LinearSVC regularization tuning.
- Class-weighted and unweighted model comparisons.
- Class-level precision, recall, and F1-score analysis.
- Prediction uncertainty analysis using LinearSVC decision-score margins.
- Human-review threshold analysis.

### Final Product Model Evaluation

The selected Product classifier is a class-weighted LinearSVC using unigram, bigram and trigram TF-IDF features and C=1.0.

Evaluation was performed on the held-out test dataset, which was not used for model selection or hyperparameter tuning.

| Metric | Test performance |
| :--- | ---: |
| Accuracy | 86.66% |
| Macro F1-score | 80.83% |
| Weighted F1-score | 86.67% |

### Product Human-Review Assessment

LinearSVC decision-score margins were analyzed using the validation dataset to investigate how uncertain predictions could be routed for human review.

The margin is calculated as the difference between the highest and second-highest class decision scores. Predictions with margins below a selected threshold are flagged for review, while the remaining predictions are automatically accepted.

| Decision-score margin threshold | Predictions requiring review | Automatic prediction coverage |
| :--- | ---: | ---: |
| 0.25 | 8.62% | 91.38% |
| 0.50 | 16.58% | 83.42% |
| 0.75 | 24.55% | 75.45% |
| 1.00 | 32.95% | 67.05% |

These margins are not calibrated probabilities. The thresholds represent preliminary experimental settings and require further validation before being used in a real-world human-review workflow.

## Issue Classification

Prepared an independent Issue classification dataset and evaluated multiple TF-IDF-based machine learning approaches.

Experiments included:

- Logistic Regression baseline.
- LinearSVC with 150,000 and 300,000 TF-IDF features.
- SGDClassifier with hinge loss.
- Class-weighted and unweighted LinearSVC comparisons.
- LinearSVC regularization tuning.
- TF-IDF minimum document frequency experiments.
- Class-level performance and confusion analysis.

### Final Issue Model Evaluation

The selected Issue classifier is an unweighted LinearSVC using TF-IDF unigram and bigram features, with min_df=5, max_features=300000, and C=0.5.

Evaluation was performed on the held-out test dataset.

| Metric | Test performance |
| :--- | ---: |
| Accuracy | 64.32% |
| Macro F1-score | 32.92% |
| Weighted F1-score | 62.78% |

The difference between accuracy and macro F1-score indicates substantial variation in performance across Issue categories. The model performs less consistently on underrepresented and difficult-to-distinguish classes.

### Issue Human-Review Assessment

LinearSVC decision-score margins were analyzed using the validation dataset to investigate how uncertain predictions could be routed for human review.

Predictions with margins below a selected threshold are flagged for review, while the remaining predictions are automatically accepted.

| Decision-score margin threshold | Predictions requiring review | Automatic prediction coverage |
| :--- | ---: | ---: |
| 0.25 | 26.93% | 73.07% |
| 0.50 | 45.61% | 54.39% |
| 0.75 | 59.68% | 40.32% |
| 1.00 | 70.68% | 29.32% |

As the threshold increases, more predictions are referred for review, reducing automatic coverage. This analysis illustrates the trade-off between automatic prediction coverage and review effort.

These margins are not calibrated probabilities. The thresholds represent preliminary experimental settings and require further validation before being used in a real-world human-review workflow.

## Sub-issue Classification

Prepared an independent Sub-issue dataset and evaluated multiple TF-IDF-based classification approaches.

Experiments included:

- LinearSVC baseline.
- SGDClassifier with hinge loss.
- Multinomial Naive Bayes.
- Class-weighted LinearSVC.
- LinearSVC regularization tuning.
- TF-IDF minimum document frequency experiments.
- Class-level precision, recall, and F1-score analysis.
- Confusion analysis to identify frequently confused categories.

### Final Sub-issue Model Evaluation

The selected Sub-issue classifier is an unweighted LinearSVC using TF-IDF unigram and bigram features, with min_df=2, max_features=300000, and C=1.0.

The model was evaluated on the held-out test dataset.

| Metric | Test performance |
| :--- | ---: |
| Accuracy | 55.04% |
| Macro F1-score | 29.88% |
| Weighted F1-score | 53.47% |

Sub-issue classification is a more fine-grained task involving 161 retained categories. The relatively low macro F1-score indicates that the model has difficulty consistently identifying many individual categories, particularly those with limited training examples or overlapping meanings.

### Sub-issue Human-Review Assessment

LinearSVC decision-score margins were analyzed using the validation dataset to investigate how uncertain predictions could be routed for human review.

Predictions with margins below a selected threshold are flagged for review, while the remaining predictions are automatically accepted.

| Decision-score margin threshold | Predictions requiring review | Automatic prediction coverage |
| :--- | ---: | ---: |
| 0.25 | 35.61% | 64.39% |
| 0.50 | 54.57% | 45.43% |
| 0.75 | 66.86% | 33.14% |
| 1.00 | 76.07% | 23.93% |

As the threshold increases, more predictions are referred for review, reducing automatic coverage. This analysis illustrates the trade-off between automatic prediction coverage and review effort.

These margins are not calibrated probabilities. The thresholds represent preliminary experimental settings and require further validation before being used in a real-world human-review workflow.

## Final Model Configuration

The following table summarizes the selected model configurations used for the final evaluation of each classification task.

| Target | Selected Model | TF-IDF Features | Key Model Parameters | Test Samples |
| --- | --- | --- | --- | --- |
| Product | LinearSVC | Unigram + Bigram + Trigram | `C=1.0`, `min_df=2`, `max_df=0.95`, `class_weight='balanced'` | 55,974 |
| Issue | LinearSVC | Unigram + Bigram | `C=0.5`, `min_df=5`, `max_features=300000`, `max_df=0.95`, `class_weight=None` | 55,932 |
| Sub-issue | LinearSVC | Unigram + Bigram | `C=1.0`, `min_df=2`, `max_features=300000`, `max_df=0.95`, `class_weight=None` | 47,460 |

## Human Review and Prediction Uncertainty

Human review is an important component of the planned complaint assistance system.

Initial prediction uncertainty and human-review threshold analyses were conducted for all three classification models: Product, Issue, and Sub-issue.

The analysis uses LinearSVC decision-score margins, calculated as the difference between the highest and second-highest class decision scores. Predictions with margins below a selected threshold are flagged for review, while the remaining predictions are considered for automatic acceptance.

The analysis evaluates:

- Automatic prediction coverage and review rates.
- Accuracy of automatically accepted predictions.
- Classification errors sent for human review.
- Macro-F1 of automatically accepted predictions.

All threshold analyses were performed using validation data rather than the held-out test datasets.

Limitations:

- LinearSVC decision scores and margins are not calibrated probabilities.
- The evaluated thresholds are preliminary and are not finalized operational review policies.
- Further validation is required before applying these thresholds in a real-world workflow.
- Recording reviewer corrections and incorporating them into future model improvements remain planned work.

## Technology Stack

| **Category** | **Technologies** |
| :-- | :-- |
| Programming Language | Python|
| Development Environment | Visual Studio Code |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Natural Language Processing | TF-IDF, text preprocessing |
| Model Persistence | Joblib |
| Notebook Environment | Jupyter, ipykernel |
| Testing | pytest |
| Version Control | Git and GitHub |

## Repository Structure

```text
complaint-intelligence/
│
├── reports/
│   ├── figures/
│   ├── label_analysis/
│   ├── product_classification/
│   ├── issue_classification/
│   └── sub_issue_classification/
│
├── scripts/
│   ├── data_preparation/
│   ├── data_validation/
│   ├── eda/
│   │   └── product/
│   ├── modeling/
│   │   ├── product/
│   │   ├── issue/
│   │   └── sub_issue/
│   └── reporting/
│
├── src/
│   └── preprocessing/
│
├── tests/
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Current Status

### Completed

- Historical CFPB dataset inspection and selection.
- Data cleaning and preliminary PII redaction.
- Exploratory data analysis and label analysis.
- Duplicate and conflicting-label handling.
- Independent Product, Issue, and Sub-issue modeling dataset preparation.
- Stratified train, validation, and test splitting.
- Product model experiments and held-out test evaluation.
- Product prediction uncertainty and initial human-review threshold analysis.
- Issue model experiments, selection, and held-out test evaluation.
- Sub-issue model experiments and held-out test evaluation.
- Class-level performance analysis and error analysis.
- Prediction uncertainty analysis using LinearSVC decision-score margins for all three classification targets.
- Initial human-review threshold analysis using validation data for Product, Issue, and Sub-issue.
- Experiment reporting and model artifact organization.

### Planned

- Planning the integration of the three independently developed classifiers into a unified prediction workflow.

### Future Goals

1. Classification Workflow Integration

- Integrate Product, Issue, and Sub-issue classifiers into a single prediction pipeline.
- Support complaint classification using narrative text.
- Support optional known labels to improve downstream classification where appropriate.
- Define how predictions should be handled when upstream classifications are uncertain.
- Evaluate the complete workflow rather than only independent classifiers.

2. Human Review and Model Reliability

- Implement human-review routing for uncertain predictions across all three classification targets.
- Determine suitable operational review criteria using validation results and further evaluation.
- Explore confidence calibration where appropriate, since LinearSVC decision scores are not calibrated probabilities.
- Evaluate class-specific reliability and automatic prediction coverage.
- Add mechanisms to capture and analyze human corrections.
- Reassess model performance as additional reviewed examples become available.

3. Complaint Summarization and Resolution Assistance

- Generate concise summaries of complaint narratives.
- Extract important complaint details and customer-reported problems.
- Provide suggested support next steps based on complaint information.
- Explore appropriate NLP or language-model approaches for summarization and assistance.
- Ensure that suggested steps are grounded in reliable information and do not present unsupported claims as facts.

4. Application Development

- Develop an application interface for submitting complaint narratives.
- Display predicted Product, Issue, and Sub-issue categories.
- Present uncertainty indicators and human-review recommendations.
- Display complaint summaries and suggested next steps.
- Provide appropriate error handling and input validation.

5. Testing, Privacy, and Deployment

- Expand automated tests for preprocessing, PII redaction, model predictions, and application workflows.
- Strengthen PII detection and redaction beyond the current regex-based approach.
- Assess privacy, security, and data-handling requirements.
- Evaluate model behavior on unseen and potentially changing complaint data.
- Package and deploy the application after appropriate testing and validation.
- Monitor model performance and establish a process for future updates.

## Data Privacy and Limitations

### PII Detection and Redaction

The project applies preliminary regex-based redaction to selected patterns of potentially sensitive information in consumer complaint narratives during preprocessing.

The current redaction patterns target:

- Email addresses
- US-style phone numbers
- SSN-like patterns
- Long numeric sequences

These patterns provide an initial layer of protection but do not guarantee comprehensive PII detection or removal. They may miss other identifying information, including personal names, street addresses, and dates of birth. They may also incorrectly redact some legitimate numeric information.

Additional privacy assessment, stronger detection and redaction mechanisms, and appropriate safeguards will be necessary before any real-world deployment.

### Data Handling

- Raw CFPB datasets, processed datasets, and trained model files are excluded from version control.
- Prediction output CSV files are excluded from version control.
- Complaint narratives undergo preliminary regex-based PII redaction during preprocessing.
- Data validation scripts report aggregate statistics without displaying raw complaint narratives.
- Evaluation reports contain aggregate metrics, class-level performance results, confusion matrices, and error summaries rather than raw complaint narratives.
- Any future application will require appropriate input handling, access controls, and data protection measures.

### Model Limitations

- TF-IDF represents text using token-based features and does not fully capture semantic meaning or contextual relationships.
- Issue and Sub-issue categories can have overlapping language and meanings, making fine-grained classification challenging.
- Underrepresented categories can have substantially lower classification performance.
- LinearSVC decision scores and margins are not calibrated probabilities.
- Classification performance varies across categories, so overall accuracy alone does not represent model reliability.
- Automated predictions should not be treated as definitive decisions, particularly for uncertain or low-performing categories.

Human review, additional validation, and appropriate safeguards will be required before using the system in a real-world complaint assistance workflow.

## References

- **Scikit-learn:** https://scikit-learn.org/stable/
- **Pandas:** https://pandas.pydata.org/docs/
- **NumPy:** https://numpy.org/doc/
- **Matplotlib:** https://matplotlib.org/stable/
- **Seaborn:** https://seaborn.pydata.org/
- **Consumer Financial Protection Bureau (CFPB):** Dataset source documented in the [Download the dataset](#5-download-the-dataset) section.