# AI-Powered Consumer Complaint Intelligence & Resolution Assistant

## Overview

This project aims to develop an AI-powered system that analyzes consumer financial complaints, identifies the financial products and issues involved, and eventually assists users in understanding complaints and exploring appropriate resolution steps.

Using Natural Language Processing (NLP) and Machine Learning, the system is being developed to extract structured information from unstructured consumer complaint narratives.

The planned system will support:

- Financial product classification.

- Complaint issue and sub-issue classification.

- Prediction confidence and uncertainty assessment.

- Human-review recommendations for uncertain predictions.

- Complaint summarization and suggested support next steps.

The project is being developed incrementally, starting with independent text classification models before integrating them into a complaint assistance workflow.

## Problem Statement

Consumer financial complaints contain valuable information about problems experienced by customers. However, these complaints are written in unstructured natural language, making them difficult to categorize, analyze, and process consistently at scale.

This project aims to address that challenge by developing an intelligent complaint analysis system that converts complaint narratives into structured information and eventually provides useful insights and resolution guidance.

## Dataset

**Source:** [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)

| Dataset detail | Value |
| :--- | ---: |
| Data period | May 2018 – April 2021 |
| Original records | 1,041,632 |
| Records with non-empty narratives | 439,860 |
| Target variable | Product |
| Number of product categories | 9 |


The dataset contains consumer complaint narratives and associated information, including product, issue, sub-issue, company, submission method, and response details.

The raw and processed datasets are excluded from this repository.

## Project Workflow

1. Data inspection and understanding.

2. Data cleaning and preprocessing.

3. Preliminary personally identifiable information (PII) redaction.

4. Exploratory Data Analysis (EDA).

5. Target-label analysis.

6. Duplicate and conflicting-label analysis.

7. Modeling dataset preparation.

8. Stratified train, validation, and test splitting.

9. TF-IDF feature extraction.

10. Baseline model development and comparison.

11. Hyperparameter and feature configuration experiments.

12. Class-level performance and error analysis.

13. Prediction uncertainty and human-review assessment.

14. Integration of Product, Issue, and Sub-issue classification.

15. Development of complaint summarization and resolution assistance.

16. Application development, testing, and deployment.

## Work Completed

### Data Preparation and Analysis

- Inspected the original CFPB dataset and selected a suitable historical dataset.

- Processed the dataset in chunks to manage memory usage.

- Removed records with empty complaint narratives.

- Applied preliminary regex-based redaction to selected email addresses, phone numbers, SSN-like patterns, and long numeric sequences.

- Validated the cleaned dataset, including required columns, missing narratives, and date values.

- Conducted exploratory data analysis to understand product distribution, complaint issues, narrative lengths, and response patterns.

- Compared Product, Issue, and Sub-issue as potential classification targets.

- Analyzed duplicate narratives and conflicting target labels.

- Prepared independent modeling datasets for Product, Issue, and Sub-issue classification.

- Created stratified training, validation, and test datasets while preventing normalized narrative overlap between splits.

- Excluded extremely rare categories from the initial Issue and Sub-issue modeling datasets rather than merging unrelated labels.

### Product Classification

Developed and compared TF-IDF-based text classification models using Logistic Regression and LinearSVC.

Experiments included:

- Unigram, bigram, and trigram feature configurations.

- Logistic Regression regularization tuning.

- LinearSVC regularization tuning.

- Class-weighted and unweighted model comparisons.

- Class-level precision, recall, and F1 analysis.

- Prediction uncertainty analysis using LinearSVC decision-score margins.

- Human-review threshold analysis.

### Final Product model evaluation

The selected Product classifier is a class-weighted LinearSVC with trigram TF-IDF features.

| Metric | Top performance |
| :--- | ---: |
| Accuracy | 86.66% |
| Macro F1-score | 80.83% |
| Weighted F1-score | 86.67% |


The final evaluation was performed on the held-out test dataset, which was not used for model selection or tuning.

## Product Modeling Dataset Summary

| Metric | Value |
| :--- | ---: |
| Original records with narrativs | 439,860 |
| Records removed due to conflicting labels | 6,725 |
| Additional duplicate records removed | 59,976 |
| Final modeling records | 373,159 |
| Product categories | 9 |
| Training records | 261,211 |
| Validation records | 55, 974 |
| Test records | 55,974 |

## Issue Classification

Prepared a separate Issue classification dataset and evaluated multiple machine learning approaches.

Completed experiments include:

- Logistic Regression baseline attempt.

- LinearSVC with 150,000 TF-IDF features.

- SGDClassifier with hinge loss.

- Class-weighted LinearSVC.

- LinearSVC with 300,000 TF-IDF features.

- Class-level performance and confusion matrix analysis.

### Current leading Issue experiment:

| Metric | Validation performance |
| :--- | ---: |
| Accuracy | 64.34% |
| Macro F1-score | 32.77% |
| Weighted F1-score | 62.98% |

This result comes from the unweighted LinearSVC experiment using 300,000 TF-IDF features. Issue model experimentation is still ongoing; this is not yet a final selected model.

## Sub-issue Classification

- Prepared a separate Sub-issue modeling dataset.

- Analyzed missing labels, duplicate narratives, conflicting labels, and rare categories.

- Created stratified training, validation, and test datasets.

- Model training and evaluation are pending.

## Modeling Dataset Summary

| Target | Modeling records | Categories retained |
| :--- | :---: | ---: |
|Product | 373, 159 | 9 |
| Issue | 372,880 | 77 |
| Sub-issue | 316,398 | 161 |

Each target has its own independently prepared dataset and stratified splits.

## Technology Stack

**Programming Language:** Python

**Development Environment:** Visual Studio Code

**Data Processing:** Pandas, NumPy

**Data Visualization:** Matplotlib, Seaborn

**Machine Learning:** Scikit-learn

**Natural Language Processing:** TF-IDF, text preprocessing

**Model Persistence:** Joblib

**Version Control:** Git and GitHub

Repository Structure
```
complaint-intelligence/
│
├── reports/
│   ├── figures/
│   ├── label_analysis/
│   ├── tuning/
│   ├── final_evaluation/
│   └── issue_classification/
│       └── experiments/
│
├── scripts/
│   ├── Analysis scripts
│   └── Results scripts
│
├── src/
│   ├── data preparation scripts
│   ├── validation and analysis scripts
│   ├── model training scripts
│   └── evaluation scripts
│
├── data/                 # Excluded from Git
├── models/               # Excluded from Git
├── tests/
│
├── .gitignore
├── README.md
└── requirements.txt
```
## Current Status

### In Progress – Product Classification Evaluated; Issue Classification Under Development

Completed:

- Data cleaning and preliminary PII redaction.

- Exploratory data analysis and label analysis.

- Duplicate and conflicting-label handling.

- Independent modeling dataset preparation.

- Stratified train, validation, and test splitting.

- Product classification experiments and held-out test evaluation.

- Initial Issue classification experiments and validation analysis.

- Sub-issue dataset preparation.

In progress:

- Further Issue classification experiments and model selection.

Planned:

- Sub-issue model development and evaluation.

- Combined classification workflow supporting narrative-only and optional known labels.

- Prediction confidence and human-review integration.

- Complaint summarization and resolution suggestions.

- Application development and deployment.

## Data Privacy and Limitations

The project applies preliminary regex-based redaction to selected patterns of potentially sensitive information in complaint narratives.

Regex-based redaction cannot guarantee the removal of all personally identifiable information. Additional privacy assessment, stronger detection and redaction mechanisms, and appropriate safeguards will be necessary before any real-world deployment.

Traditional TF-IDF-based classification also has limitations, particularly when distinguishing semantically similar complaint categories and handling underrepresented classes.

The original and processed datasets, as well as trained model files, are excluded from this repository.