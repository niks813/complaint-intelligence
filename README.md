# AI-Powered Consumer Complaint Intelligence & Resolution Assistant

## Overview

This project aims to build an AI-powered system that analyzes consumer financial complaints, identifies the type of financial product associated with a complaint, and eventually assists users in understanding and resolving common complaint-related problems.

The project uses **Natural Language Processing (NLP)** and **Machine Learning** to extract useful information from unstructured consumer complaint narratives.

## Problem Statement

Consumer financial complaints contain valuable information about problems experienced by customers. However, these complaints are written in unstructured natural language, making them difficult to organize, categorize, and analyze at scale.

This project aims to address that challenge by developing a system that can:

- Classify consumer complaints into relevant financial product categories.
- Identify patterns and trends in consumer complaints.
- Eventually provide useful insights and resolution guidance through an AI-powered assistant.

## Dataset

**Source:** [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)

- **Period:** May 2018 – April 2021
- **Original records:** 1,041,632
- **Records with non-empty complaint narratives:** 439,860
- **Target variable:** Product
- **Number of product categories:** 9

The dataset contains complaint narratives along with associated information such as product, issue, company, submission method, and response details.

The raw and processed datasets are excluded from this repository.

## Project Workflow

1. Data inspection and understanding
2. Data cleaning and preprocessing
3. Preliminary personally identifiable information (PII) redaction
4. Exploratory Data Analysis (EDA)
5. Target-label analysis
6. Duplicate and conflicting-label analysis
7. Preparation of the modeling dataset
8. Train, validation, and test splitting
9. NLP feature extraction and baseline model development
10. Model comparison and optimization
11. Model evaluation and interpretation
12. Development of the AI-powered complaint assistance component
13. Final documentation and deployment

## Work Completed

- Inspected the original CFPB dataset and selected a suitable historical dataset.
- Processed the dataset in chunks to manage memory usage.
- Removed records with empty complaint narratives.
- Applied preliminary regex-based redaction to selected email addresses, phone numbers, SSN-like patterns, and long numeric sequences.
- Validated the cleaned dataset, including required columns, missing narratives, and date values.
- Conducted exploratory data analysis to understand product distribution, complaint issues, narrative lengths, and response patterns.
- Compared Product, Issue, and Sub-issue as potential classification targets.
- Selected Product as the primary classification target.
- Identified duplicate narratives and narratives associated with conflicting product labels.
- Removed conflicting-label groups and redundant duplicate narratives.
- Created the final modeling dataset containing complaint narratives and their corresponding product labels.
- Created train, validation and test datasets by splitting the modeling dataset with target label stratification so target proportion remains same across datasets.
- Trained the baseline model with TF-IDF vectorizer and Logistic Regression pipline and saved its results as reference

### Modeling Dataset Summary

| Metric | Value |
|---|---:|
| Original records | 439,860 |
| Records removed due to conflicting labels | 6,725 |
| Additional duplicate records removed | 59,976 |
| Final modeling records | 373,159 |
| Product categories | 9 |

## Technology Stack

- **Programming Language:** Python
- **Development Environment:** Visual Studio Code
- **Data Processing:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Natural Language Processing:** Scikit-learn NLP tools (planned)
- **Model Persistence:** Joblib (planned)
- **Version Control:** Git and GitHub

## Repository Structure

```text
complaint-intelligence/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── reports/
│   └── figures/
│
├── scripts/
│
├── src/
│
├── tests/
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Current Status

<ins>In Progress – Data Preparation Completed</ins>

The cleaned dataset, exploratory analysis, label analysis, duplicate handling, final modeling dataset preparation and creation of stratified training, validation, and test datasets have been completed.

The next stage is to create NLP feature extraction and baseline model development.

Model performance, optimization, and the AI-powered assistance component are yet to be implemented.

## Data Privacy Note

The project applies preliminary regex-based redaction to selected patterns of potentially sensitive information in complaint narratives.

However, regex-based redaction cannot guarantee the removal of all personally identifiable information (PII). Further privacy assessment and stronger protection mechanisms will be required before any real-world deployment.

The original and processed datasets are excluded from this repository.