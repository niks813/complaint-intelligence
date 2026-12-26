# Model Card

## 1. Model Overview and Intended Use

The Consumer Complaint Intelligence project uses three independent machine learning models to classify consumer complaint narratives.

- **Product:** Identifies the financial product associated with a complaint.
- **Issue:** Identifies the primary problem reported.
- **Sub-issue:** Predicts a more specific problem category.

All three models use TF-IDF text features and scikit-learn LinearSVC classifiers.

### Intended Uses

- Experimental classification of historical complaint narratives.
- Exploratory analysis of complaint categories.
- Preliminary categorization to support human review.
- Foundation for complaint-intelligence applications.

### Out-of-Scope Uses

The models must not be used to make financial, legal or regulatory decisions, determine complaint legitimacy, approve or reject claims, or replace qualified human review.

Predictions are model-generated suggestions, not verified facts or professional advice.

## 2. Training Data

The models use the historical CFPB Consumer Complaint Database, covering May 2018 through April 2021.
Complaint narratives are the input features, with Product, Issue and Sub-issue used as independent classification targets.

The final modeling datasets contain:

| **Target** | **Records** | **Classes** |
| :-- | --- | --: |
| Product | 373,159 | 9 |
| Issue | 372,880 | 77 |
| Sub-issue | 316,398 | 161 |

The datasets use stratified 70:15:15 train, validation and test splits, with random_state=42. Normalized narrative overlap between splits is checked during preparation.

See [Dataset Documentation](/docs/dataset.md) for source details, preprocessing, duplicate handling, filtering and reproducibility instructions.

## 3. Model Architecture and Configuration

Each classifier is an independent scikit-learn pipeline containing:

1. **TF-IDF Vectorizer:** Converts complaint narratives into numerical text features.
2. **LinearSVC:** Performs multiclass classification.

### Model Configurations

| **Parameter** | **Product** | **Issue** | **Sub-issue** |
| :-- | --- | --- | --- |
| N-gram range | (1,3) | (1,2) | (1,2) |
| min_df | 2 | 5 | 2 |
| max_df | 0.95 | 0.95 | 0.95 |
| max_features | None(unrestricted) | 300,000 | 300,000 |
| C | 1.0 | 0.5 | 1.0 |
| Class weighting | Balanced | None | None |
| Vocabulary size | 4,646,398 | 4,646,398 | 4,646,398 |
| Classes | 9 | 77 | 161 |

All three classifiers use LinearSVC. Configurations were selected through target-specific experiments and validation.

### Model Artifacts

| **Target** | **Saved pipeline** |
| :-- | --- |
| Product | models/product/final/trigram_tfidf_linearsvc_c1_weighted.joblib |
| Issue | models/issue/final/issue_linearsvc_300k_min_df5_c0.5.joblib |
| Sub-issue | models/sub_issue/final/sub_issue_linearsvc.joblib |

Each Joblib artifact contains the complete fitted TF-IDF and LinearSVC pipeline.

## 4. Evaluation Results

Each model was evaluated on its corresponding held-out test set using Accuracy, Macro-F1 and Weighted-F1.

### Test Set Performance

| **Metric** | **Product** | **Issue** | **Sub-issue** |
| :-- | --- | --- | --- |
| Test records | 55,974 | 55,932 | 47,460 |
| Accuracy | 86.66% | 64.32% | 55.04% |
| Macro-F1 | 80.83% | 32.92% | 29.88% |
| Weighted-F1 |	86.67% | 62.78% | 53.47% |

Macro-F1 gives equal weight to each class, making it useful for identifying uneven performance across imbalanced categories.

### Performance Interpretation

- **Product:** Strongest performance, with 86.66% accuracy and 80.83% Macro-F1 across nine classes.
- **Issue:** Accuracy is 64.32%, but Macro-F1 is 32.92%, indicating uneven performance across 77 classes.
- **Sub-issue:** Lowest performance, with 55.04% accuracy and 29.88% Macro-F1 across 161 classes.

Product classification performs substantially better than the finer-grained Issue and Sub-issue tasks. Their lower Macro-F1 scores highlight difficulty with less frequent categories.

## 5. Prediction and Human Review

The inference component loads the three pipelines and independently generates predictions for a complaint narrative.

For each target, it returns:

- Predicted category.
- Runner-up category.
- Raw decision-score margin between the two highest-scoring classes.

The margin measures the separation between the leading class scores. A smaller margin may indicate greater ambiguity between the leading predictions.

### Important Considerations

- LinearSVC decision scores are not calibrated probabilities.
- A larger margin does not guarantee a correct prediction.
- Margin thresholds require further validation before operational use.
- No finalized human-review policy has been established.

Predictions and margins must not be used alone for consequential decisions.

## 6. Limitations, Privacy and Responsible Use

### Data and Model Limitations

- The dataset covers May 2018 through April 2021 and may not represent current complaint patterns.
- Only 42.23% of source records contain non-empty narratives.
- Category distributions are imbalanced, and rare Issue and Sub-issue categories were excluded.
- TF-IDF features may not capture deeper semantic relationships or contextual differences.
- Performance varies substantially between classification targets, particularly for less frequent categories.
- Changes in complaint language, products and reporting practices may reduce future performance.
- Predictions do not establish the factual accuracy or legitimacy of a complaint.

### Privacy Limitations

The preprocessing pipeline applies preliminary regex-based redaction to selected patterns, including email addresses, US phone numbers, SSN-like strings and long numeric sequences.

This is not comprehensive anonymization. Names, addresses and other identifying information may remain, and false-positive matches are possible. The workflow does not guarantee protection against disclosure of personal information.

### Fairness and Responsible Use

The models learn from historical narratives and labels, so they may reproduce biases or inconsistencies in the source data.
Uneven category performance, underrepresented complaint types and ambiguous narratives can lead to incorrect predictions. Further evaluation across relevant categories and changing data distributions is necessary.

Human review is required before predictions are used in consequential workflows.

## 7. Reproducibility

The repository contains the scripts and documentation for dataset preparation, model training, evaluation and inference. Reproducing the models requires the source dataset and the appropriate software environment.

Raw datasets, processed datasets and trained model artifacts are excluded from public Git version control.

The three classifiers have been trained, evaluated and integrated into the inference application.

The project also includes an implemented LLM-based complaint assistance component supporting four handling contexts: Regulator, Financial Company, Consumer Support and Unspecified. Its structured responses are validated using Pydantic, and an initial qualitative evaluation has been conducted using 16 synthetic responses.