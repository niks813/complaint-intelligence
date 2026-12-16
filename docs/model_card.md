# Model Card

## 1. Model Overview

The Consumer Complaint Intelligence project uses three independent machine learning models to classify consumer complaint narratives.

Each model predicts a different target:

- **Product classifier:** Identifies the financial product associated with a complaint.
- **Issue classifier:** Identifies the primary issue described in a complaint.
- **Sub-issue classifier:** Identifies a more specific issue category.

All three models use TF-IDF text representations and Linear Support Vector Classification (LinearSVC).
The models are designed to convert unstructured complaint narratives into structured classifications that can support complaint analysis and potential human-assisted review.

## 2. Intended Use

### Intended Uses

The models are intended for:

- Experimental classification of historical consumer complaint narratives.
- Supporting exploratory analysis of complaint categories.
- Assisting human reviewers with preliminary complaint categorization.
- Serving as a foundation for future complaint-intelligence and resolution-support capabilities.

### Out-of-Scope Uses

The models should not be used to:

- Make financial, legal, or regulatory decisions.
- Determine whether a consumer complaint is valid or justified.
- Automatically approve or reject financial claims.
- Make decisions about consumers or financial institutions.
- Provide financial or legal advice.
- Replace qualified human review.

Predictions should be treated as model-generated suggestions rather than verified facts.

## 3. Training Data

The models use the historical CFPB Consumer Complaint Database.
Complaint narratives are used as input features, with Product, Issue, and Sub-issue serving as three independent classification targets.

For details about the dataset source, preparation, validation, filtering, and train-validation-test splits, see [Dataset Documentation](/docs/dataset.md).

## 4. Model Architecture and Configuration

All three classifiers use a scikit-learn pipeline consisting of:

1. TF-IDF vectorization to transform complaint narratives into numerical text features.
2. LinearSVC to perform multiclass classification.

Each target is trained independently.

### Product Classifier

| **Parameter** | **Configuration** |
| :-- | --- |
| Algorithm | LinearSVC |
| Text representation |	TF-IDF |
| N-gram range | (1, 3) |
| Minimum document frequency | 2 |
| Maximum document frequency | 0.95 |
| Regularization parameter (C) | 1.0 |
| Class weighting |	Balanced |
| Number of classes | 9 |
| Vocabulary size |	4,646,398 |
| Model artifact | models/product/final/trigram_tfidf_linearsvc_c1_weighted.joblib |

### Issue Classifier

| **Parameter** | **Configuration** |
| :-- | --- |
| Algorithm | LinearSVC |
| Text representation |	TF-IDF |
| N-gram range | (1, 2) |
| Minimum document frequency | 5 |
| Maximum features | 300,000 |
| Maximum document frequency | 0.95 |
| Regularization parameter (C) | 0.5 |
| Class weighting |	Unweighted |
| Number of classes | 77 |
| Model artifact | models/issue/final/issue_linearsvc_300k_min_df5_c0.5.joblib |

### Sub-issue Classifier

| **Parameter** | **Configuration** |
| :-- | --- |
| Algorithm | LinearSVC |
| Text representation |	TF-IDF |
| N-gram range | (1, 2) |
| Minimum document frequency | 2 |
| Maximum features | 300,000 |
| Maximum document frequency | 0.95 |
| Regularization parameter (C) | 1.0 |
| Class weighting |	Unweighted |
| Number of classes | 161 |
| Model artifact | models/sub_issue/final/sub_issue_linearsvc.joblib |

## 5. Evaluation

Each model was evaluated on its corresponding held-out test set.

The evaluation uses:

- Accuracy
- Macro-F1 score
- Weighted-F1 score

Macro-F1 is particularly important because it gives equal weight to each class, helping reveal performance on less frequent categories.

### Test Set Performance

| **Metric** | **Product** | **Issue** | **Sub-issue** |
| :-- | --- | --- | --- |
| Test records | 55,974 | 55,932 | 47,460 |
| Classes |	9 |	77 | 161 |
| Accuracy | 86.66% | 64.32% | 55.04% |
| Macro-F1 | 80.83% | 32.92% | 29.88% |
| Weighted-F1 |	86.67% | 62.78% | 53.47% |

### Performance Interpretation
#### Product classifier

The Product classifier achieves the strongest overall performance. Its accuracy and Macro-F1 indicate that it can distinguish the nine product categories relatively effectively.

#### Issue classifier

The Issue classifier achieves 64.32% accuracy but has a considerably lower Macro-F1 of 32.92%. This indicates uneven performance across its 77 categories, particularly among less frequent classes.

#### Sub-issue classifier

The Sub-issue classifier has the lowest performance, with 55.04% accuracy and 29.88% Macro-F1 across 161 categories. The large number of classes and differences in category representation make this a more challenging classification task.

The results show that Product classification is substantially more reliable than the finer-grained Issue and Sub-issue classifications.

### 6. Prediction and Human Review
The inference component loads the three trained pipelines and generates independent predictions for a complaint narrative.

The prediction interface returns:

- Predicted category.
- Runner-up category.
- Raw decision-score margin.

The decision-score margin is calculated as the difference between the highest and second-highest class decision scores.
A smaller margin can indicate greater ambiguity between the two leading predictions.

### Important Considerations

- LinearSVC decision scores are not calibrated probabilities.
- A larger decision-score margin does not guarantee a correct prediction.
- Margin thresholds require further validation before operational use.
- Human-review analysis is preliminary and should not be treated as a finalized review policy.

The models should not automatically make consequential decisions based solely on their predictions or decision-score margins.

## 7. Limitations

Dataset Limitations

- The dataset covers May 2018 through April 2021 and is historical.
- Only 42.23% of the raw complaint records contain narratives.
- Category distributions are imbalanced.
- Some rare Issue and Sub-issue categories were excluded from modeling.
- Historical category distributions may not represent future complaint patterns.
Model Limitations
- The models rely on TF-IDF features and may not capture deeper semantic relationships.
- Similar narratives may describe different issues depending on context.
- Performance varies substantially between classification targets.
- Issue and Sub-issue models have relatively low Macro-F1 scores.
- The models may perform poorly on categories with limited training examples.
- Changes in complaint language, financial products, and reporting practices may reduce performance over time.
- Predictions do not establish the factual accuracy or legitimacy of a complaint.

### Privacy Limitations

The preprocessing pipeline uses regular-expression-based redaction for selected patterns, including email addresses, US phone numbers, SSN-like strings, and long numeric sequences.
This is preliminary redaction, not comprehensive anonymization. It may fail to detect names, addresses, or other identifying information.
The models and associated workflows should not be assumed to guarantee protection against disclosure of personal information.

## 8. Fairness and Responsible Use

The models learn patterns from historical complaint narratives and their associated labels. Consequently, they may reproduce biases or inconsistencies present in the source data.

Potential concerns include:

- Uneven classification performance across categories.
- Underrepresentation of certain complaint types.
- Historical changes in product terminology and reporting practices.
- Incorrect predictions caused by ambiguous or incomplete narratives.

Predictions should be reviewed by a human before being used in any consequential workflow.
Further evaluation is needed to understand performance across relevant groups, categories, and changing data distributions.

## 9. Reproducibility and Artifacts

The project maintains separate training, experimentation, evaluation, and inference components.

The trained models are stored as serialized scikit-learn pipelines:
```
models/
├── product/
│   └── final/
│       └── trigram_tfidf_linearsvc_c1_weighted.joblib
├── issue/
│   └── final/
│       └── issue_linearsvc_300k_min_df5_c0.5.joblib
└── sub_issue/
    └── final/
        └── sub_issue_linearsvc.joblib
```
The inference implementation is located under `src/inference/`.

The raw dataset, processed datasets, and trained model artifacts are excluded from public Git version control. The repository contains the code and documentation needed to reproduce the workflow, subject to access to the source dataset and the required software environment.

## 10. Development Status

The three classification models have been trained and evaluated, and an inference interface has been implemented and tested.

An LLM-based complaint assistance component has also been developed, supporting four handling contexts: Regulator, Financial Company, Consumer Support, and Unspecified. Its structured responses are validated using Pydantic, and an initial qualitative evaluation has been conducted using synthetic complaint scenarios.

The broader Consumer Complaint Intelligence and Resolution Assistant remains under development.

Future work may include:

- Improving factual consistency and context-specific LLM guidance.
- Developing a source-grounded complaint resolution assistant.
- Evaluating the complete system before considering deployment.

The classification models and LLM assistance component are research and portfolio prototypes, not production-validated financial decision systems. The LLM evaluation is preliminary and does not establish real-world reliability or safety.