# Dataset Documentation

## 1. Dataset Overview

This project uses historical consumer complaint data published by the Consumer Financial Protection Bureau (CFPB) to train three independent classification models:

- **Product:** Financial product associated with the complaint.
- **Issue:** Primary problem reported by the consumer.
- **Sub-issue:** More specific description of the reported problem.

Dataset source: [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)

### Source Dataset

| **Attribute** | **Value** |
| :--- | ---: |
| Source archive | CCDB_Export_2_May_2018_through_April_2021.zip |
| Data period | May 2018 – April 2021 |
| Original records | 1,041,632 |
| Records with non-empty narratives | 439,860 |
| Narrative coverage | 42.23% |
| Number of months | 36 |

Only records containing non-empty complaint narratives are retained for model development.

## 2. Data Preparation and Privacy

The initial preparation script is:
```
src/preprocessing/prepare_data.py
```
It reads the CFPB ZIP archive in chunks of 20,000 records and performs the following operations:

1. Retains 13 selected columns covering complaint details, classifications and company responses.
2. Removes records with empty complaint narratives.
3. Applies preliminary regex-based PII redaction.
4. Normalizes narrative whitespace.
5. Saves the cleaned dataset.

Complaint ID and ZIP code are excluded.

**Output:** `data/processed/complaints_cleaned.csv`

### Existing Narrative Masking

The source narratives already contain masking patterns. Inspection of the 439,860 cleaned narratives found:

| **Pattern** | **Narratives** | **Percentage** |
| :-- | --: | --: |
| Standalone sequences of two or more X characters | 353,705 | 80.41% |
| Masked date-like sequences | 208,649 | 47.44% |
| Repeated asterisk sequences | 2,736 | 0.62% |

These categories can overlap. Existing masking placeholders are preserved during preprocessing.

### Project-Level PII Redaction

The project applies selected regex patterns to identify and replace:

| **Pattern** | **Replacement token** |
| :-- | --- |
| Email-like strings | [REDACTED_EMAIL] |
| US phone-like strings | [REDACTED_PHONE] |
| US SSN-like strings | [REDACTED_SSN] |
| Long numeric sequences | [REDACTED_NUMBER] |

This is preliminary pattern-based redaction, not comprehensive anonymization. It may miss information such as names and addresses, and some patterns may match non-sensitive information. The resulting dataset is not guaranteed to be free of personally identifiable information.

## 3. Duplicate Handling and Target Preparation

Duplicate detection uses normalized narratives: lowercase text with repeated whitespace collapsed and leading/trailing whitespace removed.

The analysis found:

| **Metric** | **Result** |
| :-- | --: |
| Total records | 439,860 |
| Unique normalized narratives | 373,511 |
| Duplicate narrative groups | 27,013 |
| Records in duplicate groups | 93,362 |
| Conflicting Product-label groups | 352 |
| Records in conflicting groups | 6,725 |

Identical normalized narratives with conflicting Product labels are excluded during Product dataset preparation.

Three independent datasets are created:

- **Product:** `scripts/data_preparation/product/prepare_product_dataset.py`
- **Issue and Sub-issue:** `scripts/data_preparation/prepare_issue_sub_issue_datasets.py`

The original complaint narrative is preserved as model input. Normalized text is used only for duplicate and conflict detection.

Outputs:

- `data/processed/product/product_classification.csv`
- `data/processed/issue/issue_classification.csv`
- `data/processed/sub_issue/sub_issue_classification.csv`

## 4. Category Filtering and Dataset Splitting

Issue and Sub-issue categories with fewer than five records are excluded before splitting. Product does not use this minimum-category filter.

The resulting modeling datasets are:

- `data/processed/issue/issue_modeling.csv`
- `data/processed/sub_issue/sub_issue_modeling.csv`

All three targets use stratified 70:15:15 train, validation and test splits with random_state=42.

The splitting scripts also check split sizes, category representation, required values and normalized narrative overlap between partitions.

### Final Modeling Dataset Sizes

| **Target** | **Records** | **Categories** | **Training** |	**Validation** | **Test** |
| :-- | --- | --: | --- | --- | --- |
| Product | 373,159 | 9 | 261,211 | 55,974 | 55,974 |
| Issue | 372,880 |	77 | 261,016 | 55,932 |	55,932 |
| Sub-issue | 316,398 |	161 | 221,478 | 47,460 | 47,460 |

Each target has independent modeling data and train, validation and test partitions.

## 5. Reproducing the Workflow

Run the following commands from the project root after setting up the Python environment and placing the CFPB archive in `data/raw/`.

Step 1: Inspect the raw dataset
```
python scripts/data_validation/inspect_dataset_summary.py
python scripts/data_validation/inspect_monthly_data.py
python scripts/data_validation/validate_raw_dataset.py
python scripts/data_validation/check_placeholders.py
```
Step 2: Prepare and validate the cleaned dataset
```
python -m src.preprocessing.prepare_data
python -m src.preprocessing.validate_cleaned_data
```
Step 3: Prepare and split the Product dataset
```
python scripts/data_preparation/product/prepare_product_dataset.py
python scripts/data_preparation/product/split_product_dataset.py
```
Step 4: Prepare and split Issue and Sub-issue datasets
```
python scripts/data_preparation/prepare_issue_sub_issue_datasets.py
python scripts/data_preparation/split_issue_sub_issue_datasets.py
```
Step 5: Run duplicate inspection and EDA
```
python scripts/data_validation/check_duplicate_product_narratives.py
python scripts/eda/explore_dataset.py
```
The inspection and EDA scripts are diagnostic steps; they do not replace the preparation workflow.

## 8. Limitations and References

### Dataset Limitations

- The archive covers May 2018 through April 2021 and does not represent current complaint activity.
- Only 42.23% of source records contain non-empty narratives.
- Classification targets have different category distributions.
- Rare Issue and Sub-issue categories are excluded from modeling.
- Duplicate narratives and conflicting labels require explicit handling.
- Preliminary regex-based redaction cannot guarantee complete anonymization.
- Historical data and label distributions may limit generalization to future complaints.

The dataset is publicly available through the CFPB. Review applicable CFPB data-use terms and notices before redistributing the data or building services around it.

### References

- [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
- [CFPB Data and Research](https://www.consumerfinance.gov/data-research/)