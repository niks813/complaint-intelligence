# Dataset Documentation

## 1. Dataset Overview

This project uses historical consumer complaint data published by the Consumer Financial Protection Bureau (CFPB).

The dataset contains consumer complaints submitted to the CFPB, including complaint narratives and associated product and issue classifications. This project focuses on using the narratives to predict three classification targets:

- **Product:** The financial product associated with the complaint.
- **Issue:** The primary problem reported by the consumer.
- **Sub-issue:** A more specific description of the reported problem.

Dataset source: [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)

### Historical Dataset

| **Attribute** | **Value** |
| :--- | ---: |
| Source archive | CCDB_Export_2_May_2018_through_April_2021.zip |
| Data period | May 2018 – April 2021 |
| Original records | 1,041,632 |
| Records with non-empty narratives | 439,860 |
| Narrative coverage | 42.23% |
| Number of months | 36 |

The historical archive contains 1,041,632 complaint records, of which 439,860 have non-empty consumer complaint narratives.
Only records containing complaint narratives are retained during the initial data preparation stage.

## 2. Repository Data Organization

The project separates raw data, processed datasets, trained models, and generated reports.
```
data/
├── raw/
│   └── CCDB_Export_2_May_2018_through_April_2021.zip
└── processed/
    ├── complaints_cleaned.csv
    ├── product/
    │   ├── product_classification.csv
    │   └── split/
    │       ├── train.csv
    │       ├── validation.csv
    │       └── test.csv
    ├── issue/
    │   ├── issue_classification.csv
    │   ├── issue_modeling.csv
    │   └── split/
    └── sub_issue/
        ├── sub_issue_classification.csv
        ├── sub_issue_modeling.csv
        └── split/

reports/
└── figures/
```
Raw and processed datasets are excluded from version control. Generated reports and figures are maintained separately from the datasets and trained models.

## 3. Initial Data Preparation

The initial preprocessing script is:
```
src/preprocessing/prepare_data.py
```
It reads the historical CFPB ZIP archive in chunks of 20,000 records rather than loading the entire archive into memory.

The preparation process:

1. Reads the CSV file contained in the ZIP archive.
2. Retains 13 selected columns.
3. Removes records with empty complaint narratives.
4. Applies preliminary regex-based PII redaction to complaint narratives.
5. Normalizes narrative whitespace.
6. Writes the cleaned records to a processed CSV file.

The retained columns are:

- Date received
- Product
- Sub-product
- Issue
- Sub-issue
- Consumer complaint narrative
- Company
- State
- Tags
- Submitted via
- Date sent to company
- Company response to consumer
- Timely response?

Complaint ID and ZIP code are excluded.

**Output:** `data/processed/complaints_cleaned.csv`

### Pre-existing Masking in Complaint Narratives

The CFPB complaint narratives contain numerous masking patterns, including repeated X characters (e.g., XXXX, XX/XX/(year)) and asterisk sequences. An inspection of the 439,860 cleaned narratives found:

- 353,705 narratives containing standalone sequences of two or more X characters (80.41%).
- 208,649 narratives containing masked date-like sequences (47.44%).
- 2,736 narratives containing repeated asterisk sequences (0.62%).

These categories may overlap. The patterns indicate widespread pre-existing masking in the published dataset, but they do not establish the exact information removed or the completeness of the source-level privacy process.

Existing masking placeholders are preserved during project-level preprocessing rather than replaced with additional redaction tokens.

### Preliminary PII Redaction

The project applies selected regular-expression patterns to complaint narratives to identify and replace:

| **Pattern** | **Replacement token** |
| :-- | --- |
| Email-like strings | [REDACTED_EMAIL] |
| US phone-like strings | [REDACTED_PHONE] |
| US SSN-like strings | [REDACTED_SSN] |
| Long numeric sequences | [REDACTED_NUMBER] |

This is preliminary pattern-based redaction, not comprehensive anonymization. It may miss personal information such as names and addresses, and some patterns may match non-sensitive information.
The resulting dataset should not be considered guaranteed to be free of personally identifiable information.

## 4. Data Validation and Inspection

Several scripts inspect the raw and cleaned datasets before model preparation.

### Raw Dataset Inspection

| **Script** | **Purpose** |
| :-- | --- |
| scripts/data_validation/inspect_dataset_summary.py | Reports total records, narrative coverage, and date range. |
| scripts/data_validation/inspect_monthly_data.py | Reports monthly complaint counts and non-empty narrative counts. |
| scripts/data_validation/validate_raw_dataset.py | Checks raw record counts, narrative coverage, and selected PII patterns. |
| scripts/data_validation/check_placeholders.py | Inspects candidate missing-value and placeholder strings in selected columns. |

These scripts provide diagnostic information and do not modify the raw archive.

### Duplicate Narrative Inspection
```
scripts/data_validation/check_duplicate_product_narratives.py
```
This script examines duplicate complaint narratives using normalized text.

Normalization consists of lowercasing, collapsing repeated whitespace, and stripping leading and trailing whitespace.

The analysis found:

| **Metric** | **Result** |
| :-- | --: |
| Total records | 439,860 |
| Unique normalized narratives | 373,511 |
| Duplicate narrative groups | 27,013 |
| Records in duplicate groups | 93,362 |
| Conflicting Product-label groups | 352 |
| Records in conflicting groups | 6,725 |

Identical normalized narratives with different Product labels are treated as conflicting records during Product dataset preparation.

## 5. Exploratory Data Analysis
General dataset exploration is performed using:
```
scripts/eda/explore_dataset.py
```
The script reports dataset statistics and generates visualizations.

### Generated Figures

The general EDA script generates the following figures under `reports/figures/`:

| **Figure** | **Description** |
| :-- | :-- |
| top_products.png | Ten most frequent products |
| top_issues.png | Fifteen most frequent issues |
| top_sub_issues.png | Fifteen most frequent sub-issues |
| narrative_lengths.png | Narrative length distribution, excluding the top 1% longest narratives |
| monthly_complaints.png | Monthly volume of complaints with non-empty narratives |

The monthly EDA visualization counts records in the cleaned dataset. It therefore represents complaints with narratives, not all complaints in the raw archive.

## 6. Target-Specific Dataset Preparation
Three independent classification datasets are prepared from the cleaned dataset.

Each dataset uses:
- Consumer complaint narrative as the input text.
- One target column as the classification label.

### Product Dataset

Preparation script:
```
scripts/data_preparation/product/prepare_product_dataset.py
```
The script:
1. Selects complaint narratives and Product labels.
2. Checks for missing or blank narratives and labels.
3. Normalizes narratives for duplicate and conflict detection.
4. Removes all records belonging to narrative groups with conflicting Product labels.
5. Removes duplicate normalized narratives, retaining one record per narrative.
The original complaint narrative is retained as model input.

**Output:** `data/processed/product/product_classification.csv`

Product preparation does not apply the minimum-five-samples filtering used for Issue and Sub-issue.

### Issue and Sub-issue Datasets

Preparation script:
```
scripts/data_preparation/prepare_issue_sub_issue_datasets.py
```
Issue and Sub-issue are processed independently.

The script:
1. Selects complaint narratives and the corresponding target label.
2. Removes records with missing or blank target labels.
3. Normalizes narratives for duplicate and conflict detection.
4. Removes records belonging to narrative groups with conflicting target labels.
5. Removes duplicate normalized narratives, retaining one record per narrative.

Outputs:

- `data/processed/issue/issue_classification.csv`
- `data/processed/sub_issue/sub_issue_classification.csv`

### Duplicate and Conflict Handling

For all three classification tasks, normalized narratives are used to identify duplicate text and conflicting labels.
The original complaint narrative is preserved for model training.
This prevents identical normalized narratives from appearing multiple times in a target-specific dataset and reduces the risk of contradictory labels.

## 7. Rare-Category Filtering and Dataset Splitting

Splitting script:
```
scripts/data_preparation/split_issue_sub_issue_datasets.py
```
For Issue and Sub-issue, categories with fewer than five records are excluded before splitting.

The filtered modeling datasets are saved separately:

- `data/processed/issue/issue_modeling.csv`
- `data/processed/sub_issue/sub_issue_modeling.csv`

Product does not use this rare-category filtering step.

The Product split is performed using:
```
scripts/data_preparation/product/split_product_dataset.py
```
All three datasets use stratified train, validation, and test splits with a 70:15:15 ratio and random_state=42.

The splitting scripts also check:

- Non-empty splits.
- Required columns and non-empty values.
- Category representation across splits.
- Expected split sizes.
- No normalized narrative overlap between training, validation, and test sets.

### Final Modeling Dataset Sizes

The following table presents the final dataset sizes after target-specific filtering and before model training.

| **Target** | **Modeling records** | **Categories retained** | **Training records** |	**Validation records** | **Test records** |
| :-- | --- | --: | --- | --- | --- |
| Product | 373,159 | 9 | 261,211 | 55,974 | 55,974 |
| Issue | 372,880 |	77 | 261,016 | 55,932 |	55,932 |
| Sub-issue | 316,398 |	161 | 221,478 | 47,460 | 47,460 |

Each target is modeled independently, with its own dataset and train, validation, and test partitions.

## 8. Reproducing the Dataset Preparation Workflow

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
Step 5: Inspect Product narrative duplicates
```
python scripts/data_validation/check_duplicate_product_narratives.py
```
Step 6: Run general dataset EDA
```
python scripts/eda/explore_dataset.py
```

## 9. Data Storage and Version Control

The raw CFPB archive, cleaned dataset, target-specific datasets, split CSV files, and trained model artifacts are excluded from Git version control.
This avoids committing large datasets and generated artifacts to the public repository.
The repository contains the scripts and documentation required to reproduce the data preparation workflow, subject to availability of the source archive.

## 10. Data Limitations and Privacy Considerations

The dataset has several limitations:

- It represents a historical period from May 2018 through April 2021 and does not represent current complaint activity.
- Only 42.23% of the raw records contain non-empty complaint narratives.
- Product, Issue, and Sub-issue categories have different levels of representation.
- Duplicate narratives and conflicting labels require explicit handling.
- Rare Issue and Sub-issue categories are excluded from their respective modeling datasets.
- Regex-based PII redaction is limited and cannot guarantee complete anonymization.
- The dataset's historical nature and label distribution may limit generalization to future complaints.

The project uses the publicly available CFPB complaint data. Users should review the CFPB's applicable data-use terms and notices before redistributing the dataset or building services around it.

## 11. References

- [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
- [CFPB Data and Research](https://www.consumerfinance.gov/data-research/)