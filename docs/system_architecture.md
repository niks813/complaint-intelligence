# System Architecture

## 1. Overview

The Consumer Complaint Intelligence project is designed to transform unstructured consumer financial complaint narratives into structured classifications.
The current implementation consists of three independently trained machine learning classifiers:

- Product classification
- Issue classification
- Sub-issue classification

The system uses a shared data preparation workflow and separate model pipelines for each classification target. A common inference component loads the trained models and generates predictions for a complaint narrative.

The broader project aims to extend this classification system into a complaint resolution assistant. That functionality is planned and is not part of the current implementation.

## 2. High-Level Architecture

The current system follows an offline data preparation and model training workflow, followed by a local inference workflow.
```
flowchart TD
    A["CFPB Historical Complaint Dataset"] --> B["Data Preparation"]
    B --> C["Cleaned Complaint Dataset"]
    C --> D["Target-Specific Dataset Preparation"]
    D --> E["Duplicate and Conflicting Label Handling"]
    E --> F["Dataset Splitting"]
    F --> G["Model Training and Evaluation"]

    G --> H["Product Classifier"]
    G --> I["Issue Classifier"]
    G --> J["Sub-issue Classifier"]

    H --> K["Saved Model Pipelines"]
    I --> K
    J --> K

    K --> L["Model Loader"]
    M["Complaint Narrative"] --> N["ComplaintClassifier"]
    L --> N
    N --> O["Structured Predictions"]
```
The three classifiers operate independently. Each predicts its own target from the complaint narrative rather than using the prediction of another classifier as an input.

## 3. Data Preparation Layer

The data preparation layer converts the raw CFPB archive into datasets suitable for model development.

### Input

The source is the historical CFPB Consumer Complaint Database archive.

### Processing

The preparation workflow includes:

- Reading the source CSV from the ZIP archive in chunks.
- Retaining the required dataset columns.
- Filtering records without complaint narratives.
- Applying preliminary regex-based PII redaction to complaint narratives.
- Normalizing narrative whitespace.
- Saving the cleaned dataset.

The resulting cleaned dataset is used to prepare separate classification datasets for Product, Issue, and Sub-issue.

### Target-Specific Preparation

Each classification target has its own dataset preparation process.

- **Product:** Removes records belonging to normalized narratives with conflicting Product labels and removes duplicate normalized narratives.
- **Issue and Sub-issue:** Independently removes missing target labels, conflicting narrative-label groups, and duplicate normalized narratives.

For Issue and Sub-issue, categories with fewer than five examples are excluded before model splitting.
The original complaint narrative is retained as the model input. Normalized text is used for data integrity checks and duplicate handling.

See [Dataset Documentation](/docs/dataset.md) for the complete data preparation and validation workflow.

## 4. Model Training Layer

Each target has a separate training and evaluation workflow.

All three models use scikit-learn pipelines containing:

1. **TF-IDF Vectorizer:** Converts complaint narratives into numerical feature representations.
2. **LinearSVC:** Performs multiclass classification using the extracted text features.

The model configurations were selected through target-specific experiments and validation.

### Model Components

Each classifier is trained independently using its corresponding target-specific dataset.
The datasets are partitioned into training, validation, and test sets using stratified splitting. The test sets are reserved for final model evaluation.

### 5. Model Storage and Loading

The trained models are serialized as Joblib artifacts. See [Model card](/docs/model_card.md) for  the complete model information.

Each artifact contains a complete fitted scikit-learn pipeline, including its TF-IDF vectorizer and LinearSVC classifier.

The `src/inference/model_loader.py` module loads the three trained pipelines and caches them using lru_cache to avoid repeatedly loading the model artifacts.
The raw datasets, processed datasets, and trained model artifacts are excluded from public Git version control.

## 6. Inference Layer

The inference layer provides a common interface for generating predictions from complaint narratives.

### Main Components
```
src/inference/model_loader.py
```
- Loads the three trained model pipelines.
- Caches the loaded models for reuse.
```
src/inference/complaint_classifier.py
```
- Provides the ComplaintClassifier interface.
- Validates that the input is a non-empty string.
- Generates Product, Issue, and Sub-issue predictions.
- Returns the predicted category, runner-up category, and raw decision-score margin for each target.

### Inference Flow
```
flowchart TD
    A["Complaint Narrative"] --> B["Input Validation"]
    B --> C["ComplaintClassifier"]
    C --> D["Product Pipeline"]
    C --> E["Issue Pipeline"]
    C --> F["Sub-issue Pipeline"]

    D --> G["Product Prediction"]
    E --> H["Issue Prediction"]
    F --> I["Sub-issue Prediction"]

    G --> J["Structured Prediction Result"]
    H --> J
    I --> J
```
Each model processes the original complaint narrative independently through its fitted TF-IDF and LinearSVC pipeline.

### Prediction Information

For each classification target, the inference component provides:

- Predicted category.
- Runner-up category.
- Raw decision-score margin between the two highest-scoring classes.

The decision-score margin is a measure of separation between the leading class scores. It is not a calibrated probability and should not be interpreted as a guarantee of prediction correctness.

## 7. Planned System Extension

The long-term objective is to extend the classification system into an AI-powered consumer complaint resolution assistant.
The planned extension may use the structured classification results to support retrieval of relevant, authoritative consumer protection information.

A possible future workflow is:
```
flowchart TD
    A["Consumer Complaint Narrative"] --> B["Complaint Classification"]
    B --> C["Structured Complaint Information"]
    C --> D["Relevant Information Retrieval"]
    D --> E["Source-Grounded AI Response"]
    E --> F["Resolution Guidance for User"]
    F --> G["Human Verification Where Needed"]
```
Potential future components include:

- A retrieval system for relevant official consumer protection resources.
- A language model to explain retrieved information in accessible language.
- Source references so users can verify the information.
- An interface for submitting complaint narratives and viewing results.
- Additional safeguards against unsupported or misleading guidance.

This is a proposed extension, not a description of currently implemented functionality. Any future resolution guidance will need appropriate source verification and clear limitations.

## 8. Design Considerations

The architecture follows several design principles:

- **Separation of concerns:** Data preparation, model training, model loading, and inference are maintained as separate components.
- **Independent classifiers:** Each classification target has its own dataset, training process, and model pipeline.
- **Reproducibility:** Reusable scripts provide the source of truth for data preparation and model development.
- **Modularity:** The inference component provides a common interface without coupling callers to individual model-loading details.
- **Privacy awareness:** Preliminary PII redaction is applied during data preparation, with raw and processed datasets excluded from public version control.
- **Extensibility:** The inference layer provides a foundation for future API and resolution-assistant components.

The current architecture is a locally executable machine learning system. Additional service, retrieval, and user-interface layers will be introduced as the project develops.