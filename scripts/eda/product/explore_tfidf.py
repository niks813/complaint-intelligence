from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# File path
PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "product" / "split" / "train.csv"

# TF_IDF configuration
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
    dtype=np.float32
)

# Load the training data
if not TRAIN_PATH.exists():
    raise FileNotFoundError(
        "Product training dataset not found. "
        "Run the Product dataset preparation and splitting scripts first."
    )

train_df = pd.read_csv(
    TRAIN_PATH,
    dtype=str,
    keep_default_na=False
)

if train_df.empty:
    raise ValueError("The training dataset is empty.")

# Extract consumer complaint narratives from the training data
TEXT_COLUMN = "Consumer complaint narrative"

if TEXT_COLUMN not in train_df.columns:
    raise ValueError(f"Required column not found: {TEXT_COLUMN}")

X_train_text = train_df[TEXT_COLUMN]

empty_narratives = X_train_text.str.strip().eq("").sum()

if empty_narratives > 0:
    raise ValueError(f"Training data contains {empty_narratives} empty narratives.")

print("Training data shape:", train_df.shape)
print("Number of training narratives:", len(X_train_text))

# Fit the TF-IDF vectorizer on the training data
X_train_tfidf = vectorizer.fit_transform(X_train_text)

# Inspect results
print("\n=== TF-IDF Exploration ===")
print("Vocabulary size:", len(vectorizer.vocabulary_))
print("TF-IDF matrix shape:", X_train_tfidf.shape)
print("Matrix type:", type(X_train_tfidf))
print("Matrix data type:", X_train_tfidf.dtype)
print("Number of non-zero values:", X_train_tfidf.nnz)

print(
    "Matrix density:",
    round(X_train_tfidf.nnz / (X_train_tfidf.shape[0] * X_train_tfidf.shape[1]) * 100, 4), "%"
)

print(
    "Approximate matrix storage:",
    round(
        (
            X_train_tfidf.data.nbytes
            + X_train_tfidf.indices.nbytes
            + X_train_tfidf.indptr.nbytes
        ) / (1024 ** 2),
        2
    ),
    "MB"
)

# Document frequency of each feature
document_frequency = X_train_tfidf.getnnz(axis=0)

feature_names = vectorizer.get_feature_names_out()

# Vocabulary summary
print("\n=== Vocabulary Summary ===")
print("Total vocabulary features:", len(feature_names))

feature_analysis = pd.DataFrame({
    "feature": feature_names,
    "document_frequency": document_frequency,
    "idf": vectorizer.idf_
})

# Document frequency analysis
print("\n=== Document Frequency Analysis ===")
print(
    "Highest document frequency:",
    int(feature_analysis["document_frequency"].max()),
)
print(
    "Lowest document frequency:",
    int(feature_analysis["document_frequency"].min()),
)
print(
    "Mean document frequency:",
    round(feature_analysis["document_frequency"].mean(), 2),
)

# Identify features containing only digits and spaces
numeric_mask = feature_analysis["feature"].str.fullmatch(r"[\d ]+")

print("\nNumeric-only feature analysis:")
print("Numeric-only features:", numeric_mask.sum())
print("Percentage of vocabulary:", round(numeric_mask.mean() * 100, 2), "%")