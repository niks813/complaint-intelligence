from pathlib import Path
import pandas as pd

# Training data path
PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "product" / "split" / "train.csv"

# Check if the training data file exists
if not TRAIN_PATH.exists():
    raise FileNotFoundError(
        "Product training dataset not found. "
        "Run the Product dataset preparation and splitting scripts first."
    )

# Load the training data
train_df = pd.read_csv(
    TRAIN_PATH,
    dtype=str,
    keep_default_na=False
    )

if train_df.empty:
    raise ValueError("The training dataset is empty.")

# Check required column in the training data
if "Product" not in train_df.columns:
    raise ValueError("The 'Product' column is missing from the training data. Please ensure the column exists.")

if train_df["Product"].str.strip().eq("").any():
    raise ValueError("The Product column contains empty labels.")

# Count the number of samples for each product
product_counts = train_df["Product"].value_counts()

print("Product counts in the training data:")
print(product_counts.to_string())

# Calculate the percentage of each product in the training data
product_percentages = (product_counts / len(train_df)) * 100

print("\nProduct percentages in the training data:")
print(product_percentages.to_string())

# Compare training support with baseline validation performance

validation_support = {
    "Checking or savings account": 3827,
    "Credit card or prepaid card": 6281,
    "Credit reporting, credit repair services, or other personal consumer reports": 23968,
    "Debt collection": 10829,
    "Money transfer, virtual currency, or money service": 1802,
    "Mortgage": 5115,
    "Payday loan, title loan, or personal loan": 1050,
    "Student loan": 1604,
    "Vehicle loan or lease": 1498,
}

baseline_recall = {
    "Checking or savings account": 0.83,
    "Credit card or prepaid card": 0.84,
    "Credit reporting, credit repair services, or other personal consumer reports": 0.91,
    "Debt collection": 0.83,
    "Money transfer, virtual currency, or money service": 0.72,
    "Mortgage": 0.92,
    "Payday loan, title loan, or personal loan": 0.43,
    "Student loan": 0.76,
    "Vehicle loan or lease": 0.63,
}

if set(product_counts.index) != set(validation_support):
    raise ValueError("Training classes and validation support classes do not match.")

if set(product_counts.index) != set(baseline_recall):
    raise ValueError("Training classes and baseline recall classes do not match.")

analysis_df = pd.DataFrame({
    "Training records": product_counts,
    "Training percentage": product_percentages,
    "Validation records": pd.Series(validation_support),
    "Baseline recall": pd.Series(baseline_recall),
})

analysis_df = analysis_df.sort_values("Training records", ascending=False)

print("\nClass imbalance vs baseline performance:")
print(analysis_df.to_string())

# Calculate balanced class weights for each product
total_samples = len(train_df)
number_of_classes = len(product_counts)

class_weights = total_samples / (number_of_classes * product_counts)

weight_df = pd.DataFrame({
    "Training records": product_counts,
    "Class weight": class_weights
})

weight_df = weight_df.sort_values("Training records", ascending=False)

print("\nClass weights for each product:")
print(weight_df.to_string())