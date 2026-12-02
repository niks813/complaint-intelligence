from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "complaints_cleaned.csv"
FIGURES_PATH = PROJECT_ROOT / "reports" / "figures"

REQUIRED_COLUMNS = [
    "Date received",
    "Product",
    "Issue",
    "Sub-issue",
    "Company",
    "Consumer complaint narrative",
    "Company response to consumer",
    "Timely response?",
]

# Check that the input dataset exists.
if not DATA_PATH.is_file():
    raise FileNotFoundError(
        "Cleaned dataset not found. "
        "Run the data preparation script first."
    )

# Create the output directory for figures if it doesn't exist.
FIGURES_PATH.mkdir(parents=True, exist_ok=True)


df = pd.read_csv(
    DATA_PATH,
    dtype=str,
    keep_default_na=False,
)

# Check that the required columns exist.
missing_columns = [
    column for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Dataset is missing required columns: {missing_columns}")

# Convert date column to datetime format, coercing errors to NaT for invalid dates.
df["Date received"] = pd.to_datetime(df["Date received"], errors="coerce")

invalid_dates = df["Date received"].isna().sum()

if invalid_dates > 0:
    raise ValueError(
        f"Found {invalid_dates:,} invalid dates. "
        "Check the cleaned dataset before continuing."
    )

# Calculate the length of each complaint narrative and store it in a new column.
narrative = df["Consumer complaint narrative"].str.strip()

if narrative.eq("").any():
    raise ValueError(
        "Found empty complaint narratives. "
        "Validate the cleaned dataset before continuing."
    )

df["narrative_length"] = narrative.str.len()

print("=== Dataset Overview ===")

earliest_date = df["Date received"].min()
latest_date = df["Date received"].max()

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns):,}")
print(f"Date range: {earliest_date} to {latest_date}")
print(f"Unique products: {df['Product'].nunique():,}")
print(f"Unique issues: {df['Issue'].nunique():,}")
print(f"Unique sub-issues: {df['Sub-issue'].nunique():,}")
print(f"Unique companies: {df['Company'].nunique():,}")

print("\n=== Top Products ===")
print(df["Product"].value_counts().head(15).to_string())

print("\n=== Top Issues ===")
print(df["Issue"].value_counts().head(20).to_string())

print("\n=== Top Product-Issue Combinations ===")
print(
    df.groupby(["Product", "Issue"])
    .size()
    .sort_values(ascending=False)
    .head(20)
    .to_string()
)

print("\n=== Narrative Length Statistics ===")
print(df["narrative_length"].describe(
    percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
).to_string())

print("\n=== Company Response Distribution ===")
print(
    df["Company response to consumer"]
    .value_counts()
    .head(15)
    .to_string()
)

print("\n=== Timely Response Distribution ===")
print(df["Timely response?"].value_counts().to_string())

# Plot 1: Most frequent complaint products
df["Product"].value_counts().head(10).sort_values().plot(
    kind="barh",
    figsize=(10, 6),
)
plt.title("Top 10 Products by Complaint Narrative Count")
plt.xlabel("Number of complaints")
plt.ylabel("Product")
plt.tight_layout()
plt.savefig(FIGURES_PATH / "top_products.png", dpi=150)
plt.close()

# Plot 2: Most frequent complaint issues
df["Issue"].value_counts().head(15).sort_values().plot(
    kind="barh",
    figsize=(11, 7),
)

plt.title("Top 15 Issues by Complaint Narrative Count")
plt.xlabel("Number of complaints")
plt.ylabel("Issue")
plt.tight_layout()
plt.savefig(FIGURES_PATH / "top_issues.png", dpi=150)
plt.close()


# Plot 3: Most frequent complaint sub-issues
df["Sub-issue"].value_counts().head(15).sort_values().plot(
    kind="barh",
    figsize=(11, 7),
)

plt.title("Top 15 Sub-issues by Complaint Narrative Count")
plt.xlabel("Number of complaints")
plt.ylabel("Sub-issue")
plt.tight_layout()
plt.savefig(FIGURES_PATH / "top_sub_issues.png", dpi=150)
plt.close()

# Plot 4: Narrative length distribution, excluding extreme values
length_limit = df["narrative_length"].quantile(0.99)

df.loc[
    df["narrative_length"] <= length_limit,
    "narrative_length",
].plot(
    kind="hist",
    bins=50,
    figsize=(10, 6),
)

plt.title("Complaint Narrative Length Distribution (up to 99th percentile)")
plt.xlabel("Characters per narrative")
plt.ylabel("Number of complaints")
plt.tight_layout()
plt.savefig(FIGURES_PATH / "narrative_lengths.png", dpi=150)
plt.close()

# Plot 5: Complaint volume over time
monthly_counts = (
    df.set_index("Date received")
    .resample("MS")
    .size()
)

monthly_counts.plot(kind="line", marker="o", figsize=(11, 5))
plt.title("Monthly Complaint Narrative Volume")
plt.xlabel("Month")
plt.ylabel("Number of complaints")
plt.tight_layout()
plt.savefig(FIGURES_PATH / "monthly_complaints.png", dpi=150)
plt.close()

print(
    "\nEDA figures saved to:",
    FIGURES_PATH.relative_to(PROJECT_ROOT),
)
