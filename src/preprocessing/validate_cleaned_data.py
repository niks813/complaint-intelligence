import re
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "complaints_cleaned.csv"

CHUNK_SIZE = 20_000
# Expected retained rows for the selected historical CFPB export.
EXPECTED_ROWS = 439_860

REQUIRED_COLUMNS = {
    "Date received",
    "Product",
    "Consumer complaint narrative",
}

if not DATA_PATH.exists():
    raise FileNotFoundError("Cleaned dataset not found. Run the data preparation script first.")

total_rows = 0
empty_narratives = 0
invalid_dates = 0
earliest_date = None
latest_date = None
total_text_chars = 0
shortest_text = None
longest_text = 0
empty_counts = {}

redaction_tokens = {
    "[REDACTED_EMAIL]": 0,
    "[REDACTED_PHONE]": 0,
    "[REDACTED_SSN]": 0,
    "[REDACTED_NUMBER]": 0,
}

expected_columns = None

for chunk in pd.read_csv(
    DATA_PATH,
    chunksize=CHUNK_SIZE,
    dtype=str,
    keep_default_na=False,
):
    if expected_columns is None:
        expected_columns = chunk.columns.tolist()
        print("Number of columns:", len(expected_columns))

        missing_columns = REQUIRED_COLUMNS - set(expected_columns)
        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    total_rows += len(chunk)

    for column in chunk.columns:
        empty_counts[column] = (
            empty_counts.get(column, 0)
            + int(chunk[column].str.strip().eq("").sum())
        )

    text = chunk["Consumer complaint narrative"].str.strip()
    empty_narratives += int(text.eq("").sum())

    lengths = text.str.len()
    total_text_chars += int(lengths.sum())

    if not lengths.empty:
        chunk_min = int(lengths.min())
        shortest_text = (
            chunk_min if shortest_text is None
            else min(shortest_text, chunk_min)
        )
        longest_text = max(longest_text, int(lengths.max()))

    dates = pd.to_datetime(chunk["Date received"], errors="coerce")
    invalid_dates += int(dates.isna().sum())
    valid_dates = dates.dropna()

    if not valid_dates.empty:
        chunk_min_date = valid_dates.min()
        chunk_max_date = valid_dates.max()

        earliest_date = (
            chunk_min_date if earliest_date is None
            else min(earliest_date, chunk_min_date)
        )
        latest_date = (
            chunk_max_date if latest_date is None
            else max(latest_date, chunk_max_date)
        )

    for token in redaction_tokens:
        token_count = text.str.count(re.escape(token)).sum()
        redaction_tokens[token] += int(token_count)


print("\n=== Cleaned Dataset Validation ===")
print(f"Total rows: {total_rows:,}")
print(f"Empty narratives: {empty_narratives:,}")
print(f"Invalid dates: {invalid_dates:,}")
print(f"Earliest date: {earliest_date}")
print(f"Latest date: {latest_date}")
print(f"Shortest narrative length: {shortest_text}")
print(f"Longest narrative length: {longest_text}")

average_text_length = (
    total_text_chars / total_rows if total_rows > 0 else 0
)
print(f"Average narrative length: {average_text_length:.2f}")

print("\nEmpty values by column:")
for column, count in empty_counts.items():
    print(f"{column}: {count:,}")

print("\nRedaction tokens present:")
for token, count in redaction_tokens.items():
    print(f"{token}: {count:,}")

print(f"\nExpected row count: {EXPECTED_ROWS:,}")

row_count_matches = total_rows == EXPECTED_ROWS
print("Row count matches expected:", row_count_matches)

critical_errors = []

if not row_count_matches:
    critical_errors.append(f"Row count mismatch: expected {EXPECTED_ROWS:,}, got {total_rows:,}")

if empty_narratives > 0:
    critical_errors.append(f"Found {empty_narratives:,} empty narratives.")

if invalid_dates > 0:
    critical_errors.append(f"Found {invalid_dates:,} invalid dates.")

if critical_errors:
    raise ValueError("Critical validation errors found:\n" + "\n".join(critical_errors))
