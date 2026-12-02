import zipfile
from pathlib import Path
from collections import defaultdict

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "CCDB_Export_2_May_2018_through_April_2021.zip"

CHUNK_SIZE = 20_000

DATE_COLUMN = "Date received"
NARRATIVE_COLUMN = "Consumer complaint narrative"


def inspect_monthly_data():
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(
            "Historical dataset not found. "
            "Place the CFPB ZIP archive in data/raw/."
        )

    monthly = defaultdict(lambda: [0, 0])

    with zipfile.ZipFile(ZIP_PATH) as archive:
        csv_files = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if not csv_files:
            raise ValueError("No CSV file found inside the ZIP archive.")

        with archive.open(csv_files[0]) as file:
            for chunk in pd.read_csv(
                file,
                chunksize=CHUNK_SIZE,
                dtype=str,
                keep_default_na=False,
            ):
                required_columns = {
                    DATE_COLUMN,
                    NARRATIVE_COLUMN,
                }

                missing_columns = required_columns - set(chunk.columns)

                if missing_columns:
                    raise ValueError(
                        f"Missing expected columns: "
                        f"{sorted(missing_columns)}"
                    )

                dates = pd.to_datetime(chunk[DATE_COLUMN], errors="coerce")

                narrative_present = chunk[NARRATIVE_COLUMN].str.strip().ne("")

                # Records with invalid dates are excluded from monthly aggregation.
                report = pd.DataFrame({
                    "month": dates.dt.to_period("M"),
                    "has_narrative": narrative_present,
                }).dropna(subset=["month"])

                grouped = report.groupby("month")[
                    "has_narrative"
                ].agg(
                    total="size",
                    narratives="sum",
                )

                for month, row in grouped.iterrows():
                    monthly[month][0] += int(row["total"])
                    monthly[month][1] += int(row["narratives"])

    print("Monthly complaint and narrative counts:")
    print("Month       Complaints   Narratives")

    for month in sorted(monthly):
        total, narratives = monthly[month]

        print(
            f"{month}   {total:>10,}   {narratives:>10,}"
        )

    print("\nOverall date range:")

    if monthly:
        print(min(monthly))
        print(max(monthly))
    else:
        print("No valid dates found.")


def main():
    inspect_monthly_data()


if __name__ == "__main__":
    main()