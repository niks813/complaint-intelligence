import zipfile
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "CCDB_Export_2_May_2018_through_April_2021.zip"

CHUNK_SIZE = 20_000

NARRATIVE_COLUMN = "Consumer complaint narrative"
DATE_COLUMN = "Date received"


def inspect_historical_dataset():
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(
            "Historical dataset not found. "
            "Place the CFPB ZIP archive in data/raw/."
        )

    total_rows = 0
    narrative_rows = 0
    date_min = None
    date_max = None

    with zipfile.ZipFile(ZIP_PATH) as archive:
        csv_files = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        print("ZIP file:", ZIP_PATH.name)
        print("CSV files inside ZIP:", csv_files)

        if not csv_files:
            raise ValueError("No CSV file found inside the ZIP.")

        with archive.open(csv_files[0]) as file:
            for chunk in pd.read_csv(
                file,
                chunksize=CHUNK_SIZE,
                dtype=str,
                keep_default_na=False,
            ):
                required_columns = {
                    NARRATIVE_COLUMN,
                    DATE_COLUMN,
                }

                missing_columns = required_columns - set(chunk.columns)

                if missing_columns:
                    raise ValueError(
                        f"Missing expected columns: "
                        f"{sorted(missing_columns)}"
                    )

                total_rows += len(chunk)

                narratives = chunk[NARRATIVE_COLUMN]

                narrative_rows += int(narratives.str.strip().ne("").sum())

                dates = pd.to_datetime(chunk[DATE_COLUMN], errors="coerce").dropna()

                if not dates.empty:
                    chunk_min = dates.min()
                    chunk_max = dates.max()

                    date_min = (
                        chunk_min
                        if date_min is None
                        else min(date_min, chunk_min)
                    )

                    date_max = (
                        chunk_max
                        if date_max is None
                        else max(date_max, chunk_max)
                    )

    coverage = (
        narrative_rows / total_rows * 100
        if total_rows
        else 0
    )

    print("\nHistorical dataset summary")
    print(f"Total rows: {total_rows:,}")
    print(f"Non-empty narratives: {narrative_rows:,}")
    print(f"Narrative coverage: {coverage:.2f}%")
    print(
        "Earliest complaint date:",
        date_min.date() if date_min is not None else "Unavailable",
    )
    print(
        "Latest complaint date:",
        date_max.date() if date_max is not None else "Unavailable",
    )


def main():
    inspect_historical_dataset()


if __name__ == "__main__":
    main()