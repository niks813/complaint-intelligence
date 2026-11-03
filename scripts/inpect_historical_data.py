import zipfile
from pathlib import Path
import pandas as pd

raw_dir = Path("data/raw")

matches = [
    path for path in raw_dir.glob("*.zip")
    if "2018" in path.name and "2021" in path.name
]

if len(matches) != 1:
    raise FileNotFoundError(
        "Expected exactly one historical ZIP containing "
        "'2018' and '2021' in its filename. "
        f"Found: {[p.name for p in matches]}"
    )

zip_path = matches[0]

with zipfile.ZipFile(zip_path) as archive:
    csv_files = [
        name for name in archive.namelist()
        if name.lower().endswith(".csv")
    ]

    print("ZIP file:", zip_path.name)
    print("CSV files inside ZIP:", csv_files)

    if not csv_files:
        raise ValueError("No CSV file found inside the ZIP.")

    with archive.open(csv_files[0]) as file:
        total_rows = 0
        narrative_rows = 0
        date_min = None
        date_max = None

        for chunk in pd.read_csv(
            file,
            chunksize=20_000,
            dtype=str,
            keep_default_na=False,
        ):
            total_rows += len(chunk)

            if "Consumer complaint narrative" not in chunk.columns:
                raise ValueError(
                    "Expected narrative column not found. "
                    f"Columns: {chunk.columns.tolist()}"
                )

            narratives = chunk["Consumer complaint narrative"]
            narrative_rows += int(
                narratives.str.strip().ne("").sum()
            )

            dates = pd.to_datetime(
                chunk["Date received"],
                errors="coerce",
            ).dropna()

            if not dates.empty:
                chunk_min = dates.min()
                chunk_max = dates.max()

                date_min = (
                    chunk_min if date_min is None
                    else min(date_min, chunk_min)
                )
                date_max = (
                    chunk_max if date_max is None
                    else max(date_max, chunk_max)
                )

print("\nHistorical dataset summary")
print(f"Total rows: {total_rows:,}")
print(f"Non-empty narratives: {narrative_rows:,}")
print(
    "Narrative coverage: "
    f"{narrative_rows / total_rows * 100:.2f}%"
    if total_rows else "Narrative coverage: unavailable"
)
print("Earliest complaint date:", date_min)
print("Latest complaint date:", date_max)
