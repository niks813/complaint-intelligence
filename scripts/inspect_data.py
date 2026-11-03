import zipfile
from pathlib import Path
import pandas as pd

zip_path = next(Path("data/raw").glob("*.zip"))

monthly = {}

with zipfile.ZipFile(zip_path) as archive:
    csv_name = next(
        name for name in archive.namelist()
        if name.lower().endswith(".csv")
    )

    with archive.open(csv_name) as file:
        for chunk in pd.read_csv(
            file,
            chunksize=20_000,
            dtype=str,
            keep_default_na=False,
        ):
            dates = pd.to_datetime(
                chunk["Date received"],
                errors="coerce",
            )

            narrative_present = (
                chunk["Consumer complaint narrative"]
                .str.strip()
                .ne("")
            )

            report = pd.DataFrame({
                "month": dates.dt.to_period("M"),
                "has_narrative": narrative_present,
            }).dropna(subset=["month"])

            grouped = report.groupby("month")["has_narrative"].agg(
                total="size",
                narratives="sum",
            )

            for month, row in grouped.iterrows():
                if month not in monthly:
                    monthly[month] = [0, 0]

                monthly[month][0] += int(row["total"])
                monthly[month][1] += int(row["narratives"])

print("Monthly complaint and narrative counts:")
print("Month       Complaints   Narratives")

for month in sorted(monthly):
    total, narratives = monthly[month]
    print(f"{month}   {total:>10,}   {narratives:>10,}")

print("\nOverall date range:")
print(min(monthly) if monthly else "No valid dates")
print(max(monthly) if monthly else "No valid dates")