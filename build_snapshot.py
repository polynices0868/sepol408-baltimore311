"""Build the course analysis inputs from the team's frozen source archive."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


RAW = "baltimore_A_311/data/baltimore311_2025_raw.csv"
CLEAN = "baltimore_A_311/output/baltimore311_2025_clean.csv"
MATCHED = "requests_reconstructed.csv"
TRACTS = "baltimore_tract_summary_2025_integrated/baltimore_tract_summary_2025_integrated.csv"
RAW_COLUMNS = ("ServiceRequestNum", "SRType", "CreatedDate", "CloseDate", "DueDate",
               "IsDeleted", "SRStatus", "Latitude", "Longitude")
PRESENCE_ONLY = {"Latitude", "Longitude", "latitude", "longitude", "neighborhood",
                 "outcome", "zip_code", "created_date", "closed_date", "due_date"}


def build(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(source) as original, ZipFile(destination, "w", ZIP_DEFLATED) as snapshot:
        for path, name in [(RAW, "raw.csv"), (CLEAN, "clean.csv"), (MATCHED, "matched.csv"), (TRACTS, "tracts.csv")]:
            with original.open(path) as stream:
                rows = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
                fields = RAW_COLUMNS if path == RAW else rows.fieldnames
                buffer = io.StringIO(newline="")
                writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                for row in rows:
                    writer.writerow({key: ("1" if row[key] else "") if key in PRESENCE_ONLY else row[key]
                                     for key in fields})
                snapshot.writestr(name, buffer.getvalue().encode("utf-8"))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data/snapshot.zip")
    args = parser.parse_args()
    print(build(args.source, args.output))
