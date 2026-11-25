"""Download PhysioNet 2012 outcome files (Outcomes-a.txt, Outcomes-b.txt).

Source: PhysioNet/CinC Challenge 2012 v1.0.0 (open access, ODC-By license).
Usage:  python scripts/download_outcomes.py --data-root .
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import pandas as pd

BASE_URL = "https://physionet.org/files/challenge-2012/1.0.0/"
FILES = ["Outcomes-a.txt", "Outcomes-b.txt"]
EXPECTED_COLUMNS = ["RecordID", "SAPS-I", "SOFA", "Length_of_stay", "Survival", "In-hospital_death"]
EXPECTED_ROWS = 4000


def validate(path: Path) -> None:
    df = pd.read_csv(path)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"{path.name}: unexpected columns {list(df.columns)}")
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"{path.name}: expected {EXPECTED_ROWS} rows, got {len(df)}")
    if df["RecordID"].duplicated().any():
        raise ValueError(f"{path.name}: duplicate RecordIDs")
    if not set(df["In-hospital_death"].unique()) <= {0, 1}:
        raise ValueError(f"{path.name}: In-hospital_death not binary")
    print(f"  ok: {path.name}  rows={len(df)}  mortality={df['In-hospital_death'].mean():.3f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=".", help="directory containing set-a/ and set-b/")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args()
    root = Path(args.data_root)
    for name in FILES:
        dest = root / name
        if dest.exists() and not args.force:
            print(f"exists: {dest}")
        else:
            print(f"downloading {BASE_URL + name} -> {dest}")
            req = urllib.request.Request(BASE_URL + name, headers={"User-Agent": "icuwm-downloader"})
            with urllib.request.urlopen(req, timeout=60) as r:
                dest.write_bytes(r.read())
        validate(dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
