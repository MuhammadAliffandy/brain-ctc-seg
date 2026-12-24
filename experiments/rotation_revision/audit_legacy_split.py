"""Check whether the legacy row split selects overlapping whole scan folders."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def audit(path, dataset="ct", fraction=.85, seed=42):
    if not 0 < fraction < 1:
        raise ValueError("Train fraction must lie strictly between zero and one")
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        column = "Patient_Folder" if "Patient_Folder" in (reader.fieldnames or []) else "Patient"
        if column not in (reader.fieldnames or []):
            raise ValueError("Report requires Patient or Patient_Folder")
        rows = list(reader)
    prefixes = {"ct": ("CT_",), "ctc": ("CTC_", "CTW_")}
    selected = [row for row in rows if row[column].startswith(prefixes[dataset])]
    size = round(fraction * len(selected))
    if not 0 < size < len(selected):
        raise ValueError("Too few rows to reproduce the legacy split")
    training = set(int(i) for i in np.random.RandomState(seed).choice(len(selected), size=size, replace=False))
    train_folders = {row[column] for i, row in enumerate(selected) if i in training}
    validation_folders = {row[column] for i, row in enumerate(selected) if i not in training}
    overlap = sorted(train_folders & validation_folders)
    return {"dataset": dataset, "rows": len(selected), "train_rows": size, "validation_rows": len(selected)-size,
        "train_folders": sorted(train_folders), "validation_folders": sorted(validation_folders),
        "overlapping_folders": overlap, "folder_disjoint": not overlap,
        "interpretation": "Legacy loaders consume every file in each selected unique folder, not only CSV slice rows. Overlap is a validation leakage risk for this code/report combination; historical checkpoint provenance remains unverified."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    parser.add_argument("--dataset", choices=["ct", "ctc"], required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = audit(args.report, args.dataset)
    print(json.dumps(result, indent=2))
    if args.output:
        with Path(args.output).open("x") as handle:
            json.dump(result, handle, indent=2)
    raise SystemExit(0 if result["folder_disjoint"] else 2)
