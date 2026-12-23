"""Expand explicitly assigned patient splits and effective geometry into a slice manifest."""

import argparse
import csv
from pathlib import Path
import re


def build(patient_csv, root, slice_regex):
    root = Path(root).resolve()
    pattern = re.compile(slice_regex)
    required = {"subject_id", "patient_id", "dataset", "split", "spacing_x_mm", "spacing_y_mm", "spacing_z_mm", "geometry_source"}
    with Path(patient_csv).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Patient CSV needs columns: {sorted(required)}")
        patients = list(reader)
    records, seen, subject_splits = [], set(), {}
    for patient in patients:
        key = (patient["dataset"], patient["patient_id"])
        if key in seen or patient["split"] not in ["train", "validation", "test"]:
            raise ValueError("Duplicate scan or invalid split assignment")
        seen.add(key)
        subject = patient["subject_id"]
        if not subject or (subject in subject_splits and subject_splits[subject] != patient["split"]):
            raise ValueError("Missing subject identity or subject leakage across splits")
        subject_splits[subject] = patient["split"]
        folder = (root / patient["patient_id"]).resolve()
        if not folder.is_relative_to(root):
            raise ValueError("Patient folders must be inside the supplied data root")
        images = list(folder.glob("*_img.npy"))
        if not images:
            raise FileNotFoundError(f"No slices for {patient['patient_id']}")
        for image in images:
            match = pattern.search(image.name)
            if not match or "slice" not in match.groupdict():
                raise ValueError(f"Slice regex must supply a named 'slice' integer for {image.name}")
            mask = image.with_name(image.name[:-8] + "_mask.npy")
            if not mask.is_file():
                raise FileNotFoundError(mask)
            records.append({**{name: patient[name] for name in required}, "slice_index": int(match["slice"]),
                            "image_path": str(image.relative_to(root)), "mask_path": str(mask.relative_to(root))})
    if not records:
        raise ValueError("No explicit patient assignments supplied")
    return sorted(records, key=lambda row: (row["dataset"], row["patient_id"], row["slice_index"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patients", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--slice-regex", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = build(args.patients, args.data_root, args.slice_regex)
    fields = ["subject_id", "patient_id", "dataset", "split", "slice_index", "image_path", "mask_path",
              "spacing_x_mm", "spacing_y_mm", "spacing_z_mm", "geometry_source"]
    with Path(args.output).open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    print(f"Wrote {len(rows)} slice records; run audit before training")
