"""Explicit patient manifests and shared native-grid preprocessing."""

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .augmentation import a8_transform


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path, root, dataset):
    required = {"subject_id", "patient_id", "dataset", "split", "slice_index", "image_path", "mask_path",
                "spacing_x_mm", "spacing_y_mm", "spacing_z_mm", "geometry_source"}
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing manifest columns: {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)
    subject_splits, scan_splits, files = {}, {}, {}
    selected = []
    for row in rows:
        if not row["subject_id"] or not row["patient_id"] or row["split"] not in {"train", "validation", "test"}:
            raise ValueError("Each row needs subject_id, patient_id and an explicit train/validation/test split")
        for key, mapping in [(row["subject_id"], subject_splits), ((row["dataset"], row["patient_id"]), scan_splits)]:
            if key in mapping and mapping[key] != row["split"]:
                raise ValueError(f"Patient/subject leakage across splits: {key}")
            mapping[key] = row["split"]
        if row["dataset"] != dataset:
            continue
        item = dict(row)
        if not row["geometry_source"].strip():
            raise ValueError("geometry_source must identify the source of effective voxel spacing")
        item["slice_index"] = int(row["slice_index"])
        for name in ["image_path", "mask_path"]:
            value = Path(row[name])
            value = (Path(root) / value).resolve() if not value.is_absolute() else value.resolve()
            if not value.is_file():
                raise FileNotFoundError(value)
            if value in files:
                raise ValueError(f"Duplicate file reference: {value}")
            files[value] = (row["patient_id"], row["split"])
            item[name] = str(value)
        for name in ["spacing_x_mm", "spacing_y_mm", "spacing_z_mm"]:
            item[name] = float(row[name])
            if not np.isfinite(item[name]) or item[name] <= 0:
                raise ValueError(f"Invalid effective grid spacing for {row['patient_id']}")
        selected.append(item)
    if set(r["split"] for r in selected) != {"train", "validation", "test"}:
        raise ValueError("Selected dataset must have distinct train, validation and test scans")
    selected.sort(key=lambda r: (r["patient_id"], r["slice_index"]))
    return selected


def audit_data(rows):
    scans, shapes, inventory = {}, set(), []
    for row in rows:
        key = row["patient_id"]
        scans.setdefault(key, []).append(row)
        image = np.load(row["image_path"], allow_pickle=False)
        mask = np.load(row["mask_path"], allow_pickle=False)
        if image.ndim != 2 or image.shape != mask.shape or image.shape[0] != image.shape[1] or min(image.shape) < 32 or any(n % 16 for n in image.shape):
            raise ValueError(f"Expected matching square native 2D arrays, side >=32 and divisible by 16: {row['image_path']}")
        if not np.isfinite(image).all() or not np.isfinite(mask).all() or not set(np.unique(mask)).issubset({0, 1, 255}):
            raise ValueError(f"Nonfinite image or nonbinary annotation: {row['mask_path']}")
        shapes.add(image.shape)
        inventory.append({"patient_id": key, "slice_index": row["slice_index"],
                          "image_sha256": sha256(row["image_path"]), "mask_sha256": sha256(row["mask_path"])})
    if len(shapes) != 1:
        raise ValueError("This controlled pipeline requires a common native grid shape; no implicit resize is performed")
    for scan, records in scans.items():
        indices = [r["slice_index"] for r in records]
        if indices != list(range(indices[0], indices[0] + len(indices))):
            raise ValueError(f"Duplicate or missing slice indices: {scan}")
        spacing = {(r["spacing_x_mm"], r["spacing_y_mm"], r["spacing_z_mm"]) for r in records}
        if len(spacing) != 1 or len({r['subject_id'] for r in records}) != 1:
            raise ValueError(f"Inconsistent geometry or subject identity: {scan}")
    inventory_hash = hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
    return {"shape": list(next(iter(shapes))), "data_sha256": inventory_hash,
            "scans_by_split": {s: sorted(k for k, v in scans.items() if v[0]["split"] == s)
                               for s in ["train", "validation", "test"]}, "slice_count": len(rows)}


def rotate_array(array, angle, nearest=False):
    """Positive angles use OpenCV's counter-clockwise image convention."""
    if abs(angle / 90 - round(angle / 90)) < 1e-8:
        return np.rot90(array, int(round(angle / 90)), axes=(0, 1)).copy()
    height, width = array.shape[:2]
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1)
    result = cv2.warpAffine(array, matrix, (width, height),
                            flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return result[..., None] if array.ndim == 3 and result.ndim == 2 else result


class SliceDataset(Dataset):
    def __init__(self, rows, split, slices, seed, rotation_limit=0, rotation_p=0, flip_p=0, augmentation=None):
        self.scans = {}
        for row in rows:
            if row["split"] == split:
                self.scans.setdefault(row["patient_id"], []).append(row)
        self.samples = [(p, i) for p, records in self.scans.items() for i in range(len(records))]
        self.slices, self.seed, self.epoch = slices, seed, 0
        self.rotation_limit, self.rotation_p, self.flip_p = rotation_limit, rotation_p, flip_p
        self.augmentation, self.training = augmentation, split == "train"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        patient, center = self.samples[index]
        records = self.scans[patient]
        offsets = range(-(self.slices // 2), self.slices // 2 + 1)
        image = np.stack([np.load(records[min(max(center + d, 0), len(records) - 1)]["image_path"], allow_pickle=False)
                          for d in offsets], axis=-1).astype(np.float32)
        mask = (np.load(records[center]["mask_path"], allow_pickle=False) > 0).astype(np.int64)
        lo, hi = float(image.min()), float(image.max())
        image = (image - lo) / (hi - lo) if hi > lo else np.zeros_like(image)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        flip, rotate, angle = rng.random(), rng.random(), rng.uniform(-self.rotation_limit, self.rotation_limit)
        # The source-aligned profile uses the legacy order Rotate -> Flip -> Elastic -> CLAHE.
        if self.augmentation and rotate < self.rotation_p:
            image = rotate_array(image, angle)
            mask = rotate_array(mask.astype(np.uint8), angle, nearest=True).astype(np.int64)
        if flip < self.flip_p:
            image, mask = np.flip(image, axis=1).copy(), np.flip(mask, axis=1).copy()
        if not self.augmentation and rotate < self.rotation_p:
            image = rotate_array(image, angle)
            mask = rotate_array(mask.astype(np.uint8), angle, nearest=True).astype(np.int64)
        if self.augmentation:
            augmentation_seed = int(np.random.SeedSequence([self.seed, self.epoch if self.training else 0, index, 8008]).generate_state(1)[0])
            image, mask = a8_transform(image, mask, self.augmentation, self.training, augmentation_seed)
        return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))), torch.from_numpy(mask.copy()), patient, center
