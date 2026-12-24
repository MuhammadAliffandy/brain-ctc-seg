"""Exploratory three-archive pilot. Does not produce full-cohort clinical results."""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import time
import zipfile

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .data import rotate_array
from .match_capacity import plain_parameters
from .metrics import confusion, segmentation
from .models import build_model
from .protocol import SharedLoss
from .run import seed_all, write_csv, write_json, package_versions, source_digest


ASSIGNMENTS = {"CT_.zip": "train", "CT_2.zip": "validation", "CT_3.zip": "pilot_holdout"}


def prepare(folder):
    scans, seen, inventory = {}, {}, []
    for name, split in ASSIGNMENTS.items():
        archive = Path(folder) / name
        samples, lookup = [], {}
        with zipfile.ZipFile(archive) as bundle:
            members = bundle.namelist()
            if len(members) != len(set(members)):
                raise ValueError(f"Duplicate ZIP member: {name}")
            for member in sorted(members):
                if member.startswith("__MACOSX/") or not member.endswith("_img.npy"):
                    continue
                match = re.fullmatch(r"(.+)_z(\d+)_img\.npy", PurePosixPath(member).name)
                if not match:
                    raise ValueError(f"Unverified slice filename: {member}")
                series, index = match[1], int(match[2])
                key = (str(PurePosixPath(member).parent), series, index)
                if key in lookup:
                    raise ValueError("Duplicate series/slice index")
                image = np.load(io.BytesIO(bundle.read(member)), allow_pickle=False)
                mask = np.load(io.BytesIO(bundle.read(member[:-8] + "_mask.npy")), allow_pickle=False)
                if image.ndim != 2 or image.shape != mask.shape or image.shape != (512, 512):
                    raise ValueError("Pilot requires verified native 512×512 image/mask pairs")
                if not np.isfinite(image).all() or not np.isfinite(mask).all() or not set(np.unique(mask)).issubset({0, 1, 255}):
                    raise ValueError("Invalid image or mask")
                digest = hashlib.sha256(image.astype(np.float32).tobytes()).hexdigest()
                if float(image.max()) > float(image.min()):
                    if digest in seen and seen[digest] != split:
                        raise ValueError("Identical nonconstant images across pilot splits; investigate overlap")
                    seen[digest] = split
                record = {"image": image, "mask": (mask > 0).astype(np.uint8), "key": key, "name": member}
                lookup[key] = len(samples)
                samples.append(record)
                inventory.append({"archive": name, "split": split, "member": member, "image_sha256": digest,
                    "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest()})
        if not samples:
            raise ValueError(f"Empty pilot archive: {name}")
        samples.sort(key=lambda s: s["key"])
        lookup = {s["key"]: i for i, s in enumerate(samples)}
        missing = sum((*s["key"][:2], s["key"][2] + d) not in lookup for s in samples for d in [-1, 1])
        scans[split] = (samples, lookup)
        print(json.dumps({"archive": name, "split": split, "slices": len(samples), "missing_neighbor_slots": missing}), flush=True)
    return scans, inventory


class PilotDataset(Dataset):
    def __init__(self, scan, training=False, rotation=False):
        self.samples, self.lookup = scan
        self.training, self.rotation, self.epoch = training, rotation, 0

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        current = self.samples[index]
        group, series, z = current["key"]
        image = np.stack([self.samples[self.lookup.get((group, series, z+d), index)]["image"] for d in [-1, 0, 1]], axis=-1).astype(np.float32)
        mask = current["mask"].copy()
        lo, hi = image.min(), image.max()
        image = (image-lo)/(hi-lo) if hi > lo else np.zeros_like(image)
        rng = np.random.default_rng(np.random.SeedSequence([42, self.epoch, index]))
        flip, rotate, angle = rng.random(), rng.random(), rng.uniform(-15, 15)
        if self.training and flip < .5:
            image, mask = image[:, ::-1].copy(), mask[:, ::-1].copy()
        if self.training and self.rotation and rotate < .5:
            image, mask = rotate_array(image, angle), rotate_array(mask, angle, nearest=True)
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), torch.from_numpy(mask.astype(np.int64))


def probability(model, image):
    return model(image.cuda()).softmax(1)[:, 1].float().cpu().numpy()


def evaluate(model, dataset, angles=None):
    model.eval()
    totals = dict.fromkeys(["tp", "fp", "fn", "tn"], 0)
    rotated = {}
    yy, xx = np.ogrid[:512, :512]
    disk = (yy-255.5)**2 + (xx-255.5)**2 <= 255**2
    with torch.no_grad():
        for i in range(len(dataset)):
            image, mask = dataset[i]
            target = mask.numpy().astype(bool)
            p = probability(model, image[None])[0]
            for key, value in confusion(p >= .5, target).items():
                totals[key] += value
            for angle in angles or []:
                array = image.numpy().transpose(1, 2, 0)
                pr = p if angle == 0 else probability(model, torch.from_numpy(rotate_array(array, angle).transpose(2, 0, 1).copy())[None])[0]
                gt = rotate_array(target.astype(np.uint8), angle, nearest=True).astype(bool)
                reference = rotate_array(p, angle)
                state = rotated.setdefault(angle, {"reference": dict.fromkeys(totals, 0), "ground_truth": dict.fromkeys(totals, 0), "absolute_sum": 0., "pixels": 0})
                for label, comparison in [("reference", reference >= .5), ("ground_truth", gt)]:
                    counts = confusion(pr >= .5, comparison, disk)
                    for key in counts:
                        state[label][key] += counts[key]
                state["absolute_sum"] += float(np.abs(pr[disk]-reference[disk]).sum())
                state["pixels"] += int(disk.sum())
    rotation_rows = [{"angle_deg": a, "consistency_dice_central_disk": segmentation(s["reference"])["dice"],
        "dice_vs_rotated_gt_central_disk": segmentation(s["ground_truth"])["dice"],
        "equivariance_mae_central_disk": s["absolute_sum"] / s["pixels"]} for a, s in rotated.items()]
    return {**segmentation(totals), **totals, "slices": len(dataset)}, rotation_rows


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    status = {"status": "RUNNING", "stage": "prepare", "scope": "exploratory_archive_holdout_not_full_NTUH_test"}
    write_json(output / "status.json", status)
    try:
        scans, inventory = prepare(args.data)
        seed_all(42)
        reference_arm = {"architecture": "se2", "slices": 3, "base_channels": args.base, "group_order": 8}
        reference = build_model(reference_arm)
        target = sum(p.numel() for p in reference.parameters() if p.requires_grad)
        del reference
        width = min(range(1, 512), key=lambda w: abs(plain_parameters(3, w)-target))
        ratio = max(target, plain_parameters(3, width)) / min(target, plain_parameters(3, width))
        if ratio > 1.20:
            raise ValueError("Pilot parameter ratio exceeds the declared 1.20 limit")
        plan = {"epochs": args.epochs, "seed": 42, "lr": .0001, "weight_decay": .0001, "microbatch": 2,
            "accumulation": 2, "shared_loss": "0.5*focal + 2*dice + 0.5*boundary", "class_weights": [1,10],
            "c8_base": args.base, "plain_width": width, "parameter_ratio": ratio, "rotation": {"degrees": [-15,15], "p": .5},
            "assignments": ASSIGNMENTS, "angles": [0,15,45,90,135,180], "grid": [512,512],
            "checkpoint_selection": "validation pooled IoU only", "threshold": .5,
            "missing_context": "repeat center when exact z-1 or z+1 absent; never join different filename series",
            "limitations": ["pilot-sized networks; not full-width manuscript models", "archive-level split; subject independence unverified",
                "incomplete/selected slices possible", "one holdout archive; no patient confidence intervals",
                "spacing unknown: physical volume and HD95 mm not computed", "no full-cohort lesion tracking claim"],
            "packages": package_versions(), "source_hashes": source_digest()}
        write_json(output / "pilot_plan.json", plan)
        write_json(output / "data_inventory.json", inventory)
        print(json.dumps(plan, indent=2), flush=True)
        results, rotation_results = [], []
        arms = [("plain_no_rot", False, False), ("plain_rot", False, True), ("c8_no_rot", True, False), ("c8_rot", True, True)]
        for name, equivariant, rotation in arms:
            status.update(stage=name)
            write_json(output / "status.json", status)
            seed_all(42)
            arm = reference_arm if equivariant else {"architecture": "plain_matched_unet", "slices": 3, "base_channels": width}
            model = build_model(arm).cuda()
            params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0001, weight_decay=.0001)
            criterion = SharedLoss("focal_dice_boundary", [1., 10.]).cuda()
            dataset = PilotDataset(scans["train"], training=True, rotation=rotation)
            best, history = -1., []
            for epoch in range(args.epochs):
                start = time.perf_counter()
                dataset.epoch = epoch
                loader = DataLoader(dataset, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(42+epoch), num_workers=0)
                model.train(); optimizer.zero_grad(set_to_none=True)
                accumulated, losses = 0, []
                for step, (image, mask) in enumerate(loader):
                    loss = criterion(model(image.cuda()), mask.cuda())
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite pilot training loss")
                    (loss * len(image)).backward()
                    accumulated += len(image); losses.append(float(loss.detach()))
                    if (step+1) % 2 == 0 or step+1 == len(loader):
                        for parameter in model.parameters():
                            if parameter.grad is not None:
                                parameter.grad.div_(accumulated)
                        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                            raise FloatingPointError("Nonfinite pilot training gradients")
                        optimizer.step(); optimizer.zero_grad(set_to_none=True); accumulated = 0
                validation, _ = evaluate(model, PilotDataset(scans["validation"]))
                row = {"arm": name, "epoch": epoch+1, "train_loss": float(np.mean(losses)), "validation_iou": validation["iou"], "seconds": time.perf_counter()-start}
                history.append(row)
                print(json.dumps(row), flush=True)
                if validation["iou"] > best:
                    best = validation["iou"]
                    torch.save({"model": model.state_dict(), "arm": arm, "epoch": epoch+1, "plan": plan}, output / f"{name}_best.pt")
                write_json(output / f"{name}_history.json", history)
            del model, optimizer, criterion
            torch.cuda.empty_cache()
            saved = torch.load(output / f"{name}_best.pt", map_location="cpu", weights_only=False)
            model = build_model(arm).cuda().eval()
            model.load_state_dict(saved["model"], strict=True)
            heldout, rotations = evaluate(model, PilotDataset(scans["pilot_holdout"]), plan["angles"])
            results.append({"arm": name, "scope": status["scope"], "parameters": params, "selected_epoch": saved["epoch"], **heldout})
            rotation_results.extend({"arm": name, **r} for r in rotations)
            write_csv(output / "pilot_results.csv", results)
            write_csv(output / "pilot_rotation_results.csv", rotation_results)
            write_json(output / "pilot_results.json", {"plan": plan, "results": results, "rotation_results": rotation_results})
            print("PILOT_RESULT " + json.dumps(results[-1]), flush=True)
            del model, saved
            torch.cuda.empty_cache()
        status.update(status="COMPLETED", stage="done")
    except BaseException as error:
        status.update(status="FAILED", error=str(error))
        raise
    finally:
        write_json(output / "status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--base", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.base < 1:
        parser.error("epochs and base must be positive")
    run(args)
