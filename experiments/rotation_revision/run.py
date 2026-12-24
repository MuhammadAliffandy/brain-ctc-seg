"""DGX entry point: audit, preflight, train and evaluate controlled runs."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import SliceDataset, audit_data, read_manifest, rotate_array, sha256
from .metrics import bootstrap_summary, confusion, scan_metrics, segmentation, summarize
from .models import build_model
from .protocol import SharedLoss, read_plan


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def write_csv(path, records):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def package_versions():
    versions = {}
    for name in ["torch", "numpy", "scipy", "opencv-python", "opencv-python-headless", "escnn", "albumentations"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def source_digest():
    return {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def context(args):
    plan = read_plan(args.plan)
    rows = read_manifest(args.manifest, args.data_root, args.dataset)
    proxies = any(r.get("identity_level") == "acquisition_proxy_not_patient" for r in rows)
    if proxies and plan.get("result_scope") != "provisional_scan_disjoint":
        raise ValueError("Acquisition proxies require explicit provisional scan-disjoint result scope")
    if plan.get("result_scope") == "provisional_scan_disjoint" and any(r.get("result_scope") != "provisional_scan_disjoint" for r in rows):
        raise ValueError("Provisional run requires an explicitly scoped manifest")
    audit = audit_data(rows)
    signatures = {"plan_sha256": sha256(args.plan), "manifest_sha256": sha256(args.manifest),
                  "data_sha256": audit["data_sha256"], "source_sha256": source_digest()}
    return plan, rows, audit, signatures


def ensure_device(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no implicit CPU fallback")
    return device


def dataset_for(plan, arm, rows, split, seed):
    train = split == "train"
    return SliceDataset(rows, split, arm["slices"], seed,
                        rotation_limit=plan["rotation_limit_deg"] if arm["rotation"] else 0,
                        rotation_p=plan["rotation_p"] if train and arm["rotation"] else 0,
                        flip_p=plan["flip_p"] if train else 0,
                        augmentation=plan.get("augmentation") if plan["preprocessing"] == "a8_clahe_controlled_v1" else None)


def predict(model, images, device, amp):
    with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
        logits = model(images.to(device))
    return logits.float().softmax(1)[:, 1]


def validate(model, loader, device, plan):
    model.eval()
    counts = dict.fromkeys(["tp", "fp", "fn", "tn"], 0)
    with torch.no_grad():
        for images, target, _, _ in loader:
            probability = predict(model, images, device, plan["amp"]).cpu().numpy()
            result = confusion(probability >= plan["threshold"], target.numpy())
            counts = {key: counts[key] + result[key] for key in counts}
    return segmentation(counts)


def train(args):
    plan, rows, audit, signatures = context(args)
    if args.seed not in plan["seeds"]:
        raise ValueError("Training seed must be registered in the plan")
    arm = plan["arms"][args.arm]
    capacity = plan.get("capacity_match")
    if not capacity:
        raise ValueError("Run match_capacity first to produce a measured parameter-matched plan")
    if any(plan["arms"][name]["base_channels"] != capacity["plain_width"] for name in ["plain_no_rot", "plain_rot"]):
        raise ValueError("Plain model width changed after capacity matching")
    output = Path(args.output) / args.dataset / args.arm / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    last_path, best_path = output / "last.pt", output / "best.pt"
    if not args.resume and any(output.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {output}; use --resume for the identical run")
    if args.resume and (not last_path.exists() or not best_path.exists()):
        raise FileNotFoundError("Resume needs both last.pt and best.pt")
    seed_all(args.seed)
    device = ensure_device(args.device)
    model = build_model(arm).to(device)
    model.activation_checkpointing = plan.get("activation_checkpointing", False)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if args.arm in ["ct_se2_rot", "ct_se2_no_rot", "plain_rot", "plain_no_rot"]:
        reference = capacity["reference_parameters"]
        if max(params, reference) / min(params, reference) > 1 + capacity["tolerance"]:
            raise ValueError("Measured model capacity does not satisfy the recorded matching tolerance")
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=plan["scheduler_factor"],
                                                        patience=plan["scheduler_patience"], min_lr=plan["min_lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=plan["amp"] and device.type == "cuda")
    criterion = SharedLoss(arm["loss"], plan["class_weights"]).to(device)
    identity = {**signatures, "arm_name": args.arm, "seed": args.seed, "dataset": args.dataset}
    start, best_iou = 0, -1.0
    if args.resume:
        saved = torch.load(last_path, map_location=device, weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("Resume refused: plan, source, data, manifest, arm or seed changed")
        model.eval()
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start, best_iou = saved["epoch"], saved["best_iou"]
        torch.set_rng_state(saved["torch_rng"].cpu())
        np.random.set_state(saved["numpy_rng"])
        random.setstate(saved["python_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([r.cpu() for r in saved["cuda_rng"]])
    training = dataset_for(plan, arm, rows, "train", args.seed)
    validation = dataset_for(plan, arm, rows, "validation", args.seed)
    val_loader = DataLoader(validation, batch_size=plan["batch_size"], shuffle=False, num_workers=plan["workers"])
    packages = package_versions()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    if args.resume:
        previous = json.loads((output / "run.json").read_text())
        if previous["packages"] != packages:
            raise ValueError("Python package versions changed since the original run")
    else:
        write_json(output / "run.json", {"identity": identity, "plan": plan, "arm": arm, "audit": audit,
            "packages": packages, "git_commit": commit, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "optimizer_updates_per_epoch": int(np.ceil(len(training) / plan["batch_size"] / plan["accumulation"]))})
    for epoch in range(start, plan["epochs"]):
        begin = time.perf_counter()
        training.epoch = epoch
        generator = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(training, batch_size=plan["batch_size"], shuffle=True, generator=generator,
                            num_workers=plan["workers"], pin_memory=device.type == "cuda")
        print(f"Epoch {epoch+1}/{plan['epochs']}: {len(loader)} training batches", flush=True)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss, sample_count, window_samples, updates = 0.0, 0, 0, 0
        for step, (images, target, _, _) in enumerate(loader):
            images, target = images.to(device), target.to(device)
            with torch.autocast(device_type=device.type, enabled=plan["amp"] and device.type == "cuda"):
                loss = criterion(model(images), target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch+1}, step {step}")
            count = len(images)
            scaler.scale(loss * count).backward()
            total_loss += float(loss.detach()) * count
            sample_count += count
            window_samples += count
            if (step + 1) % plan["accumulation"] == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(window_samples)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                window_samples, updates = 0, updates + 1
            if step == 0 or (step + 1) % 20 == 0 or step + 1 == len(loader):
                print(json.dumps({"epoch": epoch+1, "batch": step+1, "batches": len(loader),
                    "train_loss_so_far": total_loss / sample_count, "optimizer_updates": updates}), flush=True)
        score = validate(model, val_loader, device, plan)
        scheduler.step(score["iou"])
        state = {"identity": identity, "arm": arm, "model": model.state_dict(), "epoch": epoch+1,
                 "validation": score, "best_iou": max(best_iou, score["iou"])}
        if score["iou"] > best_iou:
            best_iou = score["iou"]
            torch.save(state, best_path.with_suffix(".tmp"))
            os.replace(best_path.with_suffix(".tmp"), best_path)
        state.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                     torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [])
        torch.save(state, last_path.with_suffix(".tmp"))
        os.replace(last_path.with_suffix(".tmp"), last_path)
        record = {"epoch": epoch+1, "train_loss": total_loss / sample_count, "validation": score,
                  "seconds": time.perf_counter() - begin, "optimizer_windows": updates,
                  "lr": optimizer.param_groups[0]["lr"]}
        with (output / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    print(f"Best validation IoU: {best_iou:.6f}; checkpoint: {best_path}", flush=True)


def evaluate(args):
    plan, rows, audit, signatures = context(args)
    arm = plan["arms"][args.arm]
    run_dir = Path(args.output) / args.dataset / args.arm / f"seed_{args.seed}"
    checkpoint_path = run_dir / "best.pt"
    output = run_dir / f"evaluation_{args.split}"
    if output.exists():
        raise FileExistsError(f"Evaluation output exists: {output}. Use a new run directory; results are not overwritten.")
    device = ensure_device(args.device)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    identity = {**signatures, "arm_name": args.arm, "seed": args.seed, "dataset": args.dataset}
    if saved["identity"] != identity:
        raise ValueError("Evaluation refused: checkpoint provenance differs from plan/data/source/manifest")
    if json.loads((run_dir / "run.json").read_text())["packages"] != package_versions():
        raise ValueError("Evaluation refused: Python package versions changed since training")
    seed_all(args.seed)
    model = build_model(arm).to(device).eval()
    model.activation_checkpointing = plan.get("activation_checkpointing", False)
    model.load_state_dict(saved["model"], strict=True)
    dataset = dataset_for(plan, arm, rows, args.split, args.seed)
    clean, rotated = {}, {}
    h, w = audit["shape"]
    yy, xx = np.ogrid[:h, :w]
    disk = (yy - (h-1)/2) ** 2 + (xx - (w-1)/2) ** 2 <= (min(h, w)/2 - 1) ** 2
    if args.save_predictions:
        output.mkdir(parents=True)
    with torch.no_grad():
        for index in range(len(dataset)):
            images, target_tensor, patient, center = dataset[index]
            tensor = images.unsqueeze(0)
            probability = predict(model, tensor, device, plan["amp"])[0].cpu().numpy()
            target = target_tensor.numpy().astype(bool)
            prediction = probability >= plan["threshold"]
            clean.setdefault(patient, {"pred": [], "target": []})
            clean[patient]["pred"].append(prediction)
            clean[patient]["target"].append(target)
            image_np = images.numpy().transpose(1, 2, 0)
            for angle in plan["evaluation_angles"]:
                if angle == 0:
                    p_rot, gt_rot = probability, target
                else:
                    image_rot = rotate_array(image_np, angle)
                    gt_rot = rotate_array(target.astype(np.uint8), angle, nearest=True).astype(bool)
                    rotated_tensor = torch.from_numpy(image_rot.transpose(2, 0, 1).copy()).unsqueeze(0)
                    p_rot = predict(model, rotated_tensor, device, plan["amp"])[0].cpu().numpy()
                expected = rotate_array(probability, angle)
                valid = disk & (rotate_array(np.ones_like(target, dtype=np.uint8), angle, nearest=True) > 0)
                diff, ref = p_rot[valid] - expected[valid], expected[valid]
                result = rotated.setdefault((patient, angle), {**dict.fromkeys(["tp", "fp", "fn", "tn"], 0),
                    "absolute_error_sum": 0.0, "squared_error_sum": 0.0, "reference_squared_sum": 0.0, "valid_pixels": 0})
                for key, count in confusion(p_rot >= plan["threshold"], gt_rot, valid).items():
                    result[key] += count
                result["absolute_error_sum"] += float(np.abs(diff).sum())
                result["squared_error_sum"] += float(np.square(diff).sum())
                result["reference_squared_sum"] += float(np.square(ref).sum())
                result["valid_pixels"] += int(valid.sum())
            print(f"Evaluated {patient}: slice {center+1}", flush=True)
    records = []
    for patient, volumes in clean.items():
        source = dataset.scans[patient][0]
        prediction, target = np.stack(volumes["pred"]), np.stack(volumes["target"])
        record = {"patient_id": patient, "subject_id": source["subject_id"],
            **{k: source[k] for k in ["spacing_x_mm", "spacing_y_mm", "spacing_z_mm", "geometry_source"]}, **scan_metrics(prediction, target,
            [source[k] for k in ["spacing_x_mm", "spacing_y_mm", "spacing_z_mm"]], plan["lesion_iou_threshold"], plan["connectivity"])}
        records.append(record)
        if args.save_predictions:
            # Hash patient identifiers for filesystem-safe filenames; mapping remains in patient_metrics.csv.
            token = hashlib.sha256(patient.encode()).hexdigest()[:16]
            np.savez_compressed(output / f"prediction_{token}.npz", prediction=prediction, target=target)
    rotation_rows = []
    for (patient, angle), values in rotated.items():
        rotation_rows.append({"patient_id": patient, "angle_deg": angle, **segmentation(values), **values,
            "equivariance_mae": values["absolute_error_sum"] / values["valid_pixels"],
            "equivariance_relative_l2": float(np.sqrt(values["squared_error_sum"] / values["reference_squared_sum"])) if values["reference_squared_sum"] else None})
    output.mkdir(parents=True, exist_ok=True)
    provisional = plan.get("result_scope") == "provisional_scan_disjoint"
    public_records = [{("scan_id" if k == "patient_id" else "acquisition_group" if k == "subject_id" else k): v
                       for k, v in r.items()} for r in records] if provisional else records
    write_csv(output / ("scan_metrics.csv" if provisional else "patient_metrics.csv"), public_records)
    if provisional:
        rotation_rows = [{("scan_id" if k == "patient_id" else k): v for k, v in r.items()} for r in rotation_rows]
    write_csv(output / "rotation_metrics.csv", rotation_rows)
    native_summary = summarize(records)
    if provisional:
        native_summary["scan_mean_dice"] = native_summary.pop("patient_mean_dice")
    write_json(output / "summary.json", {"identity": identity, "checkpoint_sha256": sha256(checkpoint_path),
        "split": args.split, "selected_epoch": saved["epoch"], "native_full_fov": native_summary,
        "result_scope": plan.get("result_scope", "subject_grouped_manifest"),
        "subject_independence_verified": False if provisional else None,
        "cohort_description": plan.get("cohort_description"),
        "subject_bootstrap_ci95": {} if provisional else bootstrap_summary(records, plan["bootstrap_repeats"], args.seed),
        "rotation_protocol": "same central disk for all angles; images/probabilities bilinear; masks nearest; no test-time augmentation averaging",
        "equivariance_scope": "empirical output consistency for in-plane rotations, not a mathematical proof of full-network continuous SE(2) equivariance",
        "physical_metrics": "effective spacing supplied in manifest, not inferred from array dimensions",
        "hd95_policy": "median across both-nonempty scans; one-empty and both-empty counts reported separately",
        "matching": "maximum-cardinality one-to-one 3D component IoU matching; no small-component removal"})
    print(f"Saved evaluation to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "preflight", "train", "evaluate"])
    parser.add_argument("--plan", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--arm")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()
    if args.command in ["train", "evaluate"]:
        if args.arm is None or args.seed is None or args.output is None:
            parser.error("train/evaluate require --arm, --seed and --output")
        train(args) if args.command == "train" else evaluate(args)
        return
    plan, rows, audit, signatures = context(args)
    print(json.dumps({"audit": audit, "signatures": signatures}, indent=2))
    if args.command == "preflight":
        device = ensure_device(args.device)
        for name in ([args.arm] if args.arm else plan["arms"]):
            arm = plan["arms"][name]
            seed_all(plan["seeds"][0])
            model = build_model(arm).to(device).eval()
            model.activation_checkpointing = plan.get("activation_checkpointing", False)
            image, target, _, _ = dataset_for(plan, arm, rows, "validation", plan["seeds"][0])[0]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            begin = time.perf_counter()
            with torch.no_grad():
                probability = predict(model, image.unsqueeze(0), device, plan["amp"])
            model.train()
            with torch.autocast(device_type=device.type, enabled=plan["amp"] and device.type == "cuda"):
                loss = SharedLoss(arm["loss"], plan["class_weights"]).to(device)(model(image.unsqueeze(0).to(device)), target.unsqueeze(0).to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Preflight loss is nonfinite")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("Preflight gradients are nonfinite")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            print(json.dumps({"arm": name, "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "output_shape": list(probability.shape), "forward_backward_smoke_seconds": time.perf_counter() - begin,
                "training_loss": float(loss.detach()),
                "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}))
            del model, loss, probability
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
