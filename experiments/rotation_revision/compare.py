"""Export complete per-seed comparisons and paired subject-bootstrap Dice differences."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .protocol import read_plan
from .run import write_csv, write_json
from .data import sha256


def compare(root, plan, dataset, split, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    run_rows, rotations, patient_scores, reference_identity = [], [], {}, None
    reference_packages = None
    provisional = plan.get("result_scope") == "provisional_scan_disjoint"
    for arm in plan["arms"]:
        for seed in plan["seeds"]:
            folder = Path(root) / dataset / arm / f"seed_{seed}"
            result = json.loads((folder / f"evaluation_{split}" / "summary.json").read_text())
            if result["split"] != split:
                raise ValueError("Evaluation split mismatch")
            identity = dict(result["identity"])
            if identity.pop("arm_name") != arm or identity.pop("seed") != seed or identity["dataset"] != dataset:
                raise ValueError("Run identity mismatch")
            if reference_identity is None:
                reference_identity = identity
            if identity != reference_identity:
                raise ValueError("Runs differ in data, split manifest, code or training plan")
            run_info = json.loads((folder / "run.json").read_text())
            if run_info["plan"] != plan or run_info["arm"] != plan["arms"][arm] or sha256(folder / "best.pt") != result["checkpoint_sha256"]:
                raise ValueError("Arm configuration or evaluated checkpoint changed")
            if reference_packages is None:
                reference_packages = run_info["packages"]
            if run_info["packages"] != reference_packages:
                raise ValueError("Package versions differ between comparison runs")
            run_rows.append({"arm": arm, "seed": seed, "dataset": dataset,
                             "parameters": run_info["trainable_parameters"], **result["native_full_fov"]})
            with (folder / f"evaluation_{split}" / ("scan_metrics.csv" if provisional else "patient_metrics.csv")).open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            patient_scores[(arm, seed)] = {r["scan_id" if provisional else "patient_id"]:
                (r["acquisition_group" if provisional else "subject_id"], float(r["dice"])) for r in rows}
            with (folder / f"evaluation_{split}" / "rotation_metrics.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            for angle in plan["evaluation_angles"]:
                selected = [r for r in rows if float(r["angle_deg"]) == angle]
                if not selected:
                    raise ValueError("Missing rotation results")
                relative = [float(r["equivariance_relative_l2"]) for r in selected if r["equivariance_relative_l2"]]
                rotations.append({"arm": arm, "seed": seed, "angle_deg": angle,
                    "mean_scan_dice_disk": float(np.mean([float(r["dice"]) for r in selected])),
                    "mean_scan_equivariance_mae": float(np.mean([float(r["equivariance_mae"]) for r in selected])),
                    "mean_defined_relative_l2": float(np.mean(relative)) if relative else None,
                    "relative_l2_defined_scans": len(relative), "scan_count": len(selected)})
    cohorts = list(patient_scores.values())
    patients = set(cohorts[0])
    if any(set(cohort) != patients or any(cohort[p][0] != cohorts[0][p][0] for p in patients) for cohort in cohorts):
        raise ValueError("Paired comparison requires identical evaluation patients and subject mapping")
    contrasts = {
        "equivariance_with_rotation": {"ct_se2_rot": 1, "plain_rot": -1},
        "equivariance_without_rotation": {"ct_se2_no_rot": 1, "plain_no_rot": -1},
        "augmentation_plain": {"plain_rot": 1, "plain_no_rot": -1},
        "augmentation_equivariant": {"ct_se2_rot": 1, "ct_se2_no_rot": -1},
        "interaction": {"ct_se2_rot": 1, "plain_rot": -1, "ct_se2_no_rot": -1, "plain_no_rot": 1},
    }
    if "mod_se2_a2_rot" in plan["arms"]:
        contrasts["ct_vs_mod_full_method"] = {"ct_se2_rot": 1, "mod_se2_a2_rot": -1}
    paired = {}
    rng = np.random.default_rng(plan["seeds"][0])
    for name, terms in contrasts.items():
        subject_differences = {}
        for patient in sorted(patients):
            subject = cohorts[0][patient][0]
            difference = np.mean([sum(weight * patient_scores[(arm, seed)][patient][1] for arm, weight in terms.items())
                                  for seed in plan["seeds"]])
            subject_differences.setdefault(subject, []).append(float(difference))
        differences = np.array([np.mean(values) for values in subject_differences.values()])
        draws = [] if provisional else [float(rng.choice(differences, len(differences), replace=True).mean()) for _ in range(plan["bootstrap_repeats"])]
        paired[name] = {"mean_acquisition_group_dice_difference" if provisional else "mean_subject_dice_difference": float(differences.mean()),
            "acquisition_groups" if provisional else "subjects": len(differences),
            "ci95_lower": float(np.percentile(draws, 2.5)) if len(differences) > 1 and draws else None,
            "ci95_upper": float(np.percentile(draws, 97.5)) if len(differences) > 1 and draws else None}
    output.mkdir(parents=True)
    write_csv(output / ("provisional_by_run.csv" if provisional else "clinical_by_run.csv"), run_rows)
    write_csv(output / "rotation_by_run.csv", rotations)
    write_json(output / "paired_dice_differences.json", {"identity": reference_identity, "split": split, "contrasts": paired,
        "result_scope": plan.get("result_scope", "subject_grouped_manifest"),
        "ci_scope": "not estimated: patient identity unavailable; provisional scan-disjoint comparison" if provisional else
        "subject-cluster bootstrap after averaging each scan over the registered training seeds; no p-values or multiplicity claim"})
    summary = {}
    for arm in plan["arms"]:
        records = [r for r in run_rows if r["arm"] == arm]
        summary[arm] = {"seeds": plan["seeds"], "metrics": {}}
        for key in records[0]:
            if key in ["arm", "seed", "dataset"]:
                continue
            values = [r[key] for r in records if r[key] is not None]
            summary[arm]["metrics"][key] = {"mean": float(np.mean(values)) if values else None,
                "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None, "defined_seeds": len(values)}
    write_json(output / "summary_across_seeds.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    compare(args.root, read_plan(args.plan), args.dataset, args.split, args.output)
