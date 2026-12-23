import argparse
import copy
import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.rotation_revision.data import SliceDataset, audit_data, read_manifest, rotate_array
from experiments.rotation_revision.compare import compare
from experiments.rotation_revision.match_capacity import plain_parameters
from experiments.rotation_revision.metrics import agreement, lesion_metrics, scan_metrics
from experiments.rotation_revision.models import PlainMatchedUNet
from experiments.rotation_revision.protocol import read_plan
from experiments.rotation_revision.run import evaluate, train, validate


class RotationRevisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = self.root / "manifest.csv"
        self.rows = []
        for split in ["train", "validation", "test"]:
            for scan in range(2):
                patient = f"{split}_{scan}"
                for index in range(2):
                    image = np.random.default_rng(index + scan).random((32, 32)).astype(np.float32)
                    mask = np.zeros((32, 32), np.uint8); mask[12:20, 12:20] = 1
                    np.save(self.root / f"{patient}_{index}_img.npy", image)
                    np.save(self.root / f"{patient}_{index}_mask.npy", mask)
                    self.rows.append({"subject_id": patient, "patient_id": patient, "dataset": "ct", "split": split,
                        "slice_index": index, "image_path": f"{patient}_{index}_img.npy", "mask_path": f"{patient}_{index}_mask.npy",
                        "spacing_x_mm": .5, "spacing_y_mm": .75, "spacing_z_mm": 2., "geometry_source": "synthetic fixture"})
        self.save_rows()

    def tearDown(self):
        self.temp.cleanup()

    def save_rows(self):
        with self.manifest.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader(); writer.writerows(self.rows)

    def test_subject_leakage_rejected(self):
        self.rows[-1]["subject_id"] = "train_0"
        self.save_rows()
        with self.assertRaises(ValueError):
            read_manifest(self.manifest, self.root, "ct")

    def test_missing_slice_and_invalid_geometry_rejected(self):
        rows = read_manifest(self.manifest, self.root, "ct")
        rows[1]["slice_index"] = 3
        with self.assertRaises(ValueError):
            audit_data(rows)
        self.rows[0]["spacing_z_mm"] = 0
        self.save_rows()
        with self.assertRaises(ValueError):
            read_manifest(self.manifest, self.root, "ct")

    def test_triplet_never_crosses_patient_and_augment_is_deterministic(self):
        rows = read_manifest(self.manifest, self.root, "ct")
        first = SliceDataset(rows, "train", 3, 42, 15, 1, .5)
        second = SliceDataset(rows, "train", 3, 42, 15, 1, .5)
        x, mask, patient, center = first[0]
        torch.testing.assert_close(x, second[0][0])
        self.assertEqual(tuple(x.shape), (3, 32, 32))
        self.assertEqual(set(torch.unique(mask).tolist()), {0, 1})
        self.assertEqual((patient, center), ("train_0", 0))
        # Clamped previous slice equals the center slice at the volume boundary.
        torch.testing.assert_close(x[0], x[1])

    def test_right_angle_rotation_is_exact(self):
        image = np.arange(64).reshape(8, 8)
        np.testing.assert_array_equal(rotate_array(rotate_array(image, 90), -90), image)

    def test_physical_volume_and_empty_hd95(self):
        mask = np.zeros((2, 8, 8), bool); mask[:, 2:4, 2:4] = True
        result = scan_metrics(mask, mask, [.5, .75, 2.], .1, 1)
        self.assertAlmostEqual(result["gt_volume_ml"], 8 * .5 * .75 * 2 / 1000)
        self.assertEqual(result["hd95_mm"], 0)
        failed = scan_metrics(np.zeros_like(mask), mask, [.5, .75, 2.], .1, 1)
        self.assertIsNone(failed["hd95_mm"])
        self.assertEqual(failed["hd95_status"], "one_empty")

    def test_one_to_one_matching_does_not_double_count_merged_lesion(self):
        gt = np.zeros((2, 8, 8), bool); gt[:, 2:4, 1:3] = 1; gt[:, 2:4, 5:7] = 1
        pred = gt.copy(); pred[:, 2:4, 3:5] = 1
        result = lesion_metrics(pred, gt, .1, 1)
        self.assertEqual(result["gt_lesions"], 2)
        self.assertEqual(result["lesion_tp"], 1)
        self.assertEqual(result["merged_tracks"], 1)

    def test_icc_agreement_and_capacity_formula(self):
        self.assertAlmostEqual(agreement([{"gt_volume_ml": v, "pred_volume_ml": v} for v in [1, 2, 3]])["scan_volume_icc_2_1"], 1.)
        model = PlainMatchedUNet(3, 2)
        self.assertEqual(sum(p.numel() for p in model.parameters()), plain_parameters(3, 2))

    def test_cpu_training_resume_and_evaluation(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            plan = read_plan("experiments/rotation_revision/plan.example.json")
            plan.update(epochs=2, batch_size=2, accumulation=3, workers=0, seeds=[42], bootstrap_repeats=3,
                        evaluation_angles=[0, 45, 90])
            for arm in plan["arms"].values():
                arm["base_channels"] = 1
            # The CPU fixture exercises only the plain architecture; C8 capacity is tested on DGX preflight.
            count = plain_parameters(3, 1)
            plan["capacity_match"] = {"reference_parameters": count, "plain_width": 1, "tolerance": .1}
            plan_path = self.root / "plan.json"; plan_path.write_text(json.dumps(plan))
            args = argparse.Namespace(plan=str(plan_path), manifest=str(self.manifest), data_root=str(self.root),
                dataset="ct", arm="plain_rot", seed=42, output=str(self.root / "runs"), device="cpu", resume=False,
                split="test", save_predictions=False)
            reference_args = copy.copy(args)
            reference_args.output = str(self.root / "complete")
            train(reference_args)
            calls = []

            def interrupt_second_validation(*values):
                calls.append(1)
                if len(calls) == 2:
                    raise RuntimeError("Simulated interruption before second checkpoint")
                return validate(*values)

            with patch("experiments.rotation_revision.run.validate", side_effect=interrupt_second_validation):
                with self.assertRaises(RuntimeError):
                    train(args)
            args.resume = True
            train(args)
            resumed = torch.load(self.root / "runs/ct/plain_rot/seed_42/last.pt", weights_only=False)
            reference = torch.load(self.root / "complete/ct/plain_rot/seed_42/last.pt", weights_only=False)
            for key, value in resumed["model"].items():
                torch.testing.assert_close(value, reference["model"][key], rtol=0, atol=0)
            evaluate(args)
            summary = json.loads((self.root / "runs/ct/plain_rot/seed_42/evaluation_test/summary.json").read_text())
            self.assertEqual(summary["native_full_fov"]["scan_count"], 2)
            self.assertEqual(summary["split"], "test")
            with self.assertRaises(FileExistsError):
                evaluate(args)
            # Reuse synthetic results to exercise aggregation, not to simulate C8 training.
            source = self.root / "runs/ct/plain_rot/seed_42"
            for name, arm in plan["arms"].items():
                destination = self.root / f"aggregation/ct/{name}/seed_42"
                shutil.copytree(source, destination)
                for filename in ["run.json", "evaluation_test/summary.json"]:
                    path = destination / filename
                    payload = json.loads(path.read_text())
                    payload["identity"]["arm_name"] = name
                    if filename == "run.json":
                        payload["arm"] = arm
                    path.write_text(json.dumps(payload))
            compare(self.root / "aggregation", plan, "ct", "test", self.root / "comparison")
            differences = json.loads((self.root / "comparison/paired_dice_differences.json").read_text())
            self.assertEqual(differences["contrasts"]["interaction"]["mean_subject_dice_difference"], 0.)
            changed = copy.deepcopy(plan); changed["threshold"] = .7
            with self.assertRaises(ValueError):
                compare(self.root / "aggregation", changed, "ct", "test", self.root / "rejected")
            plan["lr"] *= 2; plan_path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                train(args)
        finally:
            torch.set_num_threads(threads)


if __name__ == "__main__":
    unittest.main()
