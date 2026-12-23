import json
from pathlib import Path
import tempfile
import unittest

from experiments.rotation_revision.auto_dgx import workflow


class AutoDGXTests(unittest.TestCase):
    def test_all_arms_and_seeds_train_then_evaluate_before_comparison(self):
        plan = json.loads(Path("experiments/rotation_revision/plan.example.json").read_text())
        with tempfile.TemporaryDirectory() as folder:
            config = {"plan": str(Path("experiments/rotation_revision/plan.example.json").resolve()),
                "output": folder, "manifest": "/explicit/manifest.csv", "data_root": "/explicit/data",
                "dataset": "ct", "tolerance": .1}
            calls = []
            workflow(config, lambda stage, command: calls.append((stage, command)))
            stages = [stage for stage, _ in calls]
            expected = ["audit", "capacity_matching", "preflight"]
            for arm in plan["arms"]:
                for seed in plan["seeds"]:
                    expected.extend([f"train/{arm}/{seed}", f"evaluate/{arm}/{seed}"])
            self.assertEqual(stages, expected + ["comparison"])
            for stage, command in calls[3:-1]:
                self.assertEqual(command[command.index("--plan") + 1], str(Path(folder) / "plan_matched.json"))
                self.assertEqual(command[command.index("--device") + 1], "cuda:0")

    def test_failed_preflight_prevents_training(self):
        stages = []

        def fail(stage, command):
            stages.append(stage)
            if stage == "preflight":
                raise RuntimeError("GPU preflight failed")

        with self.assertRaises(RuntimeError):
            workflow({"output": "/unused", "manifest": "/unused", "data_root": "/unused", "dataset": "ct",
                "plan": "/unused", "tolerance": .1}, fail)
        self.assertEqual(stages, ["audit", "capacity_matching", "preflight"])


if __name__ == "__main__":
    unittest.main()
