from pathlib import Path
import copy
import json
import tempfile
import unittest

import numpy as np
import torch

from experiments.rotation_revision.augmentation import a8_transform
from experiments.rotation_revision.protocol import SharedLoss, read_plan


class A8ProfileTests(unittest.TestCase):
    def setUp(self):
        self.plan = read_plan("experiments/rotation_revision/plan.a8_source_aligned.json")

    def test_full_capacity_and_common_budget_are_registered(self):
        self.assertEqual(self.plan["arms"]["ct_se2_rot"]["base_channels"], 32)
        self.assertEqual(self.plan["epochs"], 150)
        self.assertEqual(self.plan["batch_size"] * self.plan["accumulation"], 32)
        self.assertEqual(self.plan["evaluation_angles"], [0, 15, 45, 90, 135, 180])

    def test_colab_plan_preserves_capacity_and_uses_one_common_memory_protocol(self):
        plan = read_plan('experiments/rotation_revision/plan.colab_full_width.json')
        self.assertEqual(plan['batch_size'], 2)
        self.assertEqual(plan['accumulation'], 16)
        self.assertTrue(plan['activation_checkpointing'])
        self.assertEqual(plan['epochs'], self.plan['epochs'])
        self.assertEqual(plan['arms'], self.plan['arms'])
        self.assertEqual(plan['capacity_match']['plain_width'], 74)
        self.assertLess(plan['capacity_match']['ratio'], 1.01)

    def test_eval_clahe_is_deterministic_and_preserves_mask(self):
        image = np.random.default_rng(42).random((32, 32, 3), dtype=np.float32)
        mask = np.zeros((32, 32), np.int64); mask[8:16, 8:16] = 1
        before = image.copy()
        first, target = a8_transform(image, mask, self.plan["augmentation"], False, 42)
        second, _ = a8_transform(image, mask, self.plan["augmentation"], False, 100)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(target, mask)
        np.testing.assert_array_equal(image, before)
        self.assertEqual(first.shape, image.shape)
        self.assertTrue(np.isfinite(first).all())
        self.assertTrue((first >= 0).all() and (first <= 1).all())

    def test_half_precision_loss_matches_float32_on_full_grid(self):
        logits = torch.zeros((1, 2, 512, 512), dtype=torch.float16, requires_grad=True)
        mask = torch.zeros((1, 512, 512), dtype=torch.long); mask[:, 220:260, 220:260] = 1
        criterion = SharedLoss("focal_dice_boundary", [1., 10.])
        observed = criterion(logits, mask)
        expected = criterion(logits.float(), mask)
        torch.testing.assert_close(observed, expected)
        observed.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()), 0.)

    def test_cannot_silently_ignore_source_augmentation(self):
        plan = copy.deepcopy(self.plan)
        plan["preprocessing"] = "native_grid_joint_stack_minmax"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.json"; path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                read_plan(path)


if __name__ == "__main__":
    unittest.main()
