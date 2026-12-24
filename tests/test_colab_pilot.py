import io
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import torch

from experiments.rotation_revision.colab_pilot import ASSIGNMENTS, PilotDataset, prepare


class PilotDataTests(unittest.TestCase):
    def test_missing_adjacent_slice_repeats_center_without_crossing_series(self):
        rows = [{"key": ("case", series, z), "image": np.full((32, 32), value, np.float32),
                 "mask": np.zeros((32, 32), np.uint8)}
                for series, z, value in [("a", 1, 1), ("a", 3, 3), ("b", 2, 2)]]
        dataset = PilotDataset((rows, {row["key"]: i for i, row in enumerate(rows)}))
        images, _ = dataset[0]
        torch.testing.assert_close(images[0], images[1])
        torch.testing.assert_close(images[1], images[2])

    def test_identical_nonconstant_images_across_splits_are_rejected(self):
        image = np.arange(512*512, dtype=np.float32).reshape(512, 512)
        with tempfile.TemporaryDirectory() as folder:
            for name in ASSIGNMENTS:
                with zipfile.ZipFile(Path(folder) / name, "w") as bundle:
                    for suffix, array in [("img", image), ("mask", np.zeros_like(image, np.uint8))]:
                        buffer = io.BytesIO(); np.save(buffer, array)
                        bundle.writestr(f"case/a_z001_{suffix}.npy", buffer.getvalue())
            with self.assertRaisesRegex(ValueError, "across pilot splits"):
                prepare(folder)


if __name__ == "__main__":
    unittest.main()
