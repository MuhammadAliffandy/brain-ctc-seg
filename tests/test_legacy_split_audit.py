import csv
from pathlib import Path
import tempfile
import unittest

from experiments.rotation_revision.audit_legacy_split import audit


class LegacySplitAuditTests(unittest.TestCase):
    def test_repeated_scan_rows_reproduce_whole_folder_overlap(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["Patient", "Slice", "Type"])
                writer.writeheader()
                for name in ["CT_", "CT_2", "CT_3", "CTC_"]:
                    for i in range(100):
                        writer.writerow({"Patient": name, "Slice": i, "Type": "image"})
            result = audit(path)
            self.assertEqual(result["rows"], 300)
            self.assertEqual(result["overlapping_folders"], ["CT_", "CT_2", "CT_3"])
            self.assertFalse(result["folder_disjoint"])

    def test_unique_subject_rows_are_disjoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["Patient_Folder"])
                writer.writeheader()
                writer.writerows({"Patient_Folder": f"CT_{i}"} for i in range(20))
            result = audit(path)
            self.assertTrue(result["folder_disjoint"])
            self.assertEqual(result["train_rows"], 17)


if __name__ == "__main__":
    unittest.main()
