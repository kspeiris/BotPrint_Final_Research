import json
import unittest
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parents[1]


class CrossBatchVerificationTests(unittest.TestCase):
    def test_existing_oof_is_leave_one_batch_out(self):
        report = json.loads((HERE / "reports/phase_4b_3_batch_equivalence.json").read_text())
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["mathematically_equivalent_to_leave_one_batch_out"])
        self.assertEqual(report["batch_count_by_outer_fold"], {str(i): 1 for i in range(5)})
        self.assertFalse(report["locked_validation_420_opened"])

    def test_per_batch_rows_and_pair_membership(self):
        rows = pd.read_csv(HERE / "phase_4b_3_cross_batch_results.csv")
        batch_rows = rows[rows.scope == "batch"]
        self.assertEqual(len(batch_rows), 10)
        self.assertTrue(batch_rows.outer_batch_equivalent.all())
        self.assertEqual(batch_rows.train_test_session_overlap.max(), 0)


if __name__ == "__main__":
    unittest.main()
