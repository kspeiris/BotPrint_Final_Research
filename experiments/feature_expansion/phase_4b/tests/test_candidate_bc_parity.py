from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]


class CandidateBCParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((HERE / "reports/phase_4b_2_parity.json").read_text())
        cls.comparison = pd.read_csv(HERE / "phase_4b_2_common_cohort_comparison.csv")

    def test_serialization_parity_for_every_fold(self):
        self.assertEqual(self.report["status"], "PASS")
        self.assertEqual(self.report["models_checked"], 10)
        self.assertTrue(all(row["contract_hash_match"] for row in self.report["folds"]))
        self.assertTrue(all(row["feature_order_match"] for row in self.report["folds"]))
        self.assertTrue(all(row["serialization_parity"] for row in self.report["folds"]))
        self.assertTrue(all(row["prediction_mismatch"] == 0 for row in self.report["folds"]))

    def test_symmetry_and_artificial_missing_contract_behavior(self):
        self.assertTrue(self.report["symmetry"]["B"]["passed"])
        self.assertTrue(self.report["symmetry"]["C"]["passed"])
        self.assertTrue(self.report["artificial_missing_mutation"]["B"]["passed"])
        self.assertTrue(self.report["artificial_missing_mutation"]["C"]["passed"])

    def test_common_comparison_is_actual_and_identical(self):
        self.assertEqual(set(self.comparison.candidate), {"B_genuine_F12", "C_minimal_abs"})
        self.assertTrue(self.comparison.common_cohort.all())
        self.assertEqual(set(self.comparison.eligible_pairs), {8791})
        b = self.comparison[self.comparison.candidate.eq("B_genuine_F12")].iloc[0]
        c = self.comparison[self.comparison.candidate.eq("C_minimal_abs")].iloc[0]
        self.assertGreater(float(b.positive_f1), float(c.positive_f1))
        self.assertLess(float(b.false_positive_rate), float(c.false_positive_rate))
        self.assertGreater(float(b.positive_recall), float(c.positive_recall))


if __name__ == "__main__":
    unittest.main()
