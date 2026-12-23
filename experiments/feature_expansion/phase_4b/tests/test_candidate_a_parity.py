from __future__ import annotations

import json
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]


class CandidateAParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((HERE / "reports/candidate_a_parity.json").read_text())
        cls.fixtures = json.loads((HERE / "golden_reference_fixtures.json").read_text())

    def test_full_cohort_parity_report_passed(self):
        self.assertEqual(self.report["status"], "PASS")
        self.assertEqual(self.report["scope"]["sessions"], 299)
        self.assertEqual(self.report["scope"]["pairs"], 44551)
        self.assertEqual(self.report["candidate_a_input_parity"]["mismatch_values_at_tolerance"], 0)
        self.assertEqual(self.report["candidate_a_input_parity"]["missing_mask_mismatch"], 0)
        self.assertEqual(self.report["phase3_reconstruction_from_f38"]["mismatch_values_at_tolerance"], 0)

    def test_frozen_model_parity_and_integrity(self):
        model = self.report["frozen_model_parity"]
        self.assertEqual(model["class_order"], [0, 1])
        self.assertEqual(model["threshold"], 0.90)
        self.assertEqual(model["prediction_mismatch"], 0)
        self.assertEqual(model["probability_class_1"]["mismatch_values_at_tolerance"], 0)
        self.assertTrue(self.report["integrity"]["unchanged"])

    def test_mismatch_reproduction_is_recorded(self):
        mismatch = self.report["f38_to_f12_mismatch_reproduction"]
        self.assertTrue(mismatch["all_four_affected"])
        self.assertEqual(mismatch["pairs"], 44551)
        self.assertTrue(all(value == 44551 for value in mismatch["mismatch_counts"].values()))

    def test_golden_fixture_statuses_are_explicit(self):
        fixtures = self.fixtures["fixtures"]
        for name in ("same_group", "different_group", "independent", "hard_negative", "reversed_order"):
            self.assertIn(name, fixtures)
            self.assertIn("input_values_forward", fixtures[name])
            self.assertIn("input_values_reversed", fixtures[name])
        self.assertEqual(fixtures["missing"]["status"], "unavailable_no_approved_missing_observation")


if __name__ == "__main__":
    unittest.main()
