from __future__ import annotations

import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


class FinalCandidateFreezeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.freeze = json.loads((HERE / "phase_4b_4_candidate_freeze.json").read_text())
        cls.parity = json.loads((HERE / "reports/phase_4b_4_final_parity.json").read_text())
        cls.verification = json.loads((HERE / "reports/phase_4b_4_freeze_verification.json").read_text())
        cls.protocol = json.loads((HERE / "phase_4b_4/fresh_validation_protocol.json").read_text())

    def test_freeze_is_validation_only_and_references_actual_models(self):
        self.assertEqual(self.freeze["status"], "frozen_for_fresh_independent_validation_not_for_deployment")
        self.assertEqual(self.freeze["primary_candidate"], "B_genuine_F12")
        self.assertEqual(self.freeze["compact_baseline"], "C_minimal_abs")
        cohort = self.freeze["approved_cohort"]
        self.assertEqual((cohort["sessions"], cohort["pairs"], cohort["positive_pairs"]), (299, 44551, 300))
        self.assertFalse(cohort["locked_validation_420_opened"])
        self.assertFalse(cohort["phase4_observations_used"])
        for candidate in self.freeze["candidates"].values():
            self.assertTrue((HERE / candidate["model_path"]).exists())
            self.assertTrue((HERE / candidate["golden_reference"]).exists())
            self.assertEqual(candidate["positive_class"], 1)
            self.assertEqual(len(candidate["class_order"]), 2)

    def test_parity_and_integrity_gates_pass(self):
        self.assertEqual(self.parity["status"], "PASS")
        self.assertEqual(self.verification["status"], "PASS")
        self.assertTrue(self.verification["original_integrity_unchanged"])

    def test_protocol_is_frozen_before_collection(self):
        self.assertEqual(self.protocol["status"], "frozen_before_fresh_collection")
        self.assertEqual(self.protocol["target_sessions"], 240)
        self.assertTrue(self.protocol["new_automated_sessions_only"])
        self.assertFalse(self.protocol["locked_validation_420_opened"])
        self.assertFalse(self.protocol["phase4_observations_used"])
        self.assertEqual(self.protocol["acceptance_criteria"]["positive_f1_min"], 0.70)


if __name__ == "__main__":
    unittest.main()
