from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]


class GroupedNestedEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reports = HERE / "reports"
        cls.leakage = json.loads((cls.reports / "phase_4b_2_leakage_audit.json").read_text())
        cls.manifest = json.loads((cls.reports / "phase_4b_2_fold_manifest.json").read_text())
        cls.folds = pd.read_csv(HERE / "phase_4b_2_fold_level_results.csv")
        cls.search = pd.read_csv(HERE / "phase_4b_2_hyperparameter_search.csv")
        cls.common = pd.read_csv(HERE / "phase_4b_2_common_cohort_pairs.csv")

    def test_protocol_and_unrestricted_cohort(self):
        protocol = json.loads((self.reports / "phase_4b_2_experimental_protocol.json").read_text())
        self.assertEqual(protocol["status"], "predeclared_before_comparative_execution")
        self.assertEqual(protocol["approved_cohort"]["sessions"], 299)
        self.assertEqual(protocol["approved_cohort"]["unrestricted_pairs"], 44551)
        self.assertEqual(protocol["approved_cohort"]["positive_pairs"], 300)
        self.assertEqual(self.leakage["within_fold_evaluable_pair_universe"], 8791)
        self.assertEqual(self.leakage["cross_fold_pairs_not_evaluated"], 35760)

    def test_no_session_or_group_leakage(self):
        self.assertEqual(self.leakage["status"], "PASS")
        self.assertEqual(self.leakage["coordination_groups_cross_fold"], 0)
        self.assertEqual(self.leakage["matched_profile_groups_cross_fold"], 0)
        self.assertTrue(all(row["overlap"] == 0 for row in self.leakage["outer_train_test_session_overlap_by_candidate_fold"]))
        self.assertEqual(self.leakage["run_and_batch_audit"]["hard_group_sizes"], {"59": 1, "60": 4})
        self.assertEqual(self.leakage["run_and_batch_audit"]["matched_profile_groups_crossing_runs"], 0)
        self.assertEqual(self.leakage["run_and_batch_audit"]["coordination_groups_crossing_runs"], 0)

    def test_identical_common_membership(self):
        self.assertTrue(self.leakage["common_membership_equal"])
        self.assertTrue(all(self.leakage["common_membership_equal_by_fold"].values()))
        self.assertEqual(len(self.common), 8791)
        self.assertTrue(self.common["candidate_b_eligible"].all())
        self.assertTrue(self.common["candidate_c_eligible"].all())
        self.assertTrue(self.common["common_eligible"].all())
        self.assertEqual(self.common["pair_id"].nunique(), len(self.common))

    def test_every_candidate_fold_has_real_inner_selection(self):
        self.assertEqual(len(self.folds), 10)
        self.assertEqual(set(self.folds.candidate), {"B_genuine_F12", "C_minimal_abs"})
        self.assertTrue((self.folds.train_test_session_overlap == 0).all())
        self.assertTrue((self.folds.selected_C.isin([0.01, 0.1, 1.0, 10.0])).all())
        self.assertTrue((self.folds.selected_threshold.between(0.05, 0.95)).all())
        selected = self.search[self.search.selected.astype(bool)]
        self.assertEqual(len(selected), 10)
        self.assertEqual(selected.groupby(["candidate", "outer_fold"]).size().max(), 1)
        self.assertEqual(len(self.search), 80)


if __name__ == "__main__":
    unittest.main()
