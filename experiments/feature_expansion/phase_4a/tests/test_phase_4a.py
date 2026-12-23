from __future__ import annotations

import json
import hashlib
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[4]
HERE = ROOT / "experiments/feature_expansion/phase_4a"


class Phase4ATest(unittest.TestCase):
    def test_required_outputs_exist(self):
        names = [
            "README.md", "PHASE_4A_FAILURE_ANALYSIS_REPORT.md", "inference_compatibility_audit.json",
            "feature_distribution_shift.csv", "pair_input_distribution_shift.csv", "f12_error_analysis.csv",
            "statistical_error_analysis.csv", "clock_eligibility_analysis.csv", "candidate_indexing_audit.json",
            "group_failure_analysis.csv", "robustness_failure_analysis.csv", "computational_evidence_summary.csv",
            "research_experiment_evolution.csv", "research_objective_assessment.csv",
            "research_claims_and_limitations.md", "final_architecture_recommendation.json", "artefact_integrity.json",
            "Phase_4A_Failure_Analysis.ipynb",
        ]
        for name in names:
            self.assertTrue((HERE / name).exists(), name)

    def test_contract_and_integrity(self):
        compatibility = json.loads((HERE / "inference_compatibility_audit.json").read_text())
        integrity = json.loads((HERE / "artefact_integrity.json").read_text())
        self.assertFalse(compatibility["contract_consistent"])
        self.assertTrue(compatibility["checks"]["phase3_pipeline_pair_reproduction"])
        self.assertFalse(compatibility["checks"]["phase4_inference_matches_training_aggregate_semantics"])
        self.assertEqual(compatibility["frozen_model"]["sha256"], compatibility["frozen_model"]["expected_phase3_sha256"])
        self.assertEqual(integrity["status"], "PASS")
        self.assertTrue(integrity["baseline_artefacts_unchanged"])

    def test_phase4_counts_and_errors(self):
        pairs = pd.read_csv(ROOT / "experiments/feature_expansion/phase_4/pair_predictions.csv")
        self.assertEqual(len(pairs), 28680)
        self.assertEqual(int(pairs.y_true.sum()), 270)
        self.assertEqual(int(pairs.stat_pred.sum()), 234)
        self.assertEqual(int(((pairs.y_true == 1) & (pairs.stat_pred == 0)).sum()), 201)
        self.assertEqual(int(((pairs.y_true == 0) & (pairs.stat_pred == 1)).sum()), 165)
        f12 = pd.read_csv(HERE / "f12_error_analysis.csv")
        stat = pd.read_csv(HERE / "statistical_error_analysis.csv")
        self.assertEqual(int((f12.record_type == "error_pair").sum()), 1285)
        self.assertEqual(int((stat.record_type == "error_pair").sum()), 366)

    def test_index_audit(self):
        audit = json.loads((HERE / "candidate_indexing_audit.json").read_text())
        self.assertEqual(audit["total_unrestricted_pairs"], 28680)
        self.assertEqual(audit["candidate_pairs"], 510)
        self.assertEqual(audit["positive_pairs_retained"], 270)
        self.assertEqual(audit["f12_exhaustive_accepted_edges"], 1021)
        self.assertEqual(audit["f12_indexed_accepted_edges"], 3)
        self.assertTrue(audit["candidate_set_matches_frozen_phase4_column"])

    def test_predictive_inputs_have_no_ground_truth_columns(self):
        compatibility = json.loads((HERE / "inference_compatibility_audit.json").read_text())
        self.assertTrue(compatibility["checks"]["no_ground_truth_columns_in_event_input"])
        self.assertEqual(len(compatibility["feature_contract"]["pair_inputs"]), 42)


if __name__ == "__main__":
    unittest.main()
