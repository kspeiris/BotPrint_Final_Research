"""Small deterministic checks for the Phase 2B protocol and helpers."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PHASE2A = HERE.parent / "phase_2a"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PHASE2A))
sys.path.insert(0, str(HERE.parent))

from evaluation import binary_metrics, outer_splits  # noqa: E402
from model_training import build_pipeline, fit_with_inner_cv  # noqa: E402
from performance_benchmark import model_size  # noqa: E402


class Phase2BProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((PHASE2A / "feature_configurations.json").read_text())["configurations"]
        cls.frame = pd.read_csv(PHASE2A / "harmonised_session_features.csv")

    def test_exact_configuration_membership_and_sizes(self):
        expected = {"F04": 4, "F08": 8, "F12": 12, "F16": 16, "F20": 20, "F22": 22, "F26": 26, "F38": 38}
        self.assertEqual(set(self.config), set(expected))
        for name, count in expected.items():
            self.assertEqual(len(self.config[name]["features"]), count)
            self.assertNotIn("timestamp_valid_ratio", self.config[name]["features"])
            self.assertNotIn("event_sequence_contiguous", self.config[name]["features"])

    def test_metadata_and_labels_are_not_predictive_features(self):
        metadata = {"record_id", "session_id", "role", "batch_id", "run_id", "coordination_group_id", "matched_pair_id", "target", "group_key"}
        used = {feature for item in self.config.values() for feature in item["features"]}
        self.assertFalse(used & metadata)
        self.assertTrue(used <= set(self.frame.columns))

    def test_validation_lock_is_420_and_exclusion_is_zero(self):
        manifest = json.loads((PHASE2A / "validation_exclusion_manifest.json").read_text())
        self.assertEqual(manifest["unique_validation_session_ids"], 420)
        self.assertEqual(manifest["unique_validation_event_digests"], 420)
        self.assertEqual(manifest["matched_source_records_excluded"], 0)

    def test_grouped_split_keeps_group_members_together(self):
        y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
        split_iter, _ = outer_splits(y, groups, requested=3)
        for train, test in split_iter:
            self.assertFalse(set(groups[train]) & set(groups[test]))

    def test_inner_cv_is_executed_with_group_labels(self):
        x = np.arange(32, dtype=float).reshape(16, 2)
        y = np.array([0, 0, 1, 1] * 4)
        groups = np.repeat(np.arange(8), 2)
        model, params, score, note = fit_with_inner_cv("logistic_regression", x, y, groups, inner_splits=2)
        self.assertTrue(hasattr(model, "predict"))
        self.assertIsInstance(params, dict)
        self.assertIsNone(note)

    def test_missing_values_are_not_zero_imputed(self):
        feature = self.config["F04"]["features"][0]
        values = self.frame[feature]
        self.assertGreater(int(values.isna().sum()), 0)
        self.assertFalse(values.isna().any() and values.fillna(0).equals(values))

    def test_preprocessing_is_inside_pipeline(self):
        self.assertIn("scaler", build_pipeline("logistic_regression").named_steps)
        self.assertIn("scaler", build_pipeline("linear_svm").named_steps)
        self.assertNotIn("scaler", build_pipeline("random_forest").named_steps)

    def test_binary_metrics_and_confusion_matrix(self):
        metrics = binary_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), np.array([0.1, 0.8, 0.7, 0.9]), 1)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertIsNotNone(metrics["roc_auc"])

    def test_same_seed_is_reproducible(self):
        x = np.array([[0.1, 1.0], [0.2, 1.2], [5.0, 5.2], [5.1, 5.3]])
        y = np.array([0, 0, 1, 1])
        a = build_pipeline("random_forest", 20261222).fit(x, y).predict_proba(x)
        b = build_pipeline("random_forest", 20261222).fit(x, y).predict_proba(x)
        np.testing.assert_allclose(a, b)

    def test_model_serializes(self):
        x = np.array([[0.1, 1.0], [0.2, 1.2], [5.0, 5.2], [5.1, 5.3]])
        y = np.array([0, 0, 1, 1])
        model = build_pipeline("logistic_regression").fit(x, y)
        self.assertGreater(model_size(model), 0)

    def test_benchmark_integrity_and_outputs_exist(self):
        phase2b = HERE
        self.assertTrue((phase2b / "computational_performance.csv").exists())
        self.assertTrue((phase2b / "artefact_integrity.json").exists())
        integrity = json.loads((phase2b / "artefact_integrity.json").read_text())
        self.assertTrue(integrity["critical_artefacts_unchanged"])


if __name__ == "__main__":
    unittest.main()
