import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/feature_expansion")); sys.path.insert(0, str(ROOT / "experiments/feature_expansion/phase_3"))

from frozen_inference import FROZEN_MODEL, frozen_contract, indexed_pairs, load_event_rows, pair_feature_row, recover_features  # noqa: E402


class Phase4ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events = load_event_rows()
        cls.gt = pd.read_csv(HERE / "validation_ground_truth.csv")
        cls.features = recover_features(cls.events).set_index("session_id")

    def test_frozen_hash_threshold_and_dimensions(self):
        contract = frozen_contract()
        self.assertEqual(contract["model_sha256"], contract["frozen_sha256"])
        self.assertEqual(contract["threshold"], 0.9)
        self.assertEqual(contract["feature_count"], 42)
        self.assertEqual(contract["pipeline_steps"], ["scaler", "model"])

    def test_fresh_collection_shape_and_ground_truth_separation(self):
        self.assertEqual(len(self.events), 240)
        self.assertEqual(len(self.gt), 240)
        self.assertNotIn("condition", self.features.columns)
        self.assertNotIn("group_id", self.features.columns)
        self.assertEqual(self.gt.actual_session_id.nunique(), 240)

    def test_exact_pair_truth_count(self):
        positive = 0
        for left in self.gt.itertuples():
            for right in self.gt.itertuples():
                if left.actual_session_id >= right.actual_session_id:
                    continue
                positive += int(left.condition == "coordinated" and left.group_id == right.group_id and pd.notna(left.group_id))
        self.assertEqual(positive, 270)

    def test_pair_symmetry(self):
        ids = sorted(self.events)[:2]
        artifact = json.loads((ROOT / "experiments/feature_expansion/phase_3/candidate_freeze.json").read_text())
        columns = artifact["feature_columns"]
        left, _ = pair_feature_row(self.features.loc[ids[0]], self.features.loc[ids[1]], columns)
        right, _ = pair_feature_row(self.features.loc[ids[1]], self.features.loc[ids[0]], columns)
        np.testing.assert_allclose(left, right, equal_nan=True)

    def test_index_is_same_run_and_no_timestamp_shift(self):
        truth = self.gt.set_index("actual_session_id")["collection_run_id"].to_dict()
        records = [{"record_id": sid, "events": events, "workload": truth[sid]} for sid, events in sorted(self.events.items())]
        pairs = indexed_pairs(records)
        for left, right in pairs:
            self.assertEqual(records[left]["workload"], records[right]["workload"])
        self.assertFalse(json.loads((HERE / "candidate_indexing_results.json").read_text())["timestamp_shifted"])

    def test_missing_measurement_is_unavailable(self):
        ids = sorted(self.events)[:2]
        left = self.features.loc[ids[0]].copy(); right = self.features.loc[ids[1]].copy()
        left["click_interval_mean_ms"] = np.nan
        artifact = __import__("joblib").load(FROZEN_MODEL)
        vector, _ = pair_feature_row(left, right, artifact["feature_columns"])
        self.assertIsNone(vector)

    def test_integrity_pass(self):
        self.assertEqual(json.loads((HERE / "artefact_integrity.json").read_text())["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
