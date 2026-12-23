from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from canonical_feature_transform import F12  # noqa: E402
from final_candidate_inference import FinalCandidateInference  # noqa: E402
from phase4b4_common import load_development, pair_records  # noqa: E402


class FinalCandidateInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = load_development()
        cls.records, _, _ = pair_records(frame)

    def test_scalar_batch_and_serialized_predictions_match(self):
        for candidate in ("B_genuine_F12", "C_minimal_abs"):
            inference = FinalCandidateInference(candidate)
            scalar = inference.classify_pair(self.records[0], self.records[1], "left", "right")
            batch = inference.classify_batch(self.records[:2], [(0, 1)])[0]
            self.assertTrue(scalar["eligible"])
            self.assertEqual(scalar["prediction"], batch["prediction"])
            self.assertAlmostEqual(scalar["probability_class_1"], batch["probability_class_1"], places=12)
            self.assertEqual(scalar["contract_hash"], batch["contract_hash"])

    def test_reversed_pair_is_symmetric_and_invalid_inputs_abstain(self):
        inference = FinalCandidateInference("B_genuine_F12")
        forward = inference.classify_pair(self.records[0], self.records[1], "a", "b")
        reverse = inference.classify_pair(self.records[1], self.records[0], "b", "a")
        self.assertAlmostEqual(forward["probability_class_1"], reverse["probability_class_1"], places=12)
        self.assertEqual(forward["prediction"], reverse["prediction"])

        missing = dict(self.records[0])
        missing[F12[0]] = np.nan
        self.assertFalse(inference.classify_pair(missing, self.records[1])["eligible"])
        nonfinite = dict(self.records[0])
        nonfinite[F12[0]] = np.inf
        self.assertFalse(inference.classify_pair(nonfinite, self.records[1])["eligible"])
        self.assertFalse(inference.classify_events([], self.records[1])["eligible"])

    def test_incompatible_contract_is_rejected(self):
        source = HERE / "models/phase_4b_4/B_genuine_F12.joblib"
        artifact = joblib.load(source)
        artifact["contract_hash"] = "incompatible-contract"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / source.name
            joblib.dump(artifact, path)
            with self.assertRaises(ValueError):
                FinalCandidateInference("B_genuine_F12", path)


if __name__ == "__main__":
    unittest.main()
