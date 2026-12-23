import json
import sys
import unittest
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from phase4b3_common import CONTRACTS, batch_transform, load_development  # noqa: E402
from canonical_feature_transform import transform_pair  # noqa: E402


class FeatureExtractionParityTests(unittest.TestCase):
    def test_raw_event_to_session_parity_passed(self):
        report = json.loads((HERE / "reports/phase_4b_3_feature_parity.json").read_text())
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["sessions_checked"], 299)
        self.assertEqual(report["mismatch_counts"], {"shared_f12": 0, "shared_f38": 0, "selective_f12": 0})

    def test_batched_contract_matches_scalar_reference(self):
        records = load_development().to_dict("records")[:8]
        pairs = [(0, 1), (2, 3), (4, 5)]
        for key in ("A", "B", "C"):
            batch = batch_transform(records, pairs, CONTRACTS[key])
            scalar = np.asarray([[transform_pair(records[left], records[right], CONTRACTS[key])[name] for name in CONTRACTS[key]["pair_inputs"]] for left, right in pairs])
            self.assertTrue(np.allclose(batch, scalar, equal_nan=True, atol=1e-9, rtol=1e-12))

    def test_dependency_contracts_are_distinct(self):
        report = json.loads((HERE / "reports/phase_4b_3_feature_parity.json").read_text())
        dependencies = report["dependency_registry"]
        self.assertEqual(len(dependencies["A_F38_restored"]["raw_event_features"]), 38)
        self.assertEqual(len(dependencies["B_genuine_F12"]["raw_event_features"]), 12)
        self.assertEqual(len(dependencies["C_minimal_abs"]["raw_event_features"]), 12)
        self.assertEqual(dependencies["B_genuine_F12"]["pair_inputs"], 42)
        self.assertEqual(dependencies["C_minimal_abs"]["pair_inputs"], 12)


if __name__ == "__main__":
    unittest.main()
