from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib

HERE = Path(__file__).resolve().parents[1]


class CandidateBCTrainingTests(unittest.TestCase):
    def test_verified_contract_hashes_and_dimensions(self):
        contracts = json.loads((HERE / "feature_contracts.json").read_text())["contracts"]
        self.assertEqual(contracts["B"]["contract_sha256"], "65d02bc88af12d65cf5c614733736b0e51193e0650345a4391b3937e53937eb3")
        self.assertEqual(contracts["C"]["contract_sha256"], "6bfbe4d2acbd761ccc6a4826e2c06d287a6f3e6492b0525e72868731499987b1")
        self.assertEqual(len(contracts["B"]["pair_inputs"]), 42)
        self.assertEqual(len(contracts["C"]["pair_inputs"]), 12)
        self.assertTrue(all(name.startswith("abs_diff__") for name in contracts["C"]["pair_inputs"]))
        self.assertEqual(len(contracts["B"]["session_source_features"]), 12)

    def test_all_ten_fold_models_are_development_only_and_bound(self):
        model_root = HERE / "models/phase_4b_2"
        paths = sorted(model_root.glob("*/outer_fold_*.joblib"))
        self.assertEqual(len(paths), 10)
        for path in paths:
            artifact = joblib.load(path)
            self.assertTrue(artifact["status"].startswith("development_only"))
            self.assertIn(artifact["contract_key"], {"B", "C"})
            self.assertIn("scaler", artifact["model"].named_steps)
            self.assertIn("model", artifact["model"].named_steps)
            expected = 42 if artifact["contract_key"] == "B" else 12
            self.assertEqual(len(artifact["feature_columns"]), expected)
            self.assertIn(artifact["class_weight"], {None, "balanced"})
            self.assertEqual(artifact["C"], 10.0)


if __name__ == "__main__":
    unittest.main()
