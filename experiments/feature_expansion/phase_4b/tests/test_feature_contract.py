from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
P2A = ROOT / "experiments/feature_expansion/phase_2a"
P3 = ROOT / "experiments/feature_expansion/phase_3"
sys.path.insert(0, str(HERE))

from canonical_feature_transform import (  # noqa: E402
    CONTRACTS,
    F12,
    F38,
    A_MODEL_INPUTS,
    contract_hash,
    contracts_with_hashes,
    guarded_predict,
    transform_pair,
    validate_source_contract,
)


class FeatureContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = pd.read_csv(P2A / "harmonised_session_features.csv")
        frame = frame[
            frame["development_eligible"].astype(str).str.lower().eq("true")
            & frame["dataset"].isin(["zip_v3_1_completed", "zip_v4_completed"])
            & frame["role"].isin(["independent_bot", "coordinated_bot"])
        ].reset_index(drop=True)
        cls.left = frame.iloc[0].to_dict()
        cls.right = frame.iloc[1].to_dict()

    def test_source_order_and_dependencies(self):
        self.assertEqual(CONTRACTS["A"]["session_source_features"], F38)
        self.assertEqual(CONTRACTS["B"]["session_source_features"], F12)
        self.assertEqual(CONTRACTS["C"]["session_source_features"], F12)
        self.assertEqual(len(CONTRACTS["A"]["pair_inputs"]), 42)
        self.assertEqual(CONTRACTS["A"]["pair_inputs"], A_MODEL_INPUTS)
        self.assertEqual(len(CONTRACTS["C"]["pair_inputs"]), 12)
        self.assertIn("scroll_frequency_hz", CONTRACTS["B"]["aggregate_source_members"]["interaction_frequency_similarity"])
        self.assertIn("scroll_speed_mean_px_s", CONTRACTS["A"]["aggregate_source_members"]["scroll_similarity"])

    def test_all_three_representations_have_expected_order(self):
        a = transform_pair(self.left, self.right, "A")
        b = transform_pair(self.left, self.right, "B")
        c = transform_pair(self.left, self.right, "C")
        self.assertEqual(list(a), CONTRACTS["A"]["pair_inputs"])
        self.assertEqual(list(b), CONTRACTS["B"]["pair_inputs"])
        self.assertEqual(list(c), CONTRACTS["C"]["pair_inputs"])

    def test_pair_symmetry(self):
        forward = transform_pair(self.left, self.right, "A")
        reverse = transform_pair(self.right, self.left, "A")
        for name in forward:
            self.assertTrue(np.isclose(forward[name], reverse[name], equal_nan=True), name)

    def test_missing_values_propagate_without_imputation(self):
        left = dict(self.left)
        left[F12[0]] = np.nan
        result_b = transform_pair(left, self.right, "B")
        result_c = transform_pair(left, self.right, "C")
        self.assertTrue(np.isnan(result_b[f"abs_diff__{F12[0]}"]))
        self.assertTrue(np.isnan(result_b[f"relative_diff__{F12[0]}"]))
        self.assertTrue(np.isnan(result_b[f"pair_mean__{F12[0]}"]))
        self.assertTrue(np.isnan(result_c[f"abs_diff__{F12[0]}"]))
        self.assertTrue(np.isfinite(result_b["euclidean_distance"]))

    def test_incompatible_contract_is_rejected(self):
        f12_only_left = {feature: self.left[feature] for feature in F12}
        f12_only_right = {feature: self.right[feature] for feature in F12}
        with self.assertRaisesRegex(ValueError, "incompatible feature contract"):
            validate_source_contract(f12_only_left, f12_only_right, CONTRACTS["A"])
        with self.assertRaisesRegex(ValueError, "feature contract hash mismatch"):
            guarded_predict(object(), "wrong", "required", np.zeros((1, 1)))

    def test_hashes_and_serialized_model_order(self):
        contracts = contracts_with_hashes()
        for key, contract in contracts.items():
            unsigned = dict(contract)
            unsigned.pop("contract_sha256")
            self.assertEqual(contract["contract_sha256"], contract_hash(unsigned))
        artifact = joblib.load(P3 / "models/selected_pair_candidate.joblib")
        self.assertEqual(artifact["feature_columns"], A_MODEL_INPUTS)
        self.assertEqual([int(value) for value in artifact["model"].classes_], [0, 1])

    def test_class_order_and_threshold_application(self):
        artifact = joblib.load(P3 / "models/selected_pair_candidate.joblib")
        values = transform_pair(self.left, self.right, "A")
        vector = pd.DataFrame([[values[name] for name in A_MODEL_INPUTS]], columns=A_MODEL_INPUTS)
        contract = CONTRACTS["A"]
        response = guarded_predict(
            artifact["model"], contract_hash(contract), contract_hash(contract), vector, threshold=0.90
        )
        self.assertIn("probability", response)
        self.assertIn("prediction", response)
        self.assertEqual(response["probability"].shape, (1,))
        self.assertEqual(response["prediction"].shape, (1,))

    def test_original_f38_to_f12_mismatch_is_reproduced(self):
        a = transform_pair(self.left, self.right, "A")
        b = transform_pair(self.left, self.right, "B")
        affected = ["euclidean_distance", "manhattan_distance", "cosine_similarity", "scroll_similarity"]
        self.assertTrue(all(not np.isclose(a[name], b[name], atol=1e-9, rtol=1e-12) for name in affected))


if __name__ == "__main__":
    unittest.main()
