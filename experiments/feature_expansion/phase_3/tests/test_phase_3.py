from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

from candidate_discovery_benchmark import indexed_pairs  # noqa: E402
from coordination_grouping import evaluate_groups  # noqa: E402
from evaluation import pair_masks, session_group_folds  # noqa: E402
from evidence_fusion import weighted_evidence  # noqa: E402
from pair_dataset_builder import pair_label  # noqa: E402
from pair_feature_extraction import build_pair_features  # noqa: E402
from pair_model_training import build_pair_model  # noqa: E402


class TestPhase3(unittest.TestCase):
    def test_exact_phase3_configurations(self):
        payload = json.loads((HERE / "experimental_protocol.json").read_text())
        assert len(payload["features"]["F04"]) == 4
        assert len(payload["features"]["F12"]) == 12
        assert len(payload["features"]["F38"]) == 38
        assert set(payload["features"]) == {"F04", "F12", "F38", "F38_minus_acceleration", "F38_minus_mouse_speed", "F38_minus_scrolling"}


    def test_positive_label_requires_same_coordination_group(self):
        left = pd.Series({"role": "coordinated_bot", "coordination_group_id": "g1"})
        same = pd.Series({"role": "coordinated_bot", "coordination_group_id": "g1"})
        different = pd.Series({"role": "coordinated_bot", "coordination_group_id": "g2"})
        assert pair_label(left, same) == (1, "same_coordination_group")
        assert pair_label(left, different)[0] == 0


    def test_pair_features_are_symmetric_and_missing_is_not_zero(self):
        left = pd.Series({"x": 1.0, "y": 3.0})
        right = pd.Series({"x": 4.0, "y": 5.0})
        forward = build_pair_features(left, right, ["x", "y"])
        reverse = build_pair_features(right, left, ["x", "y"])
        assert forward["abs_diff__x"] == reverse["abs_diff__x"]
        assert forward["relative_diff__y"] == reverse["relative_diff__y"]
        assert forward["cosine_similarity"] == reverse["cosine_similarity"]
        missing = build_pair_features(pd.Series({"x": np.nan, "y": 2.0}), right, ["x", "y"])
        assert np.isnan(missing["abs_diff__x"])
        assert not missing["abs_diff__x"] == 0.0


    def test_pair_outer_partitions_keep_endpoints_disjoint(self):
        frame = pd.DataFrame({"matched_pair_id": ["a", "a", "b", "b", "c", "c"]})
        folds = session_group_folds(frame, requested=3, seed=7)
        data = pd.DataFrame({"left_session_group": ["a", "a", "b"], "right_session_group": ["b", "c", "c"]})
        for fold in set(folds.values()):
            train, test = pair_masks(data, folds, fold)
            assert not (train & test).any()
            for index in data.index[test]:
                row = data.loc[index]
                assert folds[row.left_session_group] == fold and folds[row.right_session_group] == fold


    def test_candidate_index_does_not_shift_timestamps(self):
        summaries = {
            "a": {"clock_eligible": True, "run_id": "r", "click_times_ms": [1000.0]},
            "b": {"clock_eligible": True, "run_id": "r", "click_times_ms": [1200.0]},
            "c": {"clock_eligible": True, "run_id": "other", "click_times_ms": [1000.0]},
        }
        assert indexed_pairs(summaries, tolerance_ms=100.0) == set()


    def test_fusion_does_not_create_unbounded_scores(self):
        values = weighted_evidence(np.array([.2, .8]), np.array([.9, .1]), np.array([.5, .5]))
        assert np.all(values >= 0) and np.all(values <= 1)


    def test_pair_model_has_training_partition_preprocessing(self):
        model = build_pair_model("logistic_regression")
        assert "scaler" in model.named_steps


    def test_group_metrics_report_false_assignments(self):
        sessions = pd.DataFrame({"record_id": ["a", "b", "c"], "role": ["coordinated_bot", "coordinated_bot", "independent_bot"], "coordination_group_id": ["g", "g", ""]})
        predictions = pd.DataFrame({"left_record_id": ["a", "b"], "right_record_id": ["b", "c"], "score": [.9, .9]})
        result = evaluate_groups(predictions, sessions, "connected_components", .5)
        assert result["incorrect_group_merges"] == 0
        assert result["false_coordination_assignments"] == 1


    def test_final_outputs_and_integrity(self):
        required = ["architecture_comparison.csv", "pair_model_comparison.csv", "group_evaluation.csv", "computational_performance.csv", "out_of_fold_pair_predictions.csv", "candidate_freeze.json", "artefact_integrity.json", "Phase_3_Coordination_Analysis.ipynb", "PHASE_3_COORDINATION_REPORT.md"]
        for name in required:
            assert (HERE / name).exists(), name
        integrity = json.loads((HERE / "artefact_integrity.json").read_text())
        assert integrity["unchanged"] is True
        pair_rows = pd.read_csv(HERE / "pair_dataset_audit.csv", usecols=["pair_id"])
        assert len(pair_rows) == 44551
