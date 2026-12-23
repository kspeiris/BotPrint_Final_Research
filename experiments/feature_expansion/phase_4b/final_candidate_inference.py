"""Isolated inference for the Phase 4B.4 frozen-for-validation B/C models."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from canonical_feature_transform import CONTRACTS, contract_hash, transform_pair  # noqa: E402
from phase4b3_common import batch_transform, selective_f12  # noqa: E402
from phase4b4_common import FROZEN_STATUS, MODELS  # noqa: E402


class FinalCandidateInference:
    """Pure local inference object; it has no backend or dashboard side effects."""

    def __init__(self, candidate: str, model_path: Path | None = None):
        if candidate not in {"B_genuine_F12", "C_minimal_abs"}:
            raise ValueError("Phase 4B.4 inference supports only final corrected B/C models")
        self.candidate = candidate
        self.contract_key = "B" if candidate.startswith("B") else "C"
        self.contract = CONTRACTS[self.contract_key]
        self.path = model_path or (MODELS / f"{candidate}.joblib")
        self.artifact = joblib.load(self.path)
        self._validate_artifact()
        self.model = self.artifact["model"]
        self.columns = list(self.artifact["feature_columns"])
        self.threshold = float(self.artifact["threshold"])

    def _validate_artifact(self) -> None:
        if self.artifact.get("status") != FROZEN_STATUS:
            raise ValueError("model is not marked frozen_for_fresh_independent_validation_not_for_deployment")
        if self.artifact.get("contract_hash") != contract_hash(self.contract):
            raise ValueError("incompatible feature contract hash")
        expected = [f"{self.contract_key}__{name}" for name in self.contract["pair_inputs"]]
        if self.artifact.get("feature_columns") != expected:
            raise ValueError("incompatible feature column order")
        classes = np.asarray(self.artifact["model"].classes_)
        if 1 not in classes:
            raise ValueError("model has no positive class 1")

    def _eligible_matrix(self, matrix: np.ndarray) -> tuple[bool, list[str]]:
        if matrix.ndim != 2 or matrix.shape[1] != len(self.columns):
            return False, ["pair_input_shape"]
        missing = [name for index, name in enumerate(self.columns) if not np.isfinite(matrix[0, index])]
        return not missing, missing

    def classify_pair(self, left: Mapping[str, Any], right: Mapping[str, Any], left_session_id: str = "", right_session_id: str = "") -> dict[str, Any]:
        try:
            values = transform_pair(left, right, self.contract)
        except (KeyError, ValueError) as exc:
            return self._unavailable(left_session_id, right_session_id, str(exc))
        matrix = np.asarray([[values[name] for name in self.contract["pair_inputs"]]], dtype=np.float64)
        eligible, missing = self._eligible_matrix(matrix)
        if not eligible:
            return self._unavailable(left_session_id, right_session_id, "nonfinite required pair inputs", missing)
        frame = pd.DataFrame(matrix, columns=self.columns, dtype=np.float64)
        probabilities = self.model.predict_proba(frame)
        positive_index = int(np.flatnonzero(np.asarray(self.model.classes_) == 1)[0])
        probability = float(probabilities[0, positive_index])
        return self._result(left_session_id, right_session_id, probability, eligible=True, missing=[])

    def classify_batch(self, endpoints: Sequence[Mapping[str, Any]], pairs: Sequence[tuple[int, int]]) -> list[dict[str, Any]]:
        matrix = batch_transform(list(endpoints), list(pairs), self.contract)
        if len(matrix) == 0:
            return []
        frame = pd.DataFrame(matrix, columns=self.columns, dtype=np.float64)
        probabilities = np.full(len(matrix), np.nan, dtype=float)
        positive_index = int(np.flatnonzero(np.asarray(self.model.classes_) == 1)[0])
        complete = np.isfinite(matrix).all(axis=1)
        if complete.any():
            probabilities[complete] = self.model.predict_proba(frame.loc[complete]).astype(float)[:, positive_index]
        results = []
        for index, (left_index, right_index) in enumerate(pairs):
            missing = [name for col, name in enumerate(self.columns) if not np.isfinite(matrix[index, col])]
            if complete[index]:
                results.append(self._result(str(left_index), str(right_index), float(probabilities[index]), True, []))
            else:
                results.append(self._unavailable(str(left_index), str(right_index), "nonfinite required pair inputs", missing))
        return results

    def classify_events(self, left_rows: list[dict[str, Any]], right_rows: list[dict[str, Any]], left_metadata: Mapping[str, Any] | None = None, right_metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        left_metadata = left_metadata or {}; right_metadata = right_metadata or {}
        if not left_rows or not right_rows:
            return self._unavailable(str(left_metadata.get("session_id", "")), str(right_metadata.get("session_id", "")), "empty session event rows")
        left = selective_f12(left_rows); right = selective_f12(right_rows)
        return self.classify_pair(left, right, str(left_metadata.get("session_id", "")), str(right_metadata.get("session_id", "")))

    def _result(self, left_id: str, right_id: str, probability: float, eligible: bool, missing: list[str]) -> dict[str, Any]:
        ordered = sorted((str(left_id), str(right_id)))
        return {"candidate": self.candidate, "left_session_id": ordered[0], "right_session_id": ordered[1], "eligible": bool(eligible), "probability_class_1": float(probability), "threshold": self.threshold, "prediction": int(float(probability) >= self.threshold), "positive_class": 1, "contract_hash": self.artifact["contract_hash"], "missing_features": list(missing)}

    @staticmethod
    def _unavailable(left_id: str, right_id: str, reason: str, missing: list[str] | None = None) -> dict[str, Any]:
        ordered = sorted((str(left_id), str(right_id)))
        return {"candidate": "unavailable", "left_session_id": ordered[0], "right_session_id": ordered[1], "eligible": False, "probability_class_1": None, "threshold": None, "prediction": None, "positive_class": 1, "missing_features": list(missing or []), "unavailable_reason": reason}


def load(candidate: str) -> FinalCandidateInference:
    return FinalCandidateInference(candidate)


if __name__ == "__main__":
    print("Final inference module loaded; no external service integration performed.")
