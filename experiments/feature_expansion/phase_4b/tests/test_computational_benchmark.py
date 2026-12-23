import json
import unittest
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parents[1]


class ComputationalBenchmarkTests(unittest.TestCase):
    def test_protocol_predeclares_measurement_policy(self):
        protocol = json.loads((HERE / "reports/phase_4b_3_benchmark_protocol.json").read_text())
        self.assertEqual(protocol["status_at_protocol_write"], "predeclared_before_timing")
        self.assertEqual(protocol["timing"]["standard_measured_repetitions"], 5)
        self.assertEqual(protocol["timing"]["heavy_full_cohort_pair_measured_repetitions"], 3)

    def test_computational_results_have_measured_rows(self):
        frame = pd.read_csv(HERE / "phase_4b_3_computational_performance.csv")
        self.assertTrue({"A_F38_restored", "B_genuine_F12", "C_minimal_abs"}.issubset(set(frame.architecture)))
        self.assertTrue((frame.repetitions >= 3).all())
        self.assertTrue((frame.median_ms >= 0).all())
        self.assertTrue(set(frame[frame.workload == "w299"].measurement_class).issubset({"heavy_full_cohort", "standard"}))

    def test_model_size_and_efficiency_outputs_exist(self):
        sizes = pd.read_csv(HERE / "phase_4b_3_model_size_comparison.csv")
        self.assertEqual(len(sizes[sizes.architecture == "B_genuine_F12"]), 5)
        self.assertEqual(len(sizes[sizes.architecture == "C_minimal_abs"]), 5)
        self.assertTrue((sizes.serialized_model_bytes > 0).all())
        efficiency = pd.read_csv(HERE / "phase_4b_3_performance_efficiency_comparison.csv")
        self.assertTrue({"B_genuine_F12", "C_minimal_abs"}.issubset(set(efficiency.architecture)))


if __name__ == "__main__":
    unittest.main()
