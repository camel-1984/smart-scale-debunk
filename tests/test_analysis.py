from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from analysis import analyze_experiment, read_measurements, run


class AnalysisTest(TestCase):
    def test_experiment_uses_demo_slope_without_measurements(self):
        result = analyze_experiment(None)
        self.assertEqual(result["slope_source"], "demo_assumption")
        self.assertEqual(result["observed_body_fat_change_pp"], 0.8)
        self.assertEqual(result["predicted_body_fat_change_pp"], 0.75)
        self.assertEqual(result["absolute_delta_error_pp"], 0.05)
        self.assertIsNone(result["outside_measurement_weight_range"])

    def test_holdout_uses_only_earlier_measurements_for_training(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.csv"
            rows = [
                f"{order},{70 + order},{20 + 0.5 * order + (4 if order >= 8 else 0)}"
                for order in reversed(range(10))
            ]
            path.write_text("order,weight_kg,body_fat_pct\n" + "\n".join(rows), encoding="utf-8")
            result = run(path)

        holdout = result["measurements"]["chronological_holdout"]
        self.assertEqual(holdout["first_test_order"], 8)
        self.assertAlmostEqual(holdout["linear_regression"]["mae_pp"], 4)
        self.assertAlmostEqual(holdout["training_mean_baseline"]["mae_pp"], 6.5)
        self.assertEqual(result["experiment"]["slope_source"], "fitted_measurements")
        self.assertFalse(result["experiment"]["outside_measurement_weight_range"])

    def test_duplicate_order_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.csv"
            path.write_text(
                "order,weight_kg,body_fat_pct\n1,70,20\n1,71,21\n2,72,22\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "уникальными"):
                read_measurements(path)
