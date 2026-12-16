import unittest
from datetime import datetime, timedelta, timezone

from market_forecast_audit.forecast import Forecast
from market_forecast_audit.metrics import evaluate_forecasts


class ForecastEvaluationTests(unittest.TestCase):
    def forecasts(self, dates=8):
        rows = []
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        actual_factors = (1.10, 1.00, 0.90)
        predicted_factors = (1.09, 1.01, 0.91)
        for day in range(dates):
            origin = (start + timedelta(days=day)).isoformat()
            target = (start + timedelta(days=day + 1)).isoformat()
            for asset_index, asset in enumerate(("AAA", "BBB", "CCC")):
                actual = 100 * actual_factors[asset_index]
                rows.append(
                    Forecast(asset, origin, target, 1, 100, actual, "last-value", 100)
                )
                rows.append(
                    Forecast(
                        asset,
                        origin,
                        target,
                        1,
                        100,
                        actual,
                        "candidate",
                        100 * predicted_factors[asset_index],
                    )
                )
        return rows

    def test_reports_return_metrics_rank_ic_and_paired_uncertainty(self):
        report = evaluate_forecasts(self.forecasts(), resamples=200, seed=17)

        candidate = report["models"]["candidate"]
        self.assertEqual(candidate["forecast_count"], 24)
        self.assertAlmostEqual(candidate["mean_cross_sectional_rank_ic"], 1.0)
        self.assertEqual(candidate["rank_ic_date_count"], 8)
        interval = report["paired_comparisons"]["candidate"]["mae_delta_ci"]
        self.assertLess(interval["mean_delta"], 0)
        self.assertLessEqual(interval["lower"], interval["mean_delta"])
        self.assertGreaterEqual(interval["upper"], interval["mean_delta"])
        self.assertEqual(interval["date_count"], 8)

    def test_bootstrap_is_reproducible_for_a_fixed_seed(self):
        first = evaluate_forecasts(self.forecasts(), resamples=250, seed=33)
        second = evaluate_forecasts(self.forecasts(), resamples=250, seed=33)

        self.assertEqual(first["paired_comparisons"], second["paired_comparisons"])

    def test_rejects_missing_baseline_and_too_few_bootstrap_dates(self):
        with self.assertRaisesRegex(ValueError, "baseline model"):
            evaluate_forecasts(self.forecasts(), baseline_name="missing")
        with self.assertRaisesRegex(ValueError, "at least two target dates"):
            evaluate_forecasts(self.forecasts(dates=1), resamples=100)

    def test_rejects_duplicate_model_forecasts(self):
        rows = self.forecasts()
        rows.append(rows[0])
        with self.assertRaisesRegex(ValueError, "duplicate model forecast"):
            evaluate_forecasts(rows, resamples=100)

    def test_rejects_pairing_rows_with_different_actuals(self):
        rows = self.forecasts()
        candidate_index = next(index for index, row in enumerate(rows) if row.model == "candidate")
        row = rows[candidate_index]
        rows[candidate_index] = Forecast(
            row.asset,
            row.origin_timestamp,
            row.target_timestamp,
            row.horizon,
            row.origin_close,
            row.actual_close + 1,
            row.model,
            row.predicted_close,
        )
        with self.assertRaisesRegex(ValueError, "actual or origin prices differ"):
            evaluate_forecasts(rows, resamples=100)

    def test_rejects_non_positive_forecast_prices(self):
        row = Forecast("AAA", "2025-01-01", "2025-01-02", 1, 100, 99, "x", 0)
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            evaluate_forecasts([row, Forecast("AAA", "2025-01-01", "2025-01-02", 1, 100, 99, "last-value", 100)])


if __name__ == "__main__":
    unittest.main()
