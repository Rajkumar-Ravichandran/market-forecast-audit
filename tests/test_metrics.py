import unittest
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

from market_forecast_audit.forecast import Forecast
from market_forecast_audit.metrics import evaluate_forecasts


class ForecastEvaluationTests(unittest.TestCase):
    def forecasts(self, dates=8, start=None):
        rows = []
        start = start or datetime(2025, 1, 1, tzinfo=UTC)
        actual_factors = (1.10, 1.00, 0.90)
        predicted_factors = (1.09, 1.01, 0.91)
        for day in range(dates):
            origin = (start + timedelta(days=day)).isoformat()
            target = (start + timedelta(days=day + 1)).isoformat()
            for asset_index, asset in enumerate(("AAA", "BBB", "CCC")):
                actual = 100 * actual_factors[asset_index]
                rows.append(Forecast(asset, origin, target, 1, 100, actual, "last-value", 100))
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

    def multiple_candidate_forecasts(self, dates=12):
        rows = []
        start = datetime(2025, 1, 1, tzinfo=UTC)
        for day in range(dates):
            origin = start + timedelta(days=day)
            for horizon in (1, 5):
                target = origin + timedelta(days=horizon)
                actual = 100 + day + horizon * 0.3
                offset_a = 0.1 if day % 2 == 0 else 0.6
                offset_b = 0.2 if day % 3 else 0.8
                for model, predicted in (
                    ("last-value", 100 + day),
                    ("candidate-a", actual + offset_a),
                    ("candidate-b", actual + offset_b),
                ):
                    rows.append(
                        Forecast(
                            "AAA",
                            origin.isoformat(),
                            target.isoformat(),
                            horizon,
                            100 + day,
                            actual,
                            model,
                            predicted,
                        )
                    )
        return rows

    def test_reports_return_metrics_rank_ic_and_paired_uncertainty(self):
        report = evaluate_forecasts(self.forecasts(), resamples=200, seed=17)

        candidate = report["models"]["candidate"]
        self.assertEqual(candidate["forecast_count"], 24)
        self.assertAlmostEqual(candidate["mean_cross_sectional_rank_ic"], 1.0)
        self.assertEqual(candidate["rank_ic_panel_count"], 8)
        rank_ic_interval = candidate["mean_cross_sectional_rank_ic_ci"]
        self.assertEqual(rank_ic_interval["status"], "evaluated")
        self.assertEqual(rank_ic_interval["mean"], candidate["mean_cross_sectional_rank_ic"])
        self.assertEqual(rank_ic_interval["date_count"], 8)
        self.assertEqual(rank_ic_interval["panel_count"], 8)
        self.assertLessEqual(rank_ic_interval["lower"], rank_ic_interval["mean"])
        self.assertGreaterEqual(rank_ic_interval["upper"], rank_ic_interval["mean"])
        interval = report["paired_comparisons"]["candidate"]["mae_delta_ci"]
        self.assertLess(interval["mean_delta"], 0)
        self.assertLessEqual(interval["lower"], interval["mean_delta"])
        self.assertGreaterEqual(interval["upper"], interval["mean_delta"])
        self.assertEqual(interval["date_count"], 8)
        self.assertEqual(
            report["paired_comparisons"]["candidate"]["panel_coverage"],
            {
                "baseline_forecasts": 24,
                "candidate_forecasts": 24,
                "paired_forecasts": 24,
                "baseline_only_forecasts": 0,
                "candidate_only_forecasts": 0,
                "complete_match": True,
                "by_horizon": {
                    "1": {
                        "baseline_forecasts": 24,
                        "candidate_forecasts": 24,
                        "paired_forecasts": 24,
                        "baseline_only_forecasts": 0,
                        "candidate_only_forecasts": 0,
                        "complete_match": True,
                    }
                },
            },
        )

        slices = report["slice_metrics"]["candidate"]
        self.assertEqual(slices["by_asset"]["AAA"]["forecast_count"], 8)
        self.assertEqual(slices["by_horizon"]["1"]["forecast_count"], 24)
        self.assertEqual(slices["by_target_year"]["2025"]["forecast_count"], 24)
        dispersion = slices["by_cross_sectional_dispersion"]
        self.assertEqual(sum(group["rank_ic_panel_count"] for group in dispersion.values()), 8)
        self.assertEqual(set(dispersion), {"low", "middle", "high"})

    def test_selection_adjustment_covers_model_and_horizon_choices(self):
        report = evaluate_forecasts(self.multiple_candidate_forecasts(), resamples=2_000, seed=29)

        selection = report["selection_adjustment"]
        self.assertEqual(
            selection["method"],
            "Bonferroni-corrected circular date-block bootstrap percentiles",
        )
        self.assertEqual(selection["overall_model_family"]["status"], "evaluated")
        self.assertEqual(selection["overall_model_family"]["comparison_count"], 2)
        self.assertEqual(selection["candidate_by_horizon_family"]["status"], "evaluated")
        self.assertEqual(selection["candidate_by_horizon_family"]["comparison_count"], 4)

        for model_name in ("candidate-a", "candidate-b"):
            comparison = report["paired_comparisons"][model_name]
            pointwise = comparison["mae_delta_ci"]
            adjusted = comparison["selection_adjusted_mae_delta_ci"]
            self.assertLessEqual(adjusted["lower"], pointwise["lower"])
            self.assertGreaterEqual(adjusted["upper"], pointwise["upper"])
            self.assertEqual(adjusted["family_comparison_count"], 2)
            for horizon in ("1", "5"):
                pointwise = comparison["by_horizon"][horizon]["mae_delta_ci"]
                adjusted = comparison["by_horizon"][horizon]["selection_adjusted_mae_delta_ci"]
                self.assertLessEqual(adjusted["lower"], pointwise["lower"])
                self.assertGreaterEqual(adjusted["upper"], pointwise["upper"])
                self.assertEqual(adjusted["family_comparison_count"], 4)

    def test_selection_adjustment_reports_when_bootstrap_tail_is_too_small(self):
        report = evaluate_forecasts(self.multiple_candidate_forecasts(), resamples=100, seed=29)

        selection = report["selection_adjustment"]
        self.assertEqual(selection["overall_model_family"]["status"], "insufficient_resamples")
        self.assertEqual(
            selection["candidate_by_horizon_family"]["status"], "insufficient_resamples"
        )
        for comparison in report["paired_comparisons"].values():
            self.assertNotIn("selection_adjusted_mae_delta_ci", comparison)
            for horizon in comparison["by_horizon"].values():
                self.assertNotIn("selection_adjusted_mae_delta_ci", horizon)

    def test_bootstrap_keeps_intraday_forecasts_in_one_calendar_date_cluster(self):
        rows = []
        start = datetime(2025, 1, 1, tzinfo=UTC)
        for day in range(2):
            for hour in range(3):
                target = start + timedelta(days=day, hours=hour + 1)
                origin = target - timedelta(hours=1)
                for model, predicted in (("last-value", 100), ("candidate", 101)):
                    rows.append(
                        Forecast(
                            "AAA",
                            origin.isoformat(),
                            target.isoformat(),
                            1,
                            100,
                            102,
                            model,
                            predicted,
                        )
                    )

        report = evaluate_forecasts(rows, resamples=100, seed=17)

        comparison = report["paired_comparisons"]["candidate"]
        self.assertEqual(comparison["mae_delta_ci"]["date_count"], 2)
        self.assertEqual(comparison["by_horizon"]["1"]["target_date_count"], 2)

    def test_rank_ic_interval_resamples_all_horizon_panels_by_target_date(self):
        rows = []
        start = datetime(2025, 1, 1, tzinfo=UTC)
        actual_factors = (1.1, 1.0, 0.9)
        for day in range(4):
            horizons = (1, 2) if day == 0 else (1,)
            for horizon in horizons:
                target = start + timedelta(days=day + 1)
                origin = target - timedelta(days=horizon)
                reverse = horizon == 2
                candidate_factors = actual_factors[::-1] if reverse else actual_factors
                for asset, actual_factor, predicted_factor in zip(
                    ("AAA", "BBB", "CCC"), actual_factors, candidate_factors, strict=True
                ):
                    rows.append(
                        Forecast(
                            asset,
                            origin.isoformat(),
                            target.isoformat(),
                            horizon,
                            100,
                            100 * actual_factor,
                            "last-value",
                            100,
                        )
                    )
                    rows.append(
                        Forecast(
                            asset,
                            origin.isoformat(),
                            target.isoformat(),
                            horizon,
                            100,
                            100 * actual_factor,
                            "candidate",
                            100 * predicted_factor,
                        )
                    )

        report = evaluate_forecasts(rows, resamples=200, seed=29)
        candidate = report["models"]["candidate"]
        interval = candidate["mean_cross_sectional_rank_ic_ci"]

        self.assertAlmostEqual(candidate["mean_cross_sectional_rank_ic"], 0.6)
        self.assertEqual(interval["date_count"], 4)
        self.assertEqual(interval["panel_count"], 5)
        self.assertEqual(interval["block_length"], 4)
        self.assertAlmostEqual(interval["mean"], 0.6)
        repeated = evaluate_forecasts(rows, resamples=200, seed=29)
        self.assertEqual(
            repeated["models"]["candidate"]["mean_cross_sectional_rank_ic_ci"], interval
        )

    def test_rank_ic_interval_is_not_evaluable_with_one_defined_target_date(self):
        rows = self.forecasts(dates=2)
        first_target = next(row.target_timestamp for row in rows if row.model == "candidate")
        candidate_indices = [
            index
            for index, row in enumerate(rows)
            if row.model == "candidate" and row.target_timestamp == first_target
        ]
        for index in candidate_indices:
            rows[index] = replace(rows[index], predicted_close=100)

        report = evaluate_forecasts(rows, resamples=100)
        interval = report["models"]["candidate"]["mean_cross_sectional_rank_ic_ci"]

        self.assertEqual(interval["status"], "not_evaluable")
        self.assertEqual(interval["date_count"], 1)
        self.assertEqual(interval["panel_count"], 1)
        self.assertNotIn("lower", interval)

    def test_reports_target_year_slices_across_a_calendar_boundary(self):
        start = datetime(2025, 12, 30, tzinfo=UTC)
        report = evaluate_forecasts(self.forecasts(dates=4, start=start), resamples=200, seed=19)

        by_year = report["slice_metrics"]["candidate"]["by_target_year"]
        self.assertIn("2025", by_year)
        self.assertIn("2026", by_year)
        self.assertEqual(sum(group["forecast_count"] for group in by_year.values()), 12)

    def test_rank_ic_groups_equivalent_timestamp_offsets_by_instant(self):
        offsets = {
            "AAA": UTC,
            "BBB": timezone(timedelta(hours=-5)),
            "CCC": timezone(timedelta(hours=1)),
        }
        rows = [
            replace(
                row,
                origin_timestamp=datetime.fromisoformat(row.origin_timestamp)
                .astimezone(offsets[row.asset])
                .isoformat(),
                target_timestamp=datetime.fromisoformat(row.target_timestamp)
                .astimezone(offsets[row.asset])
                .isoformat(),
            )
            if row.model == "candidate"
            else row
            for row in self.forecasts(dates=2)
        ]

        report = evaluate_forecasts(rows, resamples=100)

        self.assertEqual(report["models"]["candidate"]["rank_ic_panel_count"], 2)
        self.assertAlmostEqual(report["models"]["candidate"]["mean_cross_sectional_rank_ic"], 1.0)

    def test_canonicalizes_offsets_before_pairing_and_diagnostic_slices(self):
        local_offset = timezone(timedelta(hours=-5))
        rows = [
            replace(
                row,
                origin_timestamp=datetime.fromisoformat(row.origin_timestamp)
                .astimezone(local_offset)
                .isoformat(),
                target_timestamp=datetime.fromisoformat(row.target_timestamp)
                .astimezone(local_offset)
                .isoformat(),
            )
            if row.model == "candidate"
            else row
            for row in self.forecasts(dates=3)
        ]

        report = evaluate_forecasts(rows, resamples=100)

        comparison = report["paired_comparisons"]["candidate"]
        self.assertTrue(comparison["panel_coverage"]["complete_match"])
        self.assertEqual(comparison["paired_forecasts"], 9)
        self.assertEqual(report["models"]["candidate"]["rank_ic_panel_count"], 3)
        dispersion = report["slice_metrics"]["candidate"]["by_cross_sectional_dispersion"]
        self.assertEqual(set(dispersion), {"low", "middle", "high"})
        self.assertEqual(sum(group["forecast_count"] for group in dispersion.values()), 9)

    def test_rank_ic_does_not_mix_different_horizons_on_the_same_target_date(self):
        rows = []
        actuals = (110, 120, 130)
        for target_day in (10, 11):
            target_time = datetime(2025, 1, target_day, tzinfo=UTC)
            target = target_time.isoformat()
            for horizon, predictions in ((1, actuals), (5, tuple(reversed(actuals)))):
                origin = (target_time - timedelta(days=horizon)).isoformat()
                for asset, actual, predicted in zip(("AAA", "BBB", "CCC"), actuals, predictions):
                    rows.append(
                        Forecast(asset, origin, target, horizon, 100, actual, "last-value", 100)
                    )
                    rows.append(
                        Forecast(
                            asset, origin, target, horizon, 100, actual, "candidate", predicted
                        )
                    )

        report = evaluate_forecasts(rows, resamples=100)

        candidate = report["models"]["candidate"]
        self.assertEqual(candidate["rank_ic_panel_count"], 4)
        self.assertAlmostEqual(candidate["mean_cross_sectional_rank_ic"], 0.0)

    def test_rank_ic_skips_panel_with_duplicate_asset_forecast(self):
        rows = self.forecasts(dates=3)
        duplicate = next(row for row in rows if row.model == "candidate" and row.asset == "AAA")
        rows.append(replace(duplicate, origin_timestamp="2024-12-31T00:00:00+00:00"))

        report = evaluate_forecasts(rows, resamples=100)

        candidate = report["models"]["candidate"]
        self.assertEqual(candidate["rank_ic_panel_count"], 2)
        self.assertEqual(candidate["ambiguous_rank_ic_panel_count"], 1)
        self.assertEqual(report["models"]["last-value"]["ambiguous_rank_ic_panel_count"], 0)

    def test_rejects_mixed_naive_and_timezone_aware_timestamps(self):
        rows = self.forecasts(dates=3)
        rows[0] = replace(
            rows[0],
            origin_timestamp="2025-01-01T00:00:00",
            target_timestamp="2025-01-02T00:00:00",
        )

        with self.assertRaisesRegex(ValueError, "one consistent timezone format"):
            evaluate_forecasts(rows, resamples=100)

    def test_rejects_incompatible_timezone_modes_within_a_forecast(self):
        rows = self.forecasts(dates=3)
        rows[0] = replace(
            rows[0],
            origin_timestamp="2025-01-01T00:00:00+00:00",
            target_timestamp="2025-01-02T00:00:00",
        )

        with self.assertRaisesRegex(ValueError, "compatible timezone formats"):
            evaluate_forecasts(rows, resamples=100)

    def test_bootstrap_is_reproducible_for_a_fixed_seed(self):
        first = evaluate_forecasts(self.forecasts(), resamples=250, seed=33)
        second = evaluate_forecasts(self.forecasts(), resamples=250, seed=33)

        self.assertEqual(first["paired_comparisons"], second["paired_comparisons"])

    def test_reports_block_length_sensitivity_with_the_primary_interval(self):
        report = evaluate_forecasts(
            self.forecasts(),
            block_length=4,
            sensitivity_block_lengths=(1, 2, 4, 8),
            resamples=200,
            seed=23,
        )

        comparison = report["paired_comparisons"]["candidate"]
        sensitivity = comparison["mae_delta_ci_sensitivity"]
        self.assertEqual(set(sensitivity), {"1", "2", "4", "8"})
        self.assertEqual(sensitivity["4"], comparison["mae_delta_ci"])
        self.assertEqual(
            comparison["by_horizon"]["1"]["mae_delta_ci_sensitivity"]["4"],
            comparison["by_horizon"]["1"]["mae_delta_ci"],
        )
        for interval in sensitivity.values():
            self.assertEqual(interval["date_count"], 8)
            self.assertLessEqual(interval["lower"], interval["mean_delta"])
            self.assertGreaterEqual(interval["upper"], interval["mean_delta"])

    def test_reports_paired_uncertainty_separately_for_each_horizon(self):
        rows = []
        start = datetime(2025, 1, 1, tzinfo=UTC)
        for day in range(8):
            target = (start + timedelta(days=day + 5)).isoformat()
            for horizon, origin_offset, candidate_price in ((1, 4, 110), (5, 0, 130)):
                origin = (start + timedelta(days=day + origin_offset)).isoformat()
                for model, predicted in (("last-value", 100), ("candidate", candidate_price)):
                    rows.append(
                        Forecast("AAA", origin, target, horizon, 100, 110, model, predicted)
                    )

        report = evaluate_forecasts(rows, resamples=200, seed=41)
        comparison = report["paired_comparisons"]["candidate"]
        short_horizon = comparison["by_horizon"]["1"]
        long_horizon = comparison["by_horizon"]["5"]

        self.assertEqual(short_horizon["status"], "evaluated")
        self.assertEqual(short_horizon["paired_forecasts"], 8)
        self.assertEqual(short_horizon["target_date_count"], 8)
        self.assertLess(short_horizon["mae_delta_ci"]["mean_delta"], 0)
        self.assertEqual(long_horizon["status"], "evaluated")
        self.assertEqual(long_horizon["paired_forecasts"], 8)
        self.assertGreater(long_horizon["mae_delta_ci"]["mean_delta"], 0)

    def test_horizon_with_one_target_date_is_reported_as_not_evaluable(self):
        rows = self.forecasts(dates=4)
        rows = [
            Forecast(
                row.asset,
                row.origin_timestamp,
                row.target_timestamp,
                5 if row.origin_timestamp.startswith("2025-01-01") else 1,
                row.origin_close,
                row.actual_close,
                row.model,
                row.predicted_close,
            )
            for row in rows
        ]

        report = evaluate_forecasts(rows, resamples=100, seed=43)
        horizon_five = report["paired_comparisons"]["candidate"]["by_horizon"]["5"]

        self.assertEqual(horizon_five["status"], "not_evaluable")
        self.assertEqual(horizon_five["target_date_count"], 1)
        self.assertNotIn("mae_delta_ci", horizon_five)

    def test_rejects_invalid_or_duplicate_sensitivity_block_lengths(self):
        for lengths in ((0,), (1, 1), (True,)):
            with (
                self.subTest(lengths=lengths),
                self.assertRaisesRegex(ValueError, "sensitivity block lengths"),
            ):
                evaluate_forecasts(
                    self.forecasts(),
                    sensitivity_block_lengths=lengths,
                    resamples=100,
                )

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

    def test_reports_incomplete_candidate_panel_without_hiding_rows(self):
        rows = self.forecasts()
        removed = next(index for index, row in enumerate(rows) if row.model == "candidate")
        rows.pop(removed)

        report = evaluate_forecasts(rows, resamples=100)

        coverage = report["paired_comparisons"]["candidate"]["panel_coverage"]
        self.assertEqual(coverage["baseline_forecasts"], 24)
        self.assertEqual(coverage["candidate_forecasts"], 23)
        self.assertEqual(coverage["paired_forecasts"], 23)
        self.assertEqual(coverage["baseline_only_forecasts"], 1)
        self.assertEqual(coverage["candidate_only_forecasts"], 0)
        self.assertFalse(coverage["complete_match"])
        self.assertEqual(report["models"]["candidate"]["forecast_count"], 23)
        self.assertEqual(
            coverage["by_horizon"]["1"],
            {
                "baseline_forecasts": 24,
                "candidate_forecasts": 23,
                "paired_forecasts": 23,
                "baseline_only_forecasts": 1,
                "candidate_only_forecasts": 0,
                "complete_match": False,
            },
        )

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
            evaluate_forecasts(
                [row, Forecast("AAA", "2025-01-01", "2025-01-02", 1, 100, 99, "last-value", 100)]
            )


if __name__ == "__main__":
    unittest.main()
