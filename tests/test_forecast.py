import csv
import tempfile
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from market_forecast_audit.data import PriceBar
from market_forecast_audit.forecast import (
    FORECAST_COLUMNS,
    baseline_forecasts,
    read_forecasts,
    write_forecasts,
)


class BaselineForecastTests(unittest.TestCase):
    def bars(self, count=40):
        start = datetime(2024, 1, 1, tzinfo=UTC)
        return [
            PriceBar(start + timedelta(days=index), "AAA", 100 + index, 101 + index,
                     99 + index, 100 + index, 1000)
            for index in range(count)
        ]

    def test_forecasts_use_only_prior_rows_and_observe_the_requested_horizon(self):
        original = self.bars()
        forecasts = baseline_forecasts(original, lookback=5, horizon=3)
        first_last_value = next(row for row in forecasts if row.model == "last-value")

        self.assertEqual(first_last_value.origin_close, 104)
        self.assertEqual(first_last_value.actual_close, 107)
        self.assertEqual(
            first_last_value.target_timestamp,
            original[7].timestamp.isoformat(),
        )
        changed = original.copy()
        changed[10] = PriceBar(
            changed[10].timestamp, "AAA", 1, 2, 0.5, 1.5, 1
        )
        changed_forecasts = baseline_forecasts(changed, lookback=5, horizon=3)
        before_change = [row for row in forecasts if row.origin_timestamp < changed[10].timestamp.isoformat()]
        changed_before = [row for row in changed_forecasts if row.origin_timestamp < changed[10].timestamp.isoformat()]
        self.assertEqual(
            [row.predicted_close for row in before_change],
            [row.predicted_close for row in changed_before],
        )

    def test_rejects_invalid_windows_and_short_series(self):
        for lookback, horizon in ((1, 1), (5, 0), (True, 1), (5, True)):
            with self.subTest(lookback=lookback, horizon=horizon), self.assertRaises(ValueError):
                baseline_forecasts(self.bars(), lookback=lookback, horizon=horizon)
        with self.assertRaisesRegex(ValueError, "not enough rows"):
            baseline_forecasts(self.bars(5), lookback=5, horizon=1)

    def test_stride_and_evaluation_window_select_target_dates(self):
        bars = self.bars(40)
        forecasts = baseline_forecasts(
            bars,
            lookback=5,
            horizon=2,
            stride=3,
            evaluation_start=bars[12].timestamp.date(),
            evaluation_end=bars[24].timestamp.date(),
        )
        last_value = [row for row in forecasts if row.model == "last-value"]

        self.assertEqual(len(last_value), 5)
        self.assertEqual(last_value[0].target_timestamp, bars[12].timestamp.isoformat())
        self.assertEqual(last_value[-1].target_timestamp, bars[24].timestamp.isoformat())
        with self.assertRaisesRegex(ValueError, "must not be after"):
            baseline_forecasts(
                bars,
                evaluation_start=date(2025, 1, 5),
                evaluation_end=date(2025, 1, 1),
            )

    def test_round_trips_forecast_csv(self):
        forecasts = baseline_forecasts(self.bars(12), lookback=5, horizon=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forecasts.csv"
            write_forecasts(path, forecasts)
            self.assertEqual(read_forecasts(path), forecasts)

    def test_rejects_invalid_external_forecast_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forecasts.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("asset", "origin_timestamp", "target_timestamp", "horizon", "origin_close", "actual_close", "model", "predicted_close"))
                writer.writerow(("AAA", "2025-01-02", "2025-01-01", 1, 10, 11, "x", 11))
            with self.assertRaisesRegex(ValueError, "target_timestamp must be after"):
                read_forecasts(path)

    def test_rejects_duplicate_headers_and_extra_row_values(self):
        header = "asset,origin_timestamp,target_timestamp,horizon,origin_close,actual_close,model,predicted_close"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forecasts.csv"
            path.write_text(
                "asset,origin_timestamp,target_timestamp,horizon,origin_close,actual_close,model,predicted_close,predicted_close\n"
                "AAA,2025-01-01T00:00:00Z,2025-01-02T00:00:00Z,1,10,11,x,11,12\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate columns: predicted_close"):
                read_forecasts(path)

            path.write_text(
                header + "\nAAA,2025-01-01T00:00:00Z,2025-01-02T00:00:00Z,1,10,11,x,11,extra\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "more values than header columns"):
                read_forecasts(path)

    def test_rejects_mixed_naive_and_timezone_aware_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forecasts.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(FORECAST_COLUMNS)
                writer.writerow(
                    (
                        "AAA",
                        "2025-01-01T00:00:00+00:00",
                        "2025-01-02T00:00:00+00:00",
                        1,
                        100,
                        101,
                        "last-value",
                        100,
                    )
                )
                writer.writerow(
                    (
                        "BBB",
                        "2025-01-01T00:00:00",
                        "2025-01-02T00:00:00",
                        1,
                        100,
                        101,
                        "last-value",
                        100,
                    )
                )

            with self.assertRaisesRegex(ValueError, "one consistent timezone format"):
                read_forecasts(path)

    def test_rejects_mixed_timezone_formats_within_a_forecast_row(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forecasts.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(FORECAST_COLUMNS)
                writer.writerow(
                    (
                        "AAA",
                        "2025-01-01T00:00:00+00:00",
                        "2025-01-02T00:00:00",
                        1,
                        100,
                        101,
                        "last-value",
                        100,
                    )
                )

            with self.assertRaisesRegex(ValueError, "compatible timezone formats"):
                read_forecasts(path)


if __name__ == "__main__":
    unittest.main()
