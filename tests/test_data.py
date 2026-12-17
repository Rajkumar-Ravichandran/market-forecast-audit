import csv
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from market_forecast_audit.data import load_bars


class PriceCsvValidationTests(unittest.TestCase):
    def write_rows(self, rows, columns=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "prices.csv"
        fields = columns or ("timestamp", "asset", "open", "high", "low", "close", "volume")
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return path

    @staticmethod
    def row(timestamp="2025-01-01T00:00:00Z", asset="AAA", **updates):
        row = {
            "timestamp": timestamp,
            "asset": asset,
            "open": "10",
            "high": "11",
            "low": "9",
            "close": "10.5",
            "volume": "100",
        }
        row.update(updates)
        return row

    def test_loads_sorted_rows_and_normalizes_offsets_to_utc(self):
        path = self.write_rows(
            [
                self.row("2025-01-01T01:00:00+01:00"),
                self.row("2025-01-02T00:00:00Z"),
            ]
        )

        bars = load_bars(path)

        self.assertEqual(len(bars), 2)
        self.assertEqual(bars[0].timestamp, datetime(2025, 1, 1, tzinfo=UTC))
        self.assertEqual(bars[0].close, 10.5)

    def test_requires_all_columns_and_at_least_one_data_row(self):
        missing_column = self.write_rows([self.row()], columns=("timestamp", "asset"))
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            load_bars(missing_column)
        empty = self.write_rows([])
        with self.assertRaisesRegex(ValueError, "at least one"):
            load_bars(empty)

    def test_rejects_duplicate_headers_and_extra_row_values(self):
        duplicate = self.write_rows(
            [self.row()],
            columns=("timestamp", "asset", "open", "open", "high", "low", "close", "volume"),
        )
        with self.assertRaisesRegex(ValueError, "duplicate columns: open"):
            load_bars(duplicate)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prices.csv"
            path.write_text(
                "timestamp,asset,open,high,low,close,volume\n"
                "2025-01-01T00:00:00Z,AAA,10,11,9,10.5,100,unexpected\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "more values than header columns"):
                load_bars(path)

    def test_rejects_duplicate_asset_timestamp(self):
        row = self.row()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_bars(self.write_rows([row, row]))

    def test_rejects_unsorted_assets_or_timestamps(self):
        with self.assertRaisesRegex(ValueError, "sorted"):
            load_bars(self.write_rows([self.row("2025-01-02T00:00:00Z"), self.row()]))
        with self.assertRaisesRegex(ValueError, "sorted"):
            load_bars(self.write_rows([self.row(asset="BBB"), self.row(asset="AAA")]))

    def test_rejects_mixed_timezone_modes(self):
        rows = [self.row("2025-01-01T00:00:00Z"), self.row("2025-01-02T00:00:00")]
        with self.assertRaisesRegex(ValueError, "one consistent timezone"):
            load_bars(self.write_rows(rows))

    def test_rejects_invalid_price_volume_and_ohlc_relationships(self):
        cases = (
            ("open", "nan", "finite"),
            ("close", "0", "positive"),
            ("volume", "-1", "non-negative"),
            ("high", "10", "high must contain"),
            ("low", "10.75", "low must contain"),
        )
        for column, value, error in cases:
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, error):
                load_bars(self.write_rows([self.row(**{column: value})]))

    def test_rejects_empty_asset_and_invalid_timestamp(self):
        with self.assertRaisesRegex(ValueError, "asset must not be empty"):
            load_bars(self.write_rows([self.row(asset=" ")]))
        with self.assertRaisesRegex(ValueError, "invalid value"):
            load_bars(self.write_rows([self.row("yesterday")]))


if __name__ == "__main__":
    unittest.main()
