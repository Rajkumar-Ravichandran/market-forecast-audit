import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from market_forecast_audit.cli import _runtime_versions, main
from market_forecast_audit.forecast import Forecast


class RuntimeMetadataTests(unittest.TestCase):
    def test_runtime_versions_record_python_and_installed_core_packages(self):
        versions = _runtime_versions()

        self.assertTrue(versions["python"].startswith("3."))
        self.assertIn("numpy", versions)

    def test_evaluate_cli_records_block_length_sensitivity_configuration(self):
        rows = []
        for day in range(4):
            origin = (datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=day)).isoformat()
            target = (datetime(2025, 1, 2, tzinfo=UTC) + timedelta(days=day)).isoformat()
            for asset in ("AAA", "BBB", "CCC"):
                rows.extend(
                    (
                        Forecast(asset, origin, target, 1, 100, 102, "last-value", 100),
                        Forecast(asset, origin, target, 1, 100, 102, "candidate", 101),
                    )
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline_path = root / "baseline.csv"
            candidate_path = root / "candidate.csv"
            report_path = root / "report.json"
            baseline_path.write_text("placeholder", encoding="utf-8")
            candidate_path.write_text("placeholder", encoding="utf-8")
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "market-audit",
                        "evaluate",
                        str(baseline_path),
                        str(candidate_path),
                        "--report",
                        str(report_path),
                        "--block-length",
                        "2",
                        "--sensitivity-block-lengths",
                        "1",
                        "2",
                        "4",
                        "--resamples",
                        "100",
                    ],
                ),
                patch(
                    "market_forecast_audit.cli.read_forecasts",
                    side_effect=[
                        [row for row in rows if row.model == "last-value"],
                        [row for row in rows if row.model == "candidate"],
                    ],
                ),
                redirect_stdout(StringIO()),
            ):
                main()

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["schema_version"], 2)
            self.assertEqual(report["config"]["sensitivity_block_lengths"], [1, 2, 4])
            candidate = report["paired_comparisons"]["candidate"]
            self.assertTrue(candidate["panel_coverage"]["complete_match"])
            self.assertTrue(candidate["panel_coverage"]["by_horizon"]["1"]["complete_match"])
            self.assertEqual(set(candidate["mae_delta_ci_sensitivity"]), {"1", "2", "4"})
            self.assertEqual(candidate["by_horizon"]["1"]["status"], "evaluated")
            self.assertEqual(
                set(candidate["by_horizon"]["1"]["mae_delta_ci_sensitivity"]),
                {"1", "2", "4"},
            )
            self.assertEqual(candidate["mae_delta_ci_sensitivity"]["2"], candidate["mae_delta_ci"])


if __name__ == "__main__":
    unittest.main()
