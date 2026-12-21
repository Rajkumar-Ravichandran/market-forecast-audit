import unittest
import xml.etree.ElementTree as ET

from market_forecast_audit.visualization import render_audit_svg


class AuditSvgTests(unittest.TestCase):
    def test_renders_valid_svg_with_metric_and_interval_labels(self):
        report = {
            "baseline": "last-value",
            "models": {
                "last-value": {"log_return_mae": 0.05},
                "model <candidate>": {"log_return_mae": 0.07},
            },
            "paired_comparisons": {
                "model <candidate>": {
                    "mae_delta_ci": {"lower": 0.01, "mean_delta": 0.02, "upper": 0.03}
                }
            },
            "slice_metrics": {
                "model <candidate>": {"by_horizon": {"5": {}}}
            },
        }

        svg = render_audit_svg(report)
        root = ET.fromstring(svg)

        self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
        self.assertIn("Forecast accuracy comparison", svg)
        self.assertNotIn("simple baselines and Kronos", svg)
        self.assertIn("5-step horizon", svg)
        self.assertIn("model &lt;candidate&gt;", svg)
        self.assertIn("same as baseline", svg)
        self.assertIn("horizon-specific results", svg)
        self.assertIn("pointwise paired bootstrap intervals", svg)
        self.assertIn("cx=\"971.6\"", svg)

    def test_uses_selection_adjusted_intervals_when_the_family_is_evaluated(self):
        report = {
            "baseline": "last-value",
            "models": {
                "last-value": {"log_return_mae": 0.05},
                "candidate-a": {"log_return_mae": 0.04},
                "candidate-b": {"log_return_mae": 0.06},
            },
            "paired_comparisons": {
                "candidate-a": {
                    "mae_delta_ci": {"lower": -0.02, "mean_delta": -0.01, "upper": 0.0},
                    "selection_adjusted_mae_delta_ci": {
                        "lower": -0.08,
                        "mean_delta": -0.01,
                        "upper": 0.06,
                    },
                },
                "candidate-b": {
                    "mae_delta_ci": {"lower": 0.01, "mean_delta": 0.02, "upper": 0.03},
                    "selection_adjusted_mae_delta_ci": {
                        "lower": -0.04,
                        "mean_delta": 0.02,
                        "upper": 0.08,
                    },
                },
            },
            "selection_adjustment": {
                "overall_model_family": {"status": "evaluated"},
            },
            "slice_metrics": {
                "candidate-a": {"by_horizon": {"1": {}}},
                "candidate-b": {"by_horizon": {"1": {}}},
            },
        }

        svg = render_audit_svg(report)

        self.assertIn("Bonferroni-adjusted 95% familywise intervals", svg)
        self.assertNotIn("pointwise paired bootstrap intervals", svg)

    def test_rejects_invalid_metric_and_interval(self):
        with self.assertRaisesRegex(ValueError, "finite, non-negative MAE"):
            render_audit_svg({"baseline": "x", "models": {"x": {"log_return_mae": float("nan")}}})

        invalid_interval_report = {
            "baseline": "x",
            "models": {"x": {"log_return_mae": 0.1}},
            "paired_comparisons": {
                "y": {"mae_delta_ci": {"lower": 0.2, "mean_delta": 0.1, "upper": 0.3}}
            },
        }
        with self.assertRaisesRegex(ValueError, "invalid paired MAE interval"):
            render_audit_svg(invalid_interval_report)


if __name__ == "__main__":
    unittest.main()
