"""Self-contained SVG summaries for saved forecast audit reports."""

from __future__ import annotations

import html
import math
from typing import Any


def render_audit_svg(report: dict[str, Any]) -> str:
    """Render overall return error and paired bootstrap intervals as an SVG."""
    models = report.get("models")
    baseline = report.get("baseline")
    if not isinstance(models, dict) or baseline not in models:
        raise ValueError("report must contain model metrics and its selected baseline")

    scores: list[tuple[str, float]] = []
    for name, metrics in models.items():
        if not isinstance(metrics, dict):
            raise TypeError(f"metrics for {name!r} must be an object")
        score = metrics.get("log_return_mae")
        if not isinstance(score, (int, float)) or not math.isfinite(score) or score < 0:
            raise ValueError(f"model {name!r} must have a finite, non-negative MAE")
        scores.append((str(name), float(score)))
    scores.sort(key=lambda item: (item[1], item[0]))

    comparisons = report.get("paired_comparisons", {})
    intervals: list[tuple[str, float, float, float]] = []
    if not isinstance(comparisons, dict):
        raise TypeError("paired_comparisons must be an object")
    selection = report.get("selection_adjustment", {})
    overall_family = selection.get("overall_model_family", {})
    use_adjusted = isinstance(overall_family, dict) and overall_family.get("status") == "evaluated"
    for name, comparison in comparisons.items():
        interval_key = "selection_adjusted_mae_delta_ci" if use_adjusted else "mae_delta_ci"
        interval = comparison.get(interval_key, {})
        if not isinstance(interval, dict) or not {
            "lower",
            "mean_delta",
            "upper",
        }.issubset(interval):
            continue
        low = interval.get("lower")
        mean = interval.get("mean_delta")
        high = interval.get("upper")
        values = (low, mean, high)
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
            raise ValueError(f"model {name!r} must have a finite paired MAE interval")
        if not low <= mean <= high:
            raise ValueError(f"model {name!r} has an invalid paired MAE interval")
        intervals.append((str(name), float(low), float(mean), float(high)))
    intervals.sort(key=lambda item: (item[2], item[0]))

    horizon_keys = {
        key
        for model_metrics in report.get("slice_metrics", {}).values()
        for key in model_metrics.get("by_horizon", {})
    }
    horizon_label = (
        f"{next(iter(horizon_keys))}-step horizon"
        if len(horizon_keys) == 1
        else "all evaluated horizons"
    )
    interval_label = (
        "Bonferroni-adjusted 95% familywise intervals"
        if use_adjusted
        else "pointwise paired bootstrap intervals"
    )

    width, height = 1120, 610
    parts = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
         'role="img" aria-labelledby="chart-title chart-description">'),
        '<title id="chart-title">Forecast error and paired baseline comparison</title>',
        ('<desc id="chart-description">'
        'Horizontal bars show log-return mean absolute error. The second panel shows '
        f'paired error differences from the selected baseline and {interval_label}.'
        '</desc>'),
        '<rect width="100%" height="100%" rx="24" fill="#f4f7fb"/>',
        ('<text x="44" y="58" fill="#152238" font-family="-apple-system, BlinkMacSystemFont, '
        'Segoe UI, sans-serif" font-size="27" font-weight="700">'
        'Forecast accuracy comparison</text>'),
        (f'<text x="46" y="88" fill="#516176" font-family="-apple-system, BlinkMacSystemFont, '
        f'Segoe UI, sans-serif" font-size="15">Log-return MAE · {html.escape(horizon_label)} · '
        'lower is better</text>'),
    ]
    _panel(parts, 32, 120, 510, 388)
    _panel(parts, 566, 120, 522, 388)
    _label(parts, 60, 163, "Average forecast error")
    _label(parts, 594, 163, "Error change from baseline")

    plot_left, plot_right = 174, 508
    plot_top, plot_bottom = 204, 454
    max_score = max((score for _, score in scores), default=0.0)
    score_limit = max(max_score * 1.16, 0.001)
    for tick_index in range(4):
        fraction = tick_index / 3
        x = plot_left + fraction * (plot_right - plot_left)
        value = fraction * score_limit
        parts.append(f'<line x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" '
                     f'y2="{plot_bottom}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(
            f'<text x="{x:.1f}" y="{plot_bottom + 24}" text-anchor="middle" '
            f'fill="#627187" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, '
            f'sans-serif" font-size="12">{value:.3f}</text>'
        )
    row_gap = (plot_bottom - plot_top) / max(len(scores), 1)
    for index, (name, score) in enumerate(scores):
        y = plot_top + index * row_gap + row_gap * 0.2
        bar_height = min(34.0, row_gap * 0.54)
        bar_width = score / score_limit * (plot_right - plot_left)
        color = "#64748b" if name == baseline else ("#dc6b38" if "kronos" in name.lower() else "#3478b8")
        parts.append(
            f'<text x="{plot_left - 12}" y="{y + bar_height * 0.72:.1f}" text-anchor="end" '
            f'fill="#26354a" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, '
            f'sans-serif" font-size="13">{html.escape(name)}</text>'
        )
        parts.append(
            f'<rect x="{plot_left}" y="{y:.1f}" width="{bar_width:.1f}" '
            f'height="{bar_height:.1f}" rx="7" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{plot_left + bar_width + 8:.1f}" y="{y + bar_height * 0.72:.1f}" '
            f'fill="#26354a" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" '
            f'font-size="12">{score:.5f}</text>'
        )

    interval_left, interval_right = 704, 1046
    interval_top, interval_bottom = 220, 448
    max_abs = max((max(abs(low), abs(high)) for _, low, _, high in intervals), default=0.0)
    interval_limit = max(max_abs * 1.18, 0.005)
    map_x = lambda value: interval_left + (value + interval_limit) / (2 * interval_limit) * (
        interval_right - interval_left
    )
    zero_x = map_x(0.0)
    for tick_index in range(5):
        tick_value = -interval_limit + tick_index * interval_limit / 2
        x = map_x(tick_value)
        is_zero = tick_index == 2
        dash_attr = 'stroke-dasharray="5 5"' if is_zero else ""
        parts.append(
            f'<line x1="{x:.1f}" y1="{interval_top}" x2="{x:.1f}" '
            f'y2="{interval_bottom}" stroke="{"#475569" if is_zero else "#e2e8f0"}" '
            f'stroke-width="{2 if is_zero else 1}" {dash_attr}/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{interval_bottom + 25}" text-anchor="middle" '
            'fill="#627187" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" '
            f'font-size="12">{tick_value:+.3f}</text>'
        )
    for index, (name, low, mean, high) in enumerate(intervals):
        y = interval_top + (index + 0.5) * (interval_bottom - interval_top) / max(len(intervals), 1)
        color = "#dc6b38" if "kronos" in name.lower() else "#3478b8"
        x_low, x_high, x_mean = map_x(low), map_x(high), map_x(mean)
        parts.append(
            f'<text x="{interval_left - 16}" y="{y + 5:.1f}" text-anchor="end" '
            f'fill="#26354a" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, '
            f'sans-serif" font-size="13">{html.escape(name)}</text>'
        )
        parts.append(
            f'<line x1="{x_low:.1f}" y1="{y:.1f}" x2="{x_high:.1f}" y2="{y:.1f}" '
            f'stroke="{color}" stroke-width="4" stroke-linecap="round"/>'
        )
        parts.append(
            f'<line x1="{x_low:.1f}" y1="{y - 8:.1f}" x2="{x_low:.1f}" '
            f'y2="{y + 8:.1f}" stroke="{color}" stroke-width="2"/>'
            f'<line x1="{x_high:.1f}" y1="{y - 8:.1f}" x2="{x_high:.1f}" '
            f'y2="{y + 8:.1f}" stroke="{color}" stroke-width="2"/>'
            f'<circle cx="{x_mean:.1f}" cy="{y:.1f}" r="7" fill="#ffffff" '
            f'stroke="{color}" stroke-width="4"/>'
        )
    parts.append(
        f'<text x="{zero_x:.1f}" y="{interval_top - 13}" text-anchor="middle" '
        'fill="#475569" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, '
        'sans-serif" font-size="11">same as baseline</text>'
    )
    parts.extend(
        [
            ('<text x="48" y="548" fill="#516176" font-family="-apple-system, BlinkMacSystemFont, '
            'Segoe UI, sans-serif" font-size="13">Positive error change favors the baseline. '
            'Bars show absolute MAE.</text>'),
            (f'<text x="48" y="574" fill="#516176" font-family="-apple-system, BlinkMacSystemFont, '
            f'Segoe UI, sans-serif" font-size="13">{interval_label}; target-date blocks pool '
            'horizons here. See JSON for horizon-specific results. Forecast scores are not '
            'trading returns.</text>'),
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def _panel(parts: list[str], x: int, y: int, width: int, height: int) -> None:
    parts.append(
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="18" '
        'fill="#ffffff" stroke="#d8e1eb" stroke-width="1.5"/>'
    )


def _label(parts: list[str], x: int, y: int, text: str) -> None:
    parts.append(
        f'<text x="{x}" y="{y}" fill="#26354a" font-family="-apple-system, '
        f'BlinkMacSystemFont, Segoe UI, sans-serif" font-size="16" font-weight="650">'
        f'{html.escape(text)}</text>'
    )
