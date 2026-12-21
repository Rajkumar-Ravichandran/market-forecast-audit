"""Return-space scores, cross-sectional RankIC, and paired block bootstrap."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime

import numpy as np

from .forecast import Forecast, _validate_forecast_row


@dataclass(frozen=True, slots=True)
class BootstrapInterval:
    mean_delta: float
    lower: float
    upper: float
    date_count: int
    block_length: int
    resamples: int


def evaluate_forecasts(
    forecasts: Iterable[Forecast],
    *,
    baseline_name: str = "last-value",
    block_length: int = 5,
    sensitivity_block_lengths: Iterable[int] = (),
    resamples: int = 2_000,
    seed: int = 113,
) -> dict[str, object]:
    """Score forecast returns and compare MAE with a baseline by date blocks."""
    rows = list(forecasts)
    if not rows:
        raise ValueError("forecasts must not be empty")
    sensitivity_lengths = tuple(sensitivity_block_lengths)
    if (
        isinstance(block_length, bool)
        or not isinstance(block_length, int)
        or block_length < 1
        or isinstance(resamples, bool)
        or not isinstance(resamples, int)
        or resamples < 100
        or isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed < 0
    ):
        raise ValueError("block_length and seed must be positive, with at least 100 resamples")
    if any(
        isinstance(length, bool) or not isinstance(length, int) or length < 1
        for length in sensitivity_lengths
    ):
        raise ValueError("sensitivity block lengths must be positive integers")
    if len(set(sensitivity_lengths)) != len(sensitivity_lengths):
        raise ValueError("sensitivity block lengths must be unique")

    normalized_rows: list[Forecast] = []
    timezone_mode: bool | None = None
    for row in rows:
        _validate_forecast(row)
        origin_timestamp = _canonical_timestamp(row.origin_timestamp)
        target_timestamp = _canonical_timestamp(row.target_timestamp)
        timezone_aware = origin_timestamp.utcoffset() is not None
        if timezone_mode is not None and timezone_aware != timezone_mode:
            raise ValueError("forecast timestamps must use one consistent timezone format")
        timezone_mode = timezone_aware
        normalized_rows.append(
            replace(
                row,
                origin_timestamp=origin_timestamp.isoformat(),
                target_timestamp=target_timestamp.isoformat(),
            )
        )
    rows = normalized_rows

    by_model: dict[str, list[Forecast]] = defaultdict(list)
    for row in rows:
        by_model[row.model].append(row)
    if baseline_name not in by_model:
        raise ValueError(f"baseline model {baseline_name!r} is missing")

    metrics = {
        name: _model_metrics(
            model_rows,
            rank_ic_block_length=block_length,
            rank_ic_resamples=resamples,
            rank_ic_seed=seed,
        )
        for name, model_rows in sorted(by_model.items())
    }
    baseline = _index_forecasts(by_model[baseline_name])
    dispersion_labels = _dispersion_labels(by_model[baseline_name])
    comparisons: dict[str, object] = {}
    slices: dict[str, object] = {}
    daily_differences_by_model: dict[str, dict[str, list[float]]] = {}
    horizon_differences_by_model: dict[str, dict[int, dict[str, list[float]]]] = {}
    for model_name, model_rows in sorted(by_model.items()):
        slices[model_name] = _slice_metrics(model_rows, dispersion_labels)
        if model_name == baseline_name:
            continue
        model = _index_forecasts(model_rows)
        model_keys = set(model)
        baseline_keys = set(baseline)
        shared = sorted(model_keys & baseline_keys)
        if not shared:
            raise ValueError(
                f"model {model_name!r} has no forecast origins in common with the baseline"
            )
        panel_coverage = _panel_coverage(baseline_keys, model_keys)
        panel_coverage["by_horizon"] = {
            str(horizon): _panel_coverage(
                {key for key in baseline_keys if key[2] == horizon},
                {key for key in model_keys if key[2] == horizon},
            )
            for horizon in sorted({key[2] for key in baseline_keys | model_keys})
        }
        daily_differences: dict[str, list[float]] = defaultdict(list)
        differences_by_horizon: dict[int, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for key in shared:
            model_row, baseline_row = model[key], baseline[key]
            if (
                model_row.actual_close != baseline_row.actual_close
                or model_row.origin_close != baseline_row.origin_close
                or model_row.target_timestamp != baseline_row.target_timestamp
            ):
                raise ValueError(f"actual or origin prices differ for paired forecast {key}")
            actual_return = math.log(model_row.actual_close / model_row.origin_close)
            model_error = abs(
                math.log(model_row.predicted_close / model_row.origin_close) - actual_return
            )
            baseline_error = abs(
                math.log(baseline_row.predicted_close / baseline_row.origin_close) - actual_return
            )
            difference = model_error - baseline_error
            # Bootstrap units are calendar dates, not exact forecast timestamps.
            # Several intraday forecasts on one day must stay in the same cluster.
            target_date = model_row.target_timestamp[:10]
            daily_differences[target_date].append(difference)
            differences_by_horizon[model_row.horizon][target_date].append(difference)
        daily_differences_by_model[model_name] = dict(daily_differences)
        horizon_differences_by_model[model_name] = {
            horizon: dict(values) for horizon, values in differences_by_horizon.items()
        }
        comparison: dict[str, object] = {
            "against": baseline_name,
            "paired_forecasts": len(shared),
            "panel_coverage": panel_coverage,
            "mae_delta_ci": _bootstrap_as_dict(
                _block_bootstrap_interval(
                    daily_differences,
                    block_length=block_length,
                    resamples=resamples,
                    seed=seed,
                )
            ),
            "by_horizon": {
                str(horizon): _comparison_uncertainty(
                    horizon_differences,
                    paired_forecasts=sum(map(len, horizon_differences.values())),
                    block_length=block_length,
                    sensitivity_lengths=sensitivity_lengths,
                    resamples=resamples,
                    seed=seed,
                )
                for horizon, horizon_differences in sorted(differences_by_horizon.items())
            },
        }
        if sensitivity_lengths:
            comparison["mae_delta_ci_sensitivity"] = _comparison_sensitivity(
                daily_differences,
                sensitivity_lengths=sensitivity_lengths,
                resamples=resamples,
                seed=seed,
            )
        comparisons[model_name] = comparison

    selection_adjustment = _apply_selection_adjustment(
        comparisons,
        daily_differences_by_model,
        horizon_differences_by_model,
        resamples=resamples,
        seed=seed,
    )

    return {
        "baseline": baseline_name,
        "origin_date_range": [
            min(row.origin_timestamp[:10] for row in rows),
            max(row.origin_timestamp[:10] for row in rows),
        ],
        "target_date_range": [
            min(row.target_timestamp[:10] for row in rows),
            max(row.target_timestamp[:10] for row in rows),
        ],
        "models": metrics,
        "slice_metrics": slices,
        "paired_comparisons": comparisons,
        "selection_adjustment": selection_adjustment,
        "interpretation": "Negative MAE delta favors the compared model. Forecast scores do not establish trading returns.",
    }


def _apply_selection_adjustment(
    comparisons: dict[str, object],
    daily_differences_by_model: dict[str, dict[str, list[float]]],
    horizon_differences_by_model: dict[str, dict[int, dict[str, list[float]]]],
    *,
    resamples: int,
    seed: int,
) -> dict[str, object]:
    """Attach Bonferroni-corrected date-block intervals to evaluated comparisons."""
    model_names = sorted(
        name for name, values in daily_differences_by_model.items() if len(values) >= 2
    )
    overall = _selection_family(model_names, resamples=resamples)
    if overall["status"] == "evaluated":
        family_size = int(overall["comparison_count"])
        confidence = 1 - 0.05 / family_size
        for model_name in model_names:
            interval = _block_bootstrap_interval(
                daily_differences_by_model[model_name],
                block_length=int(comparisons[model_name]["mae_delta_ci"]["block_length"]),
                resamples=resamples,
                seed=seed,
                confidence_level=confidence,
            )
            comparisons[model_name]["selection_adjusted_mae_delta_ci"] = {
                **_bootstrap_as_dict(interval),
                "familywise_confidence_level": 0.95,
                "family_comparison_count": family_size,
                "method": "Bonferroni-corrected circular date-block bootstrap percentiles",
            }

    horizon_comparisons: dict[int, list[tuple[str, dict[str, list[float]]]]] = defaultdict(list)
    for model_name, horizon_values in horizon_differences_by_model.items():
        for horizon, values in horizon_values.items():
            if len(values) >= 2:
                horizon_comparisons[horizon].append((model_name, values))

    # The horizon family includes every evaluated candidate-by-horizon result. This corrects
    # for choosing either a candidate or a horizon after inspection of this report.
    horizon_pairs = [
        (horizon, model_name, values)
        for horizon in sorted(horizon_comparisons)
        for model_name, values in sorted(horizon_comparisons[horizon])
    ]
    horizon_family = _selection_family(
        [f"{model_name}@{horizon}" for horizon, model_name, _ in horizon_pairs],
        resamples=resamples,
    )
    if horizon_family["status"] == "evaluated":
        family_size = int(horizon_family["comparison_count"])
        confidence = 1 - 0.05 / family_size
        for horizon, model_name, values in horizon_pairs:
            target = comparisons[model_name]["by_horizon"][str(horizon)]
            block_length = int(target["mae_delta_ci"]["block_length"])
            interval = _block_bootstrap_interval(
                values,
                block_length=block_length,
                resamples=resamples,
                seed=seed,
                confidence_level=confidence,
            )
            target["selection_adjusted_mae_delta_ci"] = {
                **_bootstrap_as_dict(interval),
                "familywise_confidence_level": 0.95,
                "family_comparison_count": family_size,
                "method": "Bonferroni-corrected circular date-block bootstrap percentiles",
            }

    return {
        "method": "Bonferroni-corrected circular date-block bootstrap percentiles",
        "familywise_confidence_level": 0.95,
        "overall_model_family": overall,
        "candidate_by_horizon_family": horizon_family,
        "scope": (
            "The overall family adjusts across evaluated candidate models. The horizon family "
            "adjusts across all evaluated candidate-by-horizon comparisons in this report. "
            "Intervals are conditional on the supplied forecasts and do not account for prior "
            "model, asset, or dataset selection."
        ),
    }


def _selection_family(model_names: list[str], *, resamples: int) -> dict[str, object]:
    family_size = len(model_names)
    if family_size < 2:
        return {
            "status": "not_needed",
            "comparison_count": family_size,
            "candidate_comparisons": model_names,
            "reason": "selection adjustment requires at least two evaluated comparisons",
        }
    tail_probability = 0.05 / (2 * family_size)
    expected_tail_draws = resamples * tail_probability
    if expected_tail_draws < 10:
        return {
            "status": "insufficient_resamples",
            "comparison_count": family_size,
            "candidate_comparisons": model_names,
            "expected_tail_draws": expected_tail_draws,
            "minimum_expected_tail_draws": 10,
            "reason": "increase --resamples to estimate Bonferroni-adjusted interval tails",
        }
    return {
        "status": "evaluated",
        "comparison_count": family_size,
        "candidate_comparisons": model_names,
        "expected_tail_draws": expected_tail_draws,
    }


def _model_metrics(
    rows: list[Forecast],
    *,
    rank_ic_block_length: int | None = None,
    rank_ic_resamples: int = 2_000,
    rank_ic_seed: int = 113,
) -> dict[str, object]:
    absolute_errors: list[float] = []
    squared_errors: list[float] = []
    direction_hits: list[bool] = []
    grouped: dict[tuple[datetime, int], list[Forecast]] = defaultdict(list)
    for row in rows:
        actual_return = math.log(row.actual_close / row.origin_close)
        predicted_return = math.log(row.predicted_close / row.origin_close)
        error = predicted_return - actual_return
        absolute_errors.append(abs(error))
        squared_errors.append(error * error)
        direction_hits.append((predicted_return >= 0) == (actual_return >= 0))
        grouped[(_canonical_timestamp(row.target_timestamp), row.horizon)].append(row)

    rank_correlations: list[float] = []
    rank_ic_by_date: dict[str, list[float]] = defaultdict(list)
    ambiguous_rank_ic_panel_count = 0
    for same_date in grouped.values():
        assets = [row.asset for row in same_date]
        if len(set(assets)) != len(assets):
            ambiguous_rank_ic_panel_count += 1
            continue
        if len(same_date) < 3:
            continue
        actual = [math.log(row.actual_close / row.origin_close) for row in same_date]
        predicted = [math.log(row.predicted_close / row.origin_close) for row in same_date]
        correlation = _spearman(actual, predicted)
        if correlation is not None:
            rank_correlations.append(correlation)
            rank_ic_by_date[same_date[0].target_timestamp[:10]].append(correlation)

    result: dict[str, object] = {
        "forecast_count": len(rows),
        "log_return_mae": float(np.mean(absolute_errors)),
        "log_return_rmse": float(np.sqrt(np.mean(squared_errors))),
        "directional_accuracy": float(np.mean(direction_hits)),
        "mean_cross_sectional_rank_ic": (
            float(np.mean(rank_correlations)) if rank_correlations else None
        ),
        "rank_ic_panel_count": len(rank_correlations),
        "ambiguous_rank_ic_panel_count": ambiguous_rank_ic_panel_count,
    }
    if rank_ic_block_length is not None:
        result["mean_cross_sectional_rank_ic_ci"] = _rank_ic_bootstrap_interval(
            rank_ic_by_date,
            block_length=rank_ic_block_length,
            resamples=rank_ic_resamples,
            seed=rank_ic_seed,
        )
    return result


def _rank_ic_bootstrap_interval(
    panels_by_date: dict[str, list[float]], *, block_length: int, resamples: int, seed: int
) -> dict[str, float | int | str]:
    """Estimate RankIC uncertainty by resampling contiguous target-date clusters."""
    dates = sorted(panels_by_date)
    panel_count = sum(len(panels_by_date[date]) for date in dates)
    if len(dates) < 2:
        return {
            "status": "not_evaluable",
            "reason": "date-block bootstrap requires at least two target dates with RankIC",
            "date_count": len(dates),
            "panel_count": panel_count,
        }

    block_length = min(block_length, len(dates))
    observed = float(np.mean([value for date in dates for value in panels_by_date[date]]))
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=float)
    for sample_index in range(resamples):
        selected: list[int] = []
        while len(selected) < len(dates):
            start = int(rng.integers(0, len(dates)))
            selected.extend((start + offset) % len(dates) for offset in range(block_length))
        values = [
            value
            for date_index in selected[: len(dates)]
            for value in panels_by_date[dates[date_index]]
        ]
        means[sample_index] = np.mean(values)
    lower, upper = np.quantile(means, (0.025, 0.975))
    return {
        "status": "evaluated",
        "mean": observed,
        "lower": float(lower),
        "upper": float(upper),
        "date_count": len(dates),
        "panel_count": panel_count,
        "block_length": block_length,
        "resamples": resamples,
    }


def _slice_metrics(
    rows: list[Forecast], dispersion_labels: dict[tuple[str, int], str]
) -> dict[str, object]:
    by_asset: dict[str, list[Forecast]] = defaultdict(list)
    by_horizon: dict[int, list[Forecast]] = defaultdict(list)
    by_year: dict[str, list[Forecast]] = defaultdict(list)
    by_dispersion: dict[str, list[Forecast]] = defaultdict(list)
    for row in rows:
        by_asset[row.asset].append(row)
        by_horizon[row.horizon].append(row)
        by_year[row.target_timestamp[:4]].append(row)
        period = (row.target_timestamp, row.horizon)
        by_dispersion[dispersion_labels.get(period, "unpaired")].append(row)
    return {
        "by_asset": {key: _model_metrics(value) for key, value in sorted(by_asset.items())},
        "by_horizon": {
            str(key): _model_metrics(value) for key, value in sorted(by_horizon.items())
        },
        "by_target_year": {key: _model_metrics(value) for key, value in sorted(by_year.items())},
        "by_cross_sectional_dispersion": {
            key: _model_metrics(value) for key, value in sorted(by_dispersion.items())
        },
    }


def _dispersion_labels(rows: list[Forecast]) -> dict[tuple[str, int], str]:
    returns_by_period: dict[tuple[datetime, int], list[float]] = defaultdict(list)
    for row in rows:
        period = (_canonical_timestamp(row.target_timestamp), row.horizon)
        returns_by_period[period].append(math.log(row.actual_close / row.origin_close))
    dispersion = {
        period: float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        for period, values in returns_by_period.items()
    }
    ranked = sorted(dispersion, key=lambda period: (dispersion[period], period))
    count = len(ranked)
    labels = ("low", "middle", "high")
    return {
        (period[0].isoformat(), period[1]): labels[min(2, (rank * 3) // count)]
        for rank, period in enumerate(ranked)
    }


def _canonical_timestamp(value: str) -> datetime:
    """Group equivalent aware timestamps by instant and naive timestamps by value."""
    parsed = datetime.fromisoformat(value)
    return parsed.astimezone(UTC) if parsed.utcoffset() is not None else parsed


def _index_forecasts(rows: list[Forecast]) -> dict[tuple[str, str, int], Forecast]:
    indexed: dict[tuple[str, str, int], Forecast] = {}
    for row in rows:
        key = (row.asset, row.origin_timestamp, row.horizon)
        if key in indexed:
            raise ValueError(f"duplicate model forecast for asset, origin, and horizon: {key}")
        indexed[key] = row
    return indexed


def _panel_coverage(
    baseline_keys: set[tuple[str, str, int]],
    candidate_keys: set[tuple[str, str, int]],
) -> dict[str, object]:
    return {
        "baseline_forecasts": len(baseline_keys),
        "candidate_forecasts": len(candidate_keys),
        "paired_forecasts": len(baseline_keys & candidate_keys),
        "baseline_only_forecasts": len(baseline_keys - candidate_keys),
        "candidate_only_forecasts": len(candidate_keys - baseline_keys),
        "complete_match": baseline_keys == candidate_keys,
    }


def _validate_forecast(row: Forecast) -> None:
    _validate_forecast_row(row)


def _average_ranks(values: list[float]) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return ranks


def _spearman(left: list[float], right: list[float]) -> float | None:
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    if np.ptp(left_ranks) == 0 or np.ptp(right_ranks) == 0:
        return None
    return float(np.corrcoef(left_ranks, right_ranks)[0, 1])


def _block_bootstrap_interval(
    daily_differences: dict[str, list[float]],
    *,
    block_length: int,
    resamples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> BootstrapInterval:
    dates = sorted(daily_differences)
    if len(dates) < 2:
        raise ValueError("paired block bootstrap requires at least two target dates")
    daily_values = np.array([np.mean(daily_differences[date]) for date in dates], dtype=float)
    block_length = min(block_length, len(dates))
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=float)
    for sample_index in range(resamples):
        selected: list[int] = []
        while len(selected) < len(dates):
            start = int(rng.integers(0, len(dates)))
            selected.extend((start + offset) % len(dates) for offset in range(block_length))
        means[sample_index] = daily_values[selected[: len(dates)]].mean()
    tail_probability = (1 - confidence_level) / 2
    lower, upper = np.quantile(means, (tail_probability, 1 - tail_probability))
    return BootstrapInterval(
        mean_delta=float(daily_values.mean()),
        lower=float(lower),
        upper=float(upper),
        date_count=len(dates),
        block_length=block_length,
        resamples=resamples,
    )


def _bootstrap_as_dict(interval: BootstrapInterval) -> dict[str, float | int]:
    return {
        "mean_delta": interval.mean_delta,
        "lower": interval.lower,
        "upper": interval.upper,
        "date_count": interval.date_count,
        "block_length": interval.block_length,
        "resamples": interval.resamples,
    }


def _comparison_uncertainty(
    daily_differences: dict[str, list[float]],
    *,
    paired_forecasts: int,
    block_length: int,
    sensitivity_lengths: tuple[int, ...],
    resamples: int,
    seed: int,
) -> dict[str, object]:
    if len(daily_differences) < 2:
        return {
            "paired_forecasts": paired_forecasts,
            "status": "not_evaluable",
            "reason": "paired block bootstrap requires at least two target dates",
            "target_date_count": len(daily_differences),
        }
    result: dict[str, object] = {
        "paired_forecasts": paired_forecasts,
        "status": "evaluated",
        "target_date_count": len(daily_differences),
        "mae_delta_ci": _bootstrap_as_dict(
            _block_bootstrap_interval(
                daily_differences,
                block_length=block_length,
                resamples=resamples,
                seed=seed,
            )
        ),
    }
    if sensitivity_lengths:
        result["mae_delta_ci_sensitivity"] = _comparison_sensitivity(
            daily_differences,
            sensitivity_lengths=sensitivity_lengths,
            resamples=resamples,
            seed=seed,
        )
    return result


def _comparison_sensitivity(
    daily_differences: dict[str, list[float]],
    *,
    sensitivity_lengths: tuple[int, ...],
    resamples: int,
    seed: int,
) -> dict[str, dict[str, float | int]]:
    return {
        str(length): _bootstrap_as_dict(
            _block_bootstrap_interval(
                daily_differences,
                block_length=length,
                resamples=resamples,
                seed=seed,
            )
        )
        for length in sensitivity_lengths
    }
