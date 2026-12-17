"""Forecast record creation and transparent baseline forecasts."""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from itertools import pairwise
from pathlib import Path

from .data import PriceBar

FORECAST_COLUMNS = (
    "asset",
    "origin_timestamp",
    "target_timestamp",
    "horizon",
    "origin_close",
    "actual_close",
    "model",
    "predicted_close",
)


@dataclass(frozen=True, slots=True)
class Forecast:
    asset: str
    origin_timestamp: str
    target_timestamp: str
    horizon: int
    origin_close: float
    actual_close: float
    model: str
    predicted_close: float


def baseline_forecasts(
    bars: Iterable[PriceBar],
    *,
    lookback: int = 20,
    horizon: int = 1,
    stride: int = 1,
    evaluation_start: date | None = None,
    evaluation_end: date | None = None,
) -> list[Forecast]:
    """Build last-value and log-drift forecasts at chronological origins."""
    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 2:
        raise ValueError("lookback must be an integer of at least 2")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if evaluation_start and evaluation_end and evaluation_start > evaluation_end:
        raise ValueError("evaluation_start must not be after evaluation_end")

    grouped: dict[str, list[PriceBar]] = {}
    for bar in bars:
        grouped.setdefault(bar.asset, []).append(bar)

    forecasts: list[Forecast] = []
    for asset, series in sorted(grouped.items()):
        _require_chronological_series(asset, series)
        for origin_index in range(lookback - 1, len(series) - horizon, stride):
            origin = series[origin_index]
            target = series[origin_index + horizon]
            if evaluation_start and target.timestamp.date() < evaluation_start:
                continue
            if evaluation_end and target.timestamp.date() > evaluation_end:
                continue
            history = series[origin_index - lookback + 1 : origin_index + 1]
            average_log_return = sum(
                math.log(current.close / prior.close)
                for prior, current in pairwise(history)
            ) / (len(history) - 1)
            predictions = (
                ("last-value", origin.close),
                ("historical-drift", origin.close * math.exp(average_log_return * horizon)),
            )
            for model_name, predicted_close in predictions:
                forecasts.append(
                    Forecast(
                        asset=asset,
                        origin_timestamp=origin.timestamp.isoformat(),
                        target_timestamp=target.timestamp.isoformat(),
                        horizon=horizon,
                        origin_close=origin.close,
                        actual_close=target.close,
                        model=model_name,
                        predicted_close=predicted_close,
                    )
                )
    if not forecasts:
        raise ValueError("not enough rows to create forecasts for the requested lookback and horizon")
    return forecasts


def write_forecasts(path: str | Path, forecasts: Iterable[Forecast]) -> None:
    """Write forecasts as stable, reviewable CSV rows."""
    rows = list(forecasts)
    if not rows:
        raise ValueError("forecasts must not be empty")
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FORECAST_COLUMNS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def read_forecasts(path: str | Path) -> list[Forecast]:
    """Read and validate model forecasts from the documented CSV contract."""
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("forecast CSV is empty or has no header")
        duplicate_columns = sorted(
            {name for name in reader.fieldnames if reader.fieldnames.count(name) > 1}
        )
        if duplicate_columns:
            raise ValueError(f"forecast CSV has duplicate columns: {', '.join(duplicate_columns)}")
        missing = [name for name in FORECAST_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"forecast CSV is missing columns: {', '.join(missing)}")
        rows: list[Forecast] = []
        timezone_mode: bool | None = None
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"invalid forecast on CSV row {row_number}: more values than header columns")
            try:
                origin = row["origin_timestamp"].strip()
                target = row["target_timestamp"].strip()
                forecast = Forecast(
                    asset=row["asset"].strip(),
                    origin_timestamp=origin,
                    target_timestamp=target,
                    horizon=int(row["horizon"]),
                    origin_close=float(row["origin_close"]),
                    actual_close=float(row["actual_close"]),
                    model=row["model"].strip(),
                    predicted_close=float(row["predicted_close"]),
                )
                origin_time = datetime.fromisoformat(origin)
                target_time = datetime.fromisoformat(target)
                timezone_aware = origin_time.utcoffset() is not None
                target_timezone_aware = target_time.utcoffset() is not None
                if timezone_aware != target_timezone_aware:
                    raise ValueError(
                        "origin and target timestamps must use compatible timezone formats"
                    )
                if target_time <= origin_time:
                    raise ValueError("target_timestamp must be after origin_timestamp")
                if timezone_mode is not None and timezone_aware != timezone_mode:
                    raise ValueError("forecast timestamps must use one consistent timezone format")
                timezone_mode = timezone_aware
                if timezone_aware:
                    origin = origin_time.astimezone(UTC).isoformat()
                if timezone_aware:
                    target = target_time.astimezone(UTC).isoformat()
                forecast = Forecast(
                    asset=forecast.asset,
                    origin_timestamp=origin,
                    target_timestamp=target,
                    horizon=forecast.horizon,
                    origin_close=forecast.origin_close,
                    actual_close=forecast.actual_close,
                    model=forecast.model,
                    predicted_close=forecast.predicted_close,
                )
                _validate_forecast_row(forecast)
            except (AttributeError, TypeError, OverflowError, ValueError) as error:
                raise ValueError(f"invalid forecast on CSV row {row_number}: {error}") from error
            rows.append(forecast)
    if not rows:
        raise ValueError("forecast CSV must contain at least one forecast")
    return rows


def _validate_forecast_row(forecast: Forecast) -> None:
    if not forecast.asset or not forecast.model:
        raise ValueError("asset and model must not be empty")
    if isinstance(forecast.horizon, bool) or not isinstance(forecast.horizon, int) or forecast.horizon < 1:
        raise ValueError("horizon must be positive")
    if not all(
        math.isfinite(value) and value > 0
        for value in (forecast.origin_close, forecast.actual_close, forecast.predicted_close)
    ):
        raise ValueError("forecast prices must be finite and positive")
    try:
        origin = datetime.fromisoformat(forecast.origin_timestamp)
        target = datetime.fromisoformat(forecast.target_timestamp)
        if (origin.utcoffset() is None) != (target.utcoffset() is None):
            raise ValueError("origin and target timestamps must use compatible timezone formats")
        if target <= origin:
            raise ValueError("target_timestamp must be after origin_timestamp")
    except TypeError as error:
        raise ValueError("origin and target timestamps must use compatible timezone formats") from error


def _require_chronological_series(asset: str, series: list[PriceBar]) -> None:
    try:
        ordered = all(left.timestamp < right.timestamp for left, right in pairwise(series))
    except TypeError as error:
        raise ValueError(f"asset {asset!r} has incompatible timestamp timezone formats") from error
    if not ordered:
        raise ValueError(f"asset {asset!r} rows must be sorted by unique timestamp")
