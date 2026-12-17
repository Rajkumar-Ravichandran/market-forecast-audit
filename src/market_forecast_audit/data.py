"""Strict OHLCV CSV parsing and validation."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

REQUIRED_COLUMNS = ("timestamp", "asset", "open", "high", "low", "close", "volume")


@dataclass(frozen=True, slots=True)
class PriceBar:
    timestamp: datetime
    asset: str
    open: float
    high: float
    low: float
    close: float
    volume: float


def load_bars(path: str | Path) -> list[PriceBar]:
    """Read a CSV and reject ambiguous or invalid price observations."""
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("CSV is empty or has no header")
        duplicate_columns = sorted(
            {name for name in reader.fieldnames if reader.fieldnames.count(name) > 1}
        )
        if duplicate_columns:
            raise ValueError(f"CSV has duplicate columns: {', '.join(duplicate_columns)}")
        missing = [name for name in REQUIRED_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

        bars: list[PriceBar] = []
        seen: set[tuple[str, datetime]] = set()
        previous: tuple[str, datetime] | None = None
        timezone_mode: bool | None = None
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"CSV row {row_number} has more values than header columns")
            try:
                timestamp = datetime.fromisoformat(row["timestamp"].strip())
                timezone_aware = timestamp.utcoffset() is not None
                if timezone_mode is not None and timezone_aware != timezone_mode:
                    raise ValueError("timestamps must use one consistent timezone format")
                timezone_mode = timezone_aware
                if timezone_aware:
                    timestamp = timestamp.astimezone(UTC)
                asset = row["asset"].strip()
                values = {
                    name: float(row[name])
                    for name in ("open", "high", "low", "close", "volume")
                }
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(f"invalid value on CSV row {row_number}: {error}") from error

            if not asset:
                raise ValueError(f"asset must not be empty on CSV row {row_number}")
            numeric_values = tuple(values.values())
            if not all(math.isfinite(value) for value in numeric_values):
                raise ValueError(f"all numeric values must be finite on CSV row {row_number}")
            if any(values[name] <= 0 for name in ("open", "high", "low", "close")):
                raise ValueError(f"prices must be positive on CSV row {row_number}")
            if values["volume"] < 0:
                raise ValueError(f"volume must be non-negative on CSV row {row_number}")
            if values["high"] < max(values["open"], values["close"]):
                raise ValueError(f"high must contain open and close on CSV row {row_number}")
            if values["low"] > min(values["open"], values["close"]):
                raise ValueError(f"low must contain open and close on CSV row {row_number}")
            if values["low"] > values["high"]:
                raise ValueError(f"low must not exceed high on CSV row {row_number}")

            key = (asset, timestamp)
            if key in seen:
                raise ValueError(f"duplicate asset and timestamp on CSV row {row_number}")
            if previous is not None and key < previous:
                raise ValueError(
                    f"rows must be sorted by asset and timestamp; order error on CSV row {row_number}"
                )
            seen.add(key)
            previous = key
            bars.append(PriceBar(timestamp=timestamp, asset=asset, **values))

    if not bars:
        raise ValueError("CSV must contain at least one price row")
    return bars
