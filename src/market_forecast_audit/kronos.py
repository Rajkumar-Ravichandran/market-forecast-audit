"""Optional adapter for the public Kronos source repository and model weights."""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from .data import PriceBar
from .forecast import Forecast, _require_chronological_series


@dataclass(frozen=True, slots=True)
class KronosRuntime:
    predictor: Any
    model_revision: str
    tokenizer_revision: str


def load_kronos_predictor(
    upstream_repo: str | Path,
    *,
    model_id: str = "NeoQuasar/Kronos-mini",
    model_revision: str | None = None,
    tokenizer_id: str = "NeoQuasar/Kronos-Tokenizer-2k",
    tokenizer_revision: str | None = None,
    device: str = "cpu",
    max_context: int = 2048,
) -> KronosRuntime:
    """Load the upstream Kronos implementation and public Hugging Face weights."""
    repo = Path(upstream_repo).expanduser().resolve()
    if isinstance(max_context, bool) or not isinstance(max_context, int) or max_context < 1:
        raise ValueError("max_context must be a positive integer")
    if not (repo / "model").is_dir():
        raise ValueError(f"upstream Kronos checkout does not contain a model folder: {repo}")
    repo_text = str(repo)
    if repo_text not in sys.path:
        sys.path.insert(0, repo_text)
    try:
        from huggingface_hub import HfApi
        from model import Kronos, KronosPredictor, KronosTokenizer
    except ImportError as error:
        raise RuntimeError(
            "Kronos dependencies are missing. Install this project with the [kronos] extra "
            "and use a compatible upstream Kronos checkout."
        ) from error

    if model_revision is None or tokenizer_revision is None:
        hub = HfApi()
        if model_revision is None:
            model_revision = hub.model_info(model_id).sha
        if tokenizer_revision is None:
            tokenizer_revision = hub.model_info(tokenizer_id).sha
    tokenizer = KronosTokenizer.from_pretrained(tokenizer_id, revision=tokenizer_revision)
    model = Kronos.from_pretrained(model_id, revision=model_revision)
    predictor = KronosPredictor(model, tokenizer, device=device, max_context=max_context)
    return KronosRuntime(predictor, model_revision, tokenizer_revision)


def kronos_forecasts(
    bars: Iterable[PriceBar],
    predictor: Any,
    *,
    lookback: int = 256,
    horizon: int = 1,
    stride: int = 1,
    evaluation_start: date | None = None,
    evaluation_end: date | None = None,
    temperature: float = 0.6,
    top_p: float = 0.9,
    sample_count: int = 3,
    model_name: str = "Kronos-mini",
    pandas_module: Any | None = None,
) -> list[Forecast]:
    """Generate chronologically aligned close forecasts through KronosPredictor."""
    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 2:
        raise ValueError("lookback must be an integer of at least 2")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if evaluation_start and evaluation_end and evaluation_start > evaluation_end:
        raise ValueError("evaluation_start must not be after evaluation_end")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be finite and in (0, 1]")
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 1:
        raise ValueError("sample_count must be a positive integer")
    if pandas_module is None:
        try:
            import pandas as pandas_module
        except ImportError as error:
            raise RuntimeError("Install pandas to use the Kronos adapter") from error

    grouped: dict[str, list[PriceBar]] = defaultdict(list)
    for bar in bars:
        grouped[bar.asset].append(bar)

    forecasts: list[Forecast] = []
    max_context = getattr(predictor, "max_context", None)
    if max_context is not None and lookback > max_context:
        raise ValueError("lookback must not exceed the loaded model context")
    requests: list[tuple[str, PriceBar, PriceBar, Any, Any, Any]] = []
    for asset, series in sorted(grouped.items()):
        _require_chronological_series(asset, series)
        for origin_index in range(lookback - 1, len(series) - horizon, stride):
            history = series[origin_index - lookback + 1 : origin_index + 1]
            targets = series[origin_index + 1 : origin_index + horizon + 1]
            target_date = targets[-1].timestamp.date()
            if evaluation_start and target_date < evaluation_start:
                continue
            if evaluation_end and target_date > evaluation_end:
                continue
            frame = pandas_module.DataFrame(
                {
                    "open": [bar.open for bar in history],
                    "high": [bar.high for bar in history],
                    "low": [bar.low for bar in history],
                    "close": [bar.close for bar in history],
                    "volume": [bar.volume for bar in history],
                }
            )
            x_timestamp = pandas_module.Series([bar.timestamp for bar in history])
            y_timestamp = pandas_module.Series([bar.timestamp for bar in targets])
            requests.append((asset, history[-1], targets[-1], frame, x_timestamp, y_timestamp))

    for request_start in range(0, len(requests), 8):
        batch = requests[request_start : request_start + 8]
        df_list = [request[3] for request in batch]
        x_timestamp_list = [request[4] for request in batch]
        y_timestamp_list = [request[5] for request in batch]
        options = {
            "pred_len": horizon,
            "T": temperature,
            "top_p": top_p,
            "sample_count": sample_count,
            "verbose": False,
        }
        if hasattr(predictor, "predict_batch"):
            outputs = predictor.predict_batch(
                df_list=df_list,
                x_timestamp_list=x_timestamp_list,
                y_timestamp_list=y_timestamp_list,
                **options,
            )
            if len(outputs) != len(batch):
                raise ValueError("Kronos batch output count must match the input count")
        else:
            outputs = [
                predictor.predict(
                    df=frame,
                    x_timestamp=x_timestamp,
                    y_timestamp=y_timestamp,
                    **options,
                )
                for frame, x_timestamp, y_timestamp in zip(
                    df_list, x_timestamp_list, y_timestamp_list
                )
            ]

        for (asset, origin, target, _, _, _), output in zip(batch, outputs):
            if "close" not in output or len(output) != horizon:
                raise ValueError("Kronos output must contain one close forecast per horizon step")
            predicted_close = float(output["close"].iloc[-1])
            if not math.isfinite(predicted_close) or predicted_close <= 0:
                raise ValueError("Kronos returned a non-finite or non-positive close forecast")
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
        raise ValueError("not enough rows to forecast with the requested lookback and horizon")
    return forecasts
