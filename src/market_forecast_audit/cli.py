"""Command-line interface for local financial forecast audits."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from . import __version__
from .data import PriceBar, load_bars
from .forecast import baseline_forecasts, read_forecasts, write_forecasts
from .metrics import evaluate_forecasts
from .visualization import render_audit_svg


def main() -> None:
    parser = argparse.ArgumentParser(prog="market-audit")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="validate an OHLCV CSV")
    validate.add_argument("prices", type=Path)

    baseline = commands.add_parser("baseline", help="create last-value and drift forecasts")
    baseline.add_argument("prices", type=Path)
    baseline.add_argument("output", type=Path)
    baseline.add_argument("--lookback", type=int, default=20)
    baseline.add_argument("--horizon", type=int, default=1)
    baseline.add_argument("--stride", type=int, default=1)
    baseline.add_argument("--evaluation-start", type=date.fromisoformat)
    baseline.add_argument("--evaluation-end", type=date.fromisoformat)

    kronos = commands.add_parser("kronos", help="generate forecasts with optional Kronos weights")
    kronos.add_argument("prices", type=Path)
    kronos.add_argument("output", type=Path)
    kronos.add_argument("--upstream-repo", type=Path, required=True)
    kronos.add_argument("--model-id", default="NeoQuasar/Kronos-mini")
    kronos.add_argument("--model-revision", help="Pin a Hugging Face model commit")
    kronos.add_argument("--tokenizer-id", default="NeoQuasar/Kronos-Tokenizer-2k")
    kronos.add_argument("--tokenizer-revision", help="Pin a Hugging Face tokenizer commit")
    kronos.add_argument("--device", default="cpu")
    kronos.add_argument("--lookback", type=int, default=256)
    kronos.add_argument("--horizon", type=int, default=1)
    kronos.add_argument("--stride", type=int, default=1)
    kronos.add_argument("--max-context", type=int, default=2048)
    kronos.add_argument("--evaluation-start", type=date.fromisoformat)
    kronos.add_argument("--evaluation-end", type=date.fromisoformat)
    kronos.add_argument("--temperature", type=float, default=0.6)
    kronos.add_argument("--top-p", type=float, default=0.9)
    kronos.add_argument("--sample-count", type=int, default=3)
    kronos.add_argument("--seed", type=int, default=113)

    evaluate = commands.add_parser("evaluate", help="score forecast CSV rows")
    evaluate.add_argument("forecasts", nargs="+", type=Path)
    evaluate.add_argument("--report", type=Path, required=True)
    evaluate.add_argument("--baseline", default="last-value")
    evaluate.add_argument("--block-length", type=int, default=5)
    evaluate.add_argument(
        "--sensitivity-block-lengths",
        type=int,
        nargs="+",
        help="also compute paired intervals for these block lengths",
    )
    evaluate.add_argument("--resamples", type=int, default=2_000)
    evaluate.add_argument("--seed", type=int, default=113)

    chart = commands.add_parser("chart", help="render an SVG from a saved audit report")
    chart.add_argument("report", type=Path)
    chart.add_argument("output", type=Path)

    demo = commands.add_parser("demo", help="run the pipeline on deterministic synthetic data")
    demo.add_argument("--output-dir", type=Path, default=Path("artifacts/demo"))
    demo.add_argument("--seed", type=int, default=113)

    args = parser.parse_args()
    if args.command == "validate":
        bars = load_bars(args.prices)
        assets = sorted({bar.asset for bar in bars})
        print(json.dumps({"rows": len(bars), "assets": assets}, indent=2))
    elif args.command == "baseline":
        forecasts = baseline_forecasts(
            load_bars(args.prices),
            lookback=args.lookback,
            horizon=args.horizon,
            stride=args.stride,
            evaluation_start=args.evaluation_start,
            evaluation_end=args.evaluation_end,
        )
        write_forecasts(args.output, forecasts)
        _write_json(
            _sidecar_path(args.output),
            {
                "schema_version": 1,
                "tool_version": __version__,
                "runtime_versions": _runtime_versions(),
                "model": "built-in baselines",
                "input_sha256": _sha256(args.prices),
                "input_manifest": _optional_json(_source_manifest_path(args.prices)),
                "output_sha256": _sha256(args.output),
                "config": {
                    "lookback": args.lookback,
                    "horizon": args.horizon,
                    "stride": args.stride,
                    "evaluation_start": (
                        args.evaluation_start.isoformat() if args.evaluation_start else None
                    ),
                    "evaluation_end": (
                        args.evaluation_end.isoformat() if args.evaluation_end else None
                    ),
                },
            },
        )
        print(f"Wrote {len(forecasts)} forecast rows to {args.output}")
    elif args.command == "kronos":
        from .kronos import kronos_forecasts, load_kronos_predictor

        runtime = load_kronos_predictor(
            args.upstream_repo,
            model_id=args.model_id,
            model_revision=args.model_revision,
            tokenizer_id=args.tokenizer_id,
            tokenizer_revision=args.tokenizer_revision,
            device=args.device,
            max_context=args.max_context,
        )
        import torch

        torch.manual_seed(args.seed)
        forecasts = kronos_forecasts(
            load_bars(args.prices),
            runtime.predictor,
            lookback=args.lookback,
            horizon=args.horizon,
            stride=args.stride,
            evaluation_start=args.evaluation_start,
            evaluation_end=args.evaluation_end,
            temperature=args.temperature,
            top_p=args.top_p,
            sample_count=args.sample_count,
        )
        write_forecasts(args.output, forecasts)
        _write_json(
            _sidecar_path(args.output),
            {
                "schema_version": 1,
                "tool_version": __version__,
                "runtime_versions": _runtime_versions(),
                "model_id": args.model_id,
                "model_revision": runtime.model_revision,
                "tokenizer_id": args.tokenizer_id,
                "tokenizer_revision": runtime.tokenizer_revision,
                "upstream_repository": "https://github.com/shiyu-coder/Kronos",
                "upstream_revision": _git_revision(args.upstream_repo),
                "input_sha256": _sha256(args.prices),
                "input_manifest": _optional_json(_source_manifest_path(args.prices)),
                "output_sha256": _sha256(args.output),
                "config": {
                    "device": args.device,
                    "max_context": args.max_context,
                    "lookback": args.lookback,
                    "horizon": args.horizon,
                    "stride": args.stride,
                    "evaluation_start": (
                        args.evaluation_start.isoformat() if args.evaluation_start else None
                    ),
                    "evaluation_end": (
                        args.evaluation_end.isoformat() if args.evaluation_end else None
                    ),
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "sample_count": args.sample_count,
                    "seed": args.seed,
                },
            },
        )
        print(f"Wrote {len(forecasts)} Kronos forecast rows to {args.output}")
    elif args.command == "evaluate":
        result = evaluate_forecasts(
            [
                forecast
                for forecast_path in args.forecasts
                for forecast in read_forecasts(forecast_path)
            ],
            baseline_name=args.baseline,
            block_length=args.block_length,
            sensitivity_block_lengths=args.sensitivity_block_lengths or (),
            resamples=args.resamples,
            seed=args.seed,
        )
        report = {
            "schema_version": 1,
            "tool_version": __version__,
            "input_sha256": [_sha256(path) for path in args.forecasts],
            "forecast_run_metadata": [
                {
                    "forecast_file": path.name,
                    "run": _optional_json(_sidecar_path(path)),
                }
                for path in args.forecasts
            ],
            "config": {
                "baseline": args.baseline,
                "block_length": args.block_length,
                "sensitivity_block_lengths": args.sensitivity_block_lengths or [],
                "resamples": args.resamples,
                "seed": args.seed,
            },
            **result,
        }
        _write_json(args.report, report)
        print(json.dumps(report, indent=2))
    elif args.command == "demo":
        _run_demo(args.output_dir, args.seed)
    elif args.command == "chart":
        report = json.loads(args.report.read_text(encoding="utf-8"))
        svg = render_audit_svg(report)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(svg, encoding="utf-8")
        print(f"Wrote chart to {args.output}")


def _run_demo(output_dir: Path, seed: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    prices_path = output_dir / "synthetic_prices.csv"
    forecast_path = output_dir / "baseline_forecasts.csv"
    report_path = output_dir / "audit_report.json"
    bars = _synthetic_bars(seed)
    _write_bars(prices_path, bars)
    forecasts = baseline_forecasts(bars, lookback=20, horizon=3)
    write_forecasts(forecast_path, forecasts)
    result = evaluate_forecasts(forecasts, block_length=5, resamples=1_000, seed=seed)
    report = {
        "schema_version": 1,
        "tool_version": __version__,
        "data_notice": "Deterministic synthetic data for a software smoke test. Not market evidence.",
        "input_sha256": _sha256(prices_path),
        "config": {"lookback": 20, "horizon": 3, "stride": 1, "seed": seed},
        **result,
    }
    _write_json(report_path, report)
    print(json.dumps(report, indent=2))
    print(f"\nArtifacts written to {output_dir}")


def _synthetic_bars(seed: int) -> list[PriceBar]:
    rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 1, tzinfo=UTC)
    assets = ("ASSET_A", "ASSET_B", "ASSET_C", "ASSET_D")
    drift = (0.0008, -0.0002, 0.0004, 0.0)
    bars: list[PriceBar] = []
    for asset_index, asset in enumerate(assets):
        close = 50.0 + asset_index * 20
        for day in range(150):
            timestamp = start + timedelta(days=day)
            open_price = close
            shock = float(rng.normal(0, 0.012))
            regime_shift = 0.0015 if day >= 95 and asset_index % 2 == 0 else 0.0
            close = open_price * math.exp(drift[asset_index] + regime_shift + shock)
            high = max(open_price, close) * 1.004
            low = min(open_price, close) * 0.996
            bars.append(
                PriceBar(
                    timestamp=timestamp,
                    asset=asset,
                    open=open_price,
                    high=high,
                    low=low,
                    close=close,
                    volume=float(10_000 + rng.integers(0, 2_000)),
                )
            )
    return bars


def _write_bars(path: Path, bars: list[PriceBar]) -> None:
    import csv
    from dataclasses import astuple

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("timestamp", "asset", "open", "high", "low", "close", "volume"))
        for bar in sorted(bars, key=lambda item: (item.asset, item.timestamp)):
            writer.writerow((bar.timestamp.isoformat(), *astuple(bar)[1:]))


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sidecar_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".run.json")


def _source_manifest_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".source.json")


def _optional_json(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _git_revision(repository: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _runtime_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for distribution in ("numpy", "pandas", "torch", "huggingface-hub"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
