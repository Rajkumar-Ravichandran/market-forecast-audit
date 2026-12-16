# Market Forecast Audit

A local, reproducible audit harness for financial time-series forecasts. It checks data quality, compares forecasts with simple baselines, measures cross-sectional ranking quality, and tests whether results hold across time. It is designed for model evaluation, not trading advice.

## Why this project exists

Financial forecast papers can report strong aggregate results while hiding model failures across assets, regimes, forecast horizons, or later periods. This project makes those checks repeatable. It uses transparent baselines and a strict CSV contract. An optional Kronos adapter supports local evaluation. Core tests do not download a model or market data.

## Project plan

1. Validate OHLCV input and prevent duplicate, invalid, or unordered observations.
2. Create chronological rolling-origin forecasts with explicit target timestamps.
3. Compare models with last-value and historical-drift baselines using return-space errors and cross-sectional RankIC.
4. Measure uncertainty with date-block bootstrap intervals, not independent row resampling.
5. Use an optional Kronos adapter and keep pretrained weights and data outside Git.
6. Publish an evidence report from a named, reproducible data source and time window. Do not claim trading value from forecast metrics alone.

## Status

The local CSV validator, last-value and historical-drift baselines, log-return scores, cross-sectional RankIC, paired date-block bootstrap, and deterministic synthetic CLI run are implemented. The optional Kronos adapter is available. One post-training evaluation is complete. See its report and limits below.

## Requirements

- Python 3.12 or newer
- NumPy 2.x
- No API key
- Model weights are not required for unit tests

Install the package in a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
python -m market_forecast_audit.cli demo --output-dir /tmp/market-audit-demo
```

The demo creates a synthetic four-asset panel and writes prices, baseline forecasts, and a JSON report. The report marks the data as synthetic. It is a software check, not evidence about a market model.

## Data format

Use a UTF-8 CSV with these required columns:

```text
timestamp,asset,open,high,low,close,volume
```

Timestamps must be ISO-8601 and unique for each asset. Rows must be sorted by asset and timestamp. Prices must be finite and positive. The high and low columns must contain the open and close. Volume must be finite and non-negative. Keep licensing and source details with any external dataset. Do not add private brokerage data or credentials.

## Run a local audit

Validate the input and create two transparent baselines:

```bash
market-audit validate prices.csv
market-audit baseline prices.csv artifacts/baselines.csv --lookback 90 --horizon 5
market-audit evaluate artifacts/baselines.csv --report artifacts/report.json --resamples 2000 --seed 113
```

Forecast files use columns `asset,origin_timestamp,target_timestamp,horizon,origin_close,actual_close,model,predicted_close`. A model adapter can write the same format. The evaluator pairs model rows by asset, origin, and horizon. It rejects mismatched actual prices. It reports log-return MAE and RMSE, directional accuracy, cross-sectional RankIC, and a paired date-block bootstrap interval for MAE difference against `last-value`.

## Optional Kronos integration

The model code and model weights stay outside this repository. The core tests do not install them. Install the optional dependencies and clone the upstream project:

```bash
python -m pip install -e '.[kronos]'
git clone https://github.com/shiyu-coder/Kronos.git /tmp/Kronos
market-audit kronos prices.csv artifacts/kronos.csv \
  --upstream-repo /tmp/Kronos --lookback 256 --horizon 5 \
  --model-id NeoQuasar/Kronos-mini \
  --tokenizer-id NeoQuasar/Kronos-Tokenizer-2k
market-audit baseline prices.csv artifacts/baselines.csv --lookback 256 --horizon 5
market-audit evaluate artifacts/baselines.csv artifacts/kronos.csv \
  --report artifacts/kronos-report.json
```

Public model files download from Hugging Face on first use. They need no API key. The sample `lookback` is within the mini model context. Check the source repository and checkpoint model cards before use because upstream versions and license details can change. The command records the upstream commit, model and tokenizer revisions, data hash, settings, device, and seed in sidecar JSON files.

## Limits

A backtest cannot prove future returns. This tool does not model taxes, market impact, liquidity constraints, survivorship bias, or every exchange rule. Add those limits to any report that uses the results.

## Reproduce the post-training test

The repository includes one real local evaluation. The dataset is a pinned snapshot of Binance public daily candles. It covers BTC, ETH, SOL, BNB, XRP, TRX, DOGE, ZEC, ADA, and BCH. The [source repository](https://github.com/Speirsy11/crypto-dataset) declares the data CC0 in its [data license](https://github.com/Speirsy11/crypto-dataset/blob/main/DATA_LICENSE) and records Binance public market-data endpoints as its source. The audit downloads the data to a cache outside Git and checks each Git LFS SHA-256 before it reads a file. The project does not commit the candle data.

The [Kronos paper](https://arxiv.org/abs/2508.02739) states that pretraining data ends in June 2024. This audit tests forecast targets from July 2024 through December 8, 2026. It tests later dates for these 10 crypto assets. It does not test different asset classes or prove future performance. The upstream [Kronos implementation](https://github.com/shiyu-coder/Kronos) is separate from this audit harness. This project does not copy its code or model weights.

Install both optional dependency groups, then run:

```bash
python -m pip install -e '.[market-data,kronos]'
scripts/run_posttraining_audit.sh
```

The generated report gives negative evidence for this setup. Kronos-mini had higher five-day log-return error than the last-value and historical-drift baselines. Read the report for the scope and limits. Do not interpret forecast scores as evidence of trading profit.

The script fetches the pinned dataset and the pinned upstream Kronos source. Hugging Face model and tokenizer revisions are resolved and recorded in the Kronos forecast sidecar. The command uses CPU inference and a fixed seed. It writes all downloaded data and generated CSV files to paths under `/tmp`. No API key is used.

The result report is [reports/kronos-mini-posttraining-crypto.md](reports/kronos-mini-posttraining-crypto.md). It records the exact data hash, model and tokenizer revisions, source commit, sampling settings, and comparison limits. The report does not claim trading value. The bootstrap interval measures return-forecast MAE difference by date blocks, with all assets for a target date grouped together. The tested Kronos-mini checkpoint performed worse than both simple baselines on this evaluation window. This result applies only to this dataset, checkpoint, forecast setup, and period.
