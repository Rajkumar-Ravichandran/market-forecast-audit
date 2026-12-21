# Market Forecast Audit

A local, reproducible audit harness for financial time-series forecasts. It checks data quality, compares forecasts with simple baselines, measures cross-sectional ranking quality, and tests whether results hold across time. It is designed for model evaluation, not trading advice.

## Why this project exists

Financial forecast papers can report strong aggregate results while hiding model failures across assets, regimes, forecast horizons, or later periods. This project makes those checks repeatable. It uses transparent baselines and a strict CSV contract. An optional Kronos adapter supports local evaluation. Core tests do not download a model or market data.

## Status

The local CSV validator, last-value and historical-drift baselines, log-return scores, cross-sectional RankIC, paired date-block bootstrap with block-length sensitivity, retrospective result slices, and deterministic synthetic CLI run are implemented. The optional Kronos adapter is available. One post-training evaluation is complete. See its report and limits below.

## Requirements

- Python 3.15 or newer
- NumPy 2.x
- No API key
- Model weights are not required for unit tests

Install the package in a virtual environment:

```bash
python3.15 -m venv .venv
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

Timestamps must be ISO-8601 and unique for each asset. Rows must be sorted by asset and timestamp. Prices must be finite and positive. The high and low columns must contain the open and close. Volume must be finite and non-negative. The CSV reader rejects duplicate headers and rows with extra values. Keep licensing and source details with any external dataset. Do not add private brokerage data or credentials.

Forecast errors are log-return errors. Direction accuracy counts each forecast as a hit when predicted and realized returns have the same sign. RankIC is Spearman correlation across assets within each target-date and horizon panel. Each panel needs at least three assets with non-constant ranks. A panel with more than one forecast for the same asset is ambiguous and does not contribute to RankIC; `ambiguous_rank_ic_panel_count` reports these panels. The paired bootstrap first averages asset-level error differences within each target date, then resamples circular blocks of dates. This keeps assets from one date in the same cluster. The regular interval measures sampling variation across this date panel.

## Run a local audit

Validate the input and create two transparent baselines:

```bash
market-audit validate prices.csv
market-audit baseline prices.csv artifacts/baselines.csv --lookback 90 --horizon 5
market-audit evaluate artifacts/baselines.csv --report artifacts/report.json \
  --block-length 4 --sensitivity-block-lengths 1 2 4 8 16 --resamples 2000 --seed 113
```

Forecast files use columns `asset,origin_timestamp,target_timestamp,horizon,origin_close,actual_close,model,predicted_close`. A model adapter can write the same format. The evaluator pairs model rows by asset, origin, and horizon. It rejects mismatched actual prices. It reports log-return MAE and RMSE, directional accuracy, cross-sectional RankIC, and a paired date-block bootstrap interval for MAE difference against `last-value`. It also reports paired intervals separately for each forecast horizon. Use these horizon-specific results when horizons have different error behavior. RankIC is computed separately for each target-date and horizon panel, so forecasts with different holding periods are not mixed. The JSON field `rank_ic_panel_count` counts panels with a defined RankIC. `mean_cross_sectional_rank_ic_ci` gives a 95% moving date-block bootstrap interval for the panel-weighted mean of the defined RankIC values. Each panel has equal weight, so a date with more defined horizon panels contributes more to the mean. The bootstrap resamples dates and keeps all of each sampled date’s defined horizon panels in one cluster. It preserves variable panel counts and recomputes the same panel-weighted mean in each resample. It uses the same `--block-length`, `--resamples`, and `--seed` settings as the MAE interval. It reports `not_evaluable` when fewer than two target dates have a defined RankIC. This interval describes panel sampling variation. It does not establish model superiority or account for model, asset, or dataset selection. The JSON report records baseline, candidate, paired, and unpaired forecast counts overall and by horizon. `complete_match` is true only when both models cover the same asset, origin, and horizon keys. Metrics use paired rows for model comparisons, while model-level scores use each model's available rows. The top-level interval pools the evaluated horizons and answers an overall question. SVG charts use selection-adjusted overall intervals when the report has enough bootstrap draws, then point to JSON for horizon-specific results. Optional block-length sensitivity reports the same pointwise interval for each requested length, both overall and by horizon. Include the primary length in this list to compare it directly. The sensitivity analysis measures dependence on this bootstrap setting. It does not account for model, asset, or dataset selection. Predeclare the lengths for confirmatory studies. Treat lengths chosen after results are visible as exploratory.

The `selection_adjustment` report section applies Bonferroni-corrected circular date-block bootstrap percentiles. The overall family covers every evaluated candidate model against the selected baseline. The horizon family covers every evaluated candidate-by-horizon comparison in the report. This adjusts for choosing a candidate or horizon after review. Each family uses a 95% familywise level and reports its comparison count. The correction keeps each comparison's available paired rows, including when panel coverage differs. It does not fix model, asset, or dataset selection before the supplied forecasts were created. When fewer than 10 bootstrap draws are expected in either adjusted tail, the family status is `insufficient_resamples` and the report asks for a larger `--resamples` value. A family with fewer than two evaluated comparisons has status `not_needed`.

Render a saved report as a standalone SVG with no charting dependency:

```bash
market-audit chart artifacts/report.json artifacts/report.svg
```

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
  --report artifacts/kronos-report.json --block-length 4 \
  --sensitivity-block-lengths 1 2 4 8 16 --resamples 10000 --seed 113
```

Public model files download from Hugging Face on first use. They need no API key. The sample `lookback` is within the mini model context. Check the source repository and checkpoint model cards before use because upstream versions and license details can change. The command records the upstream commit, model and tokenizer revisions, data hash, settings, device, and seed in sidecar JSON files.

## Limits

A backtest cannot prove future returns. This tool does not model taxes, market impact, liquidity constraints, survivorship bias, or every exchange rule. Add those limits to any report that uses the results.

## Reproduce the post-training test

The repository includes one local evaluation. The dataset is a pinned snapshot of Binance public daily candles. It covers BTC, ETH, SOL, BNB, XRP, TRX, DOGE, ZEC, ADA, and BCH. The [source repository](https://github.com/Speirsy11/crypto-dataset) declares the data CC0 in the [license file at the pinned commit](https://github.com/Speirsy11/crypto-dataset/blob/841a927536188d93d0e7d982654d7672d6c850a1/DATA_LICENSE) and records Binance public market-data endpoints as its source. The audit downloads data to a cache outside Git and checks each Git LFS SHA-256 before it reads a file. The project does not commit candle data.

The [Kronos authors state](https://github.com/shiyu-coder/Kronos/issues/117) that the training split ends in February 2024, validation covers March through May 2024, and the out-of-sample period starts in June 2024. This audit tests forecast targets from July 2024 through December 8, 2026. The cutoff is source-reported and is not independently verifiable from the model weights. The study covers 10 crypto assets. It does not test different asset classes or prove future performance. The upstream [Kronos implementation](https://github.com/shiyu-coder/Kronos) is separate from this audit harness. This project does not copy its code or model weights.

Install both optional dependency groups, then run:

```bash
python -m pip install -e '.[market-data,kronos]'
scripts/run_posttraining_audit.sh
```

The script expects the `market-forecast-audit` package to be installed in the active environment. It does not install packages or modify the Python environment.

The generated report gives negative evidence for this setup. Kronos-mini had higher five-day log-return error than the last-value and historical-drift baselines. Read the report for the scope and limits. Do not interpret forecast scores as evidence of trading profit.

The script fetches the pinned dataset and the pinned upstream Kronos source. Hugging Face model and tokenizer revisions are resolved and recorded in the Kronos forecast sidecar. The command uses CPU inference and a fixed seed. It writes all downloaded data and generated CSV files to paths under `/tmp`. No API key is used.

The [human-readable report](reports/kronos-mini-posttraining-crypto.md) and [machine-readable report](reports/kronos-mini-posttraining-crypto.json) record the data and forecast hashes, runtime versions, model and tokenizer revisions, source commit, sampling settings, and comparison limits. The [SVG summary](reports/kronos-mini-posttraining-crypto.svg) shows aggregate errors and paired uncertainty intervals. The reports include scores by asset, horizon, target year, and realized cross-sectional dispersion band. The dispersion bands use test-period outcomes for retrospective analysis. They are not information available at forecast time. The bootstrap interval resamples consecutive target-date blocks, with all assets for each date grouped together. The report also shows a sensitivity check for block lengths from one to sixteen target dates. The tested Kronos-mini checkpoint performed worse than both simple baselines on this evaluation window across the tested block lengths. This result applies only to this dataset, checkpoint, forecast setup, and period.

![Forecast accuracy and paired error intervals](reports/kronos-mini-posttraining-crypto.svg)
