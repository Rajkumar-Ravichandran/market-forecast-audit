# Kronos-mini post-training forecast audit

## Result

On this 10-asset daily crypto panel, Kronos-mini had higher five-day log-return error than both simple baselines. This is a negative result for this setup. It does not establish that the model is generally ineffective, and it does not measure a trading strategy.

| Model | Forecasts | Log-return MAE | Log-return RMSE | Direction accuracy | Mean daily RankIC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Last value | 1,780 | 0.06190 | 0.09233 | 49.16% | Not defined for constant cross-sectional forecasts |
| Historical drift | 1,780 | 0.06479 | 0.09532 | 49.89% | 0.0390 |
| Kronos-mini | 1,780 | 0.07647 | 0.11160 | 48.88% | -0.0421 |

Kronos-mini minus last-value MAE was `+0.01457`, with a paired four-date block bootstrap 95% interval of `[+0.01119, +0.01822]`. Historical drift minus last-value MAE was `+0.00289`, with a 95% interval of `[+0.00113, +0.00468]`. Positive values mean higher error. The interval is conditional on this sampled date panel. It does not account for model, asset-universe, or dataset selection.

![Forecast accuracy and paired error intervals](kronos-mini-posttraining-crypto.svg)

## Result slices

Kronos-mini MAE by target year was 0.09031 in 2024, 0.07536 in 2025, and 0.07014 in 2026. Its error was highest in the high-dispersion periods, with MAE 0.11026, compared with 0.05276 in low-dispersion periods. Dispersion is computed from realized returns across assets for each target date. This is a retrospective slice and cannot be used as a forecast-time feature.

Selected per-asset Kronos-mini MAE values were 0.10989 for ZECUSDT, 0.09003 for DOGEUSDT, 0.03373 for TRXUSDT, and 0.03911 for BCHUSDT. These differences show why an aggregate score can hide variation across assets. All per-asset, year, horizon, and dispersion metrics are available in the [machine-readable report](kronos-mini-posttraining-crypto.json).

## Block-length sensitivity

The paired 95% interval remains above zero for both Kronos-mini and historical drift across all tested block lengths. Positive MAE delta means higher error than last-value. These are sensitivity checks on the same fixed forecast panel. They do not add new independent data or account for model or asset selection. I added this check after the original four-date result was available. Treat it as exploratory, not as a confirmatory test.

| Block length (target dates) | Model | MAE delta | 95% interval |
| ---: | --- | ---: | ---: |
| 1 | Kronos-mini | +0.01457 | [+0.01151, +0.01761] |
| 1 | historical-drift | +0.00289 | [+0.00107, +0.00471] |
| 2 | Kronos-mini | +0.01457 | [+0.01139, +0.01794] |
| 2 | historical-drift | +0.00289 | [+0.00122, +0.00460] |
| 4 | Kronos-mini | +0.01457 | [+0.01119, +0.01822] |
| 4 | historical-drift | +0.00289 | [+0.00113, +0.00468] |
| 8 | Kronos-mini | +0.01457 | [+0.01106, +0.01826] |
| 8 | historical-drift | +0.00289 | [+0.00116, +0.00463] |
| 16 | Kronos-mini | +0.01457 | [+0.01141, +0.01820] |
| 16 | historical-drift | +0.00289 | [+0.00131, +0.00457] |

## Evaluation design

- Data: 10 Binance spot pairs, daily candles, 1 January 2024 through 8 December 2026.
- Evaluation targets: 3 July 2024 through 5 December 2026.
- Forecast horizon: five daily steps, sampled every five days.
- Context: 90 daily bars.
- Model: `NeoQuasar/Kronos-mini`, one sample, temperature `0.6`, top-p `0.9`, CPU, seed `113`.
- Scores: log-return MAE and RMSE, direction accuracy, and daily cross-sectional RankIC. A target-date and horizon panel has RankIC only when at least three assets have non-constant ranks. This report uses one horizon.
- Uncertainty: 10,000 paired circular bootstrap resamples of four consecutive target dates. The implementation first averages error differences across assets within each date, then resamples dates. All assets for one date stay in the same cluster.
- Data snapshot: [`Speirsy11/crypto-dataset` commit `841a927536188d93d0e7d982654d7672d6c850a1](https://github.com/Speirsy11/crypto-dataset/tree/841a927536188d93d0e7d982654d7672d6c850a1). Its [license file at that commit](https://github.com/Speirsy11/crypto-dataset/blob/841a927536188d93d0e7d982654d7672d6c850a1/DATA_LICENSE) states CC0-1.0. The download script verifies the Git LFS pointer hash and byte count before it reads each partition.
- Model license: the [Kronos repository](https://github.com/shiyu-coder/Kronos) and [Kronos-mini model card](https://huggingface.co/NeoQuasar/Kronos-mini) state MIT. The audit does not include model source code or model weights.
- Paper: [Kronos, arXiv:2508.02739](https://arxiv.org/abs/2508.02739). The [upstream author states](https://github.com/shiyu-coder/Kronos/issues/117) that the training split ends in February 2024, validation covers March through May 2024, and out-of-sample evaluation begins in June. Our target dates begin in July 2024. This cutoff is source-reported and cannot be independently verified from the model weights or unpublished training data.

## Reproduction and provenance

Run `scripts/run_posttraining_audit.sh` after installing the `market-data` and `kronos` extras. It downloads data to a local cache and model files to the Hugging Face cache. It writes generated files under `/tmp` by default. No API key is required. The command records the model and tokenizer revisions, upstream code commit, input and forecast checksums, run settings, and runtime versions in sidecar JSON.

The result was produced with Python 3.15.3, NumPy 2.5.5, pandas 3.1.2, PyArrow 26.0.1, PyTorch 2.15.0, Hugging Face Hub 1.33.0, and certifi 2026.11.20. The model and tokenizer revisions were `f4e68697d9d5aed55cef5c96aabc3376bcad9f81` and `26966d0035065a0cae0ebad7af8ece35bc1fb51c`. The upstream implementation was at commit `67b630e67f6a18c9e9be918d9b4337c960db1e9a`.

Checksums for the inputs and forecasts used to produce the report:

| File | SHA-256 |
| --- | --- |
| Daily candle CSV | `0925271073c6d03957781c79c8bbe9704b9d6edb0070f76baa2a815611c19ee9` |
| Baseline forecasts | `98ca82e0bd93bda416c2170f40bc5d3df73ca2cdf87d1955b8e945fffeb4ace6` |
| Kronos-mini forecasts | `8eab78cd9c6f780552874a4bb73950234e8c2b62bea23c362f1b1a29ab178f9b` |

## Limits

This is one model checkpoint, one asset class, one sampling configuration, and one time window. The source dataset is a third-party snapshot of public market data. It may contain data-quality or survivorship limitations. The evaluation does not include fees, market impact, liquidity, taxes, portfolio construction, or a trading simulation. Forecast errors and RankIC do not show that a strategy can earn money. Do not use this report as investment advice.
