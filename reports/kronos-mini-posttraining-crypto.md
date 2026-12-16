# Kronos-mini post-training forecast audit

## Result

On this 10-asset, daily crypto panel, Kronos-mini had higher five-day log-return error than both simple baselines. This is a negative result for this setup. It does not establish that the model is generally ineffective, and it does not measure a trading strategy.

| Model | Forecasts | Log-return MAE | Log-return RMSE | Direction accuracy | Mean daily RankIC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Last value | 1,780 | 0.06190 | 0.09233 | 49.16% | Not defined for constant cross-sectional forecasts |
| Historical drift | 1,780 | 0.06479 | 0.09532 | 49.89% | 0.0390 |
| Kronos-mini | 1,780 | 0.07718 | 0.11279 | 47.87% | -0.0257 |

Kronos-mini minus last-value MAE was `+0.01528`, with a paired four-date block bootstrap 95% interval of `[+0.01219, +0.01869]`. Positive values mean higher error. Historical drift minus last-value MAE was `+0.00289`, with a 95% interval of `[+0.00113, +0.00468]`.

## Evaluation design

- Data: 10 Binance spot pairs, daily candles, 1 January 2024 through 8 December 2026.
- Evaluation targets: 3 July 2024 through 5 December 2026.
- Forecast horizon: five daily steps, sampled every five days.
- Context: 90 daily bars.
- Model: `NeoQuasar/Kronos-mini`, one sample, temperature `0.6`, top-p `0.9`, CPU, seed `113`.
- Uncertainty: 10,000 paired circular bootstrap resamples of four consecutive target dates. All assets on one date stay in the same cluster. The interval is conditional on this sampled date panel and does not account for model, asset-universe, or dataset selection.
- Data snapshot: `Speirsy11/crypto-dataset` commit `841a927536188d93d0e7d982654d7672d6c850a1`. The source repository states CC0-1.0. The download script verifies the Git LFS pointer hash and byte count before it reads each partition.
- Paper: [Kronos, arXiv:2508.02739](https://arxiv.org/abs/2508.02739). The paper reports pretraining data through June 2024. This audit uses later target dates.

## Reproduction and provenance

Run `scripts/run_posttraining_audit.sh` after installing the `market-data` and `kronos` extras. It downloads the data to a local cache and model files to the Hugging Face cache. It writes generated files under `/tmp` by default. No API key is required. The command records the model and tokenizer revisions, the upstream code commit, input and forecast checksums, and run settings in sidecar JSON.

The result was produced with Python 3.12.4, NumPy 2.0.0, pandas 2.2.2, and PyTorch 2.3.1. The model and tokenizer revisions were `f4e68697d9d5aed55cef5c96aabc3376bcad9f81` and `26966d0035065a0cae0ebad7af8ece35bc1fb51c`. The upstream implementation was at commit `67b630e67f6a18c9e9be918d9b4337c960db1e9a`.

Checksums for the inputs and forecasts used to produce the report:

| File | SHA-256 |
| --- | --- |
| Daily candle CSV | `0925271073c6d03957781c79c8bbe9704b9d6edb0070f76baa2a815611c19ee9` |
| Baseline forecasts | `98ca82e0bd93bda416c2170f40bc5d3df73ca2cdf87d1955b8e945fffeb4ace6` |
| Kronos-mini forecasts | `3416431621d5612eec78eb8564ace988fb36c6f1902e4001e53f104d95d1c2e5` |

## Limits

This is one model checkpoint, one asset class, one sampling configuration, and one time window. The source dataset is a third-party snapshot of public market data. It may contain data-quality or survivorship limitations. The evaluation does not include fees, market impact, liquidity, taxes, portfolio construction, or a trading simulation. Forecast errors and RankIC do not show that a strategy can earn money. Do not use this report as investment advice.
