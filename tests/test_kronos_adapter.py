import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from market_forecast_audit.data import PriceBar
from market_forecast_audit.kronos import kronos_forecasts, load_kronos_predictor


class FakeSeries(list):
    @property
    def iloc(self):
        return self


class FakeOutput(dict):
    def __len__(self):
        return len(self["close"])


class FakePandas:
    @staticmethod
    def DataFrame(data):
        return data

    @staticmethod
    def Series(data):
        return data


class FakePredictor:
    def __init__(self, close=None):
        self.calls = []
        self.close = close

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        horizon = kwargs["pred_len"]
        value = self.close if self.close is not None else [200.0] * horizon
        return FakeOutput(close=FakeSeries(value))


class FakeBatchPredictor(FakePredictor):
    def __init__(self, outputs=None):
        super().__init__()
        self.batch_calls = []
        self.outputs = outputs

    def predict_batch(self, **kwargs):
        self.batch_calls.append(kwargs)
        count = len(kwargs["df_list"])
        return self.outputs if self.outputs is not None else [
            FakeOutput(close=FakeSeries([200.0] * kwargs["pred_len"])) for _ in range(count)
        ]


class KronosAdapterTests(unittest.TestCase):
    def bars(self, count=10):
        start = datetime(2025, 1, 1, tzinfo=UTC)
        return [
            PriceBar(start + timedelta(days=index), "AAA", 100 + index, 101 + index,
                     99 + index, 100 + index, 1_000)
            for index in range(count)
        ]

    def test_forecasts_align_history_target_and_sampling_options(self):
        predictor = FakePredictor()
        rows = kronos_forecasts(
            self.bars(), predictor, lookback=4, horizon=2, temperature=0.7,
            top_p=0.95, sample_count=2, pandas_module=FakePandas,
        )

        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0].origin_close, 103)
        self.assertEqual(rows[0].actual_close, 105)
        self.assertEqual(rows[0].predicted_close, 200)
        self.assertEqual(len(predictor.calls[0]["df"]["close"]), 4)
        self.assertEqual(predictor.calls[0]["pred_len"], 2)
        self.assertEqual(predictor.calls[0]["T"], 0.7)
        self.assertEqual(predictor.calls[0]["top_p"], 0.95)
        self.assertEqual(predictor.calls[0]["sample_count"], 2)
        self.assertFalse(predictor.calls[0]["verbose"])

    def test_rejects_bad_windows_and_non_chronological_input(self):
        with self.assertRaisesRegex(ValueError, "lookback"):
            kronos_forecasts(self.bars(), FakePredictor(), lookback=1, pandas_module=FakePandas)
        rows = self.bars()
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaisesRegex(ValueError, "sorted by unique timestamp"):
            kronos_forecasts(rows, FakePredictor(), lookback=4, pandas_module=FakePandas)

    def test_batches_windows_and_checks_batch_output_count(self):
        predictor = FakeBatchPredictor()
        rows = kronos_forecasts(
            self.bars(), predictor, lookback=4, horizon=2, pandas_module=FakePandas
        )

        self.assertEqual(len(rows), 5)
        self.assertEqual(len(predictor.batch_calls), 1)
        self.assertEqual(len(predictor.batch_calls[0]["df_list"]), 5)
        predictor = FakeBatchPredictor(outputs=[])
        with self.assertRaisesRegex(ValueError, "batch output count"):
            kronos_forecasts(
                self.bars(), predictor, lookback=4, horizon=2, pandas_module=FakePandas
            )

    def test_rejects_invalid_forecast_shape_and_price(self):
        with self.assertRaisesRegex(ValueError, "one close forecast"):
            kronos_forecasts(
                self.bars(), FakePredictor(close=[100]), lookback=4, horizon=2,
                pandas_module=FakePandas,
            )
        with self.assertRaisesRegex(ValueError, "non-positive"):
            kronos_forecasts(
                self.bars(), FakePredictor(close=[100, 0]), lookback=4, horizon=2,
                pandas_module=FakePandas,
            )

    def test_loader_rejects_non_kronos_directory(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(ValueError, "does not contain a model folder"),
        ):
            load_kronos_predictor(Path(directory))

    def test_loader_uses_pinned_model_revisions_without_latest_lookup(self):
        model_module = ModuleType("model")
        model_module.Kronos = type(
            "Kronos", (), {"from_pretrained": staticmethod(lambda *args, **kwargs: (args, kwargs))}
        )
        model_module.KronosTokenizer = type(
            "KronosTokenizer",
            (),
            {"from_pretrained": staticmethod(lambda *args, **kwargs: (args, kwargs))},
        )
        model_module.KronosPredictor = lambda model, tokenizer, **kwargs: (model, tokenizer, kwargs)
        hub_module = ModuleType("huggingface_hub")
        hub_module.HfApi = lambda: (_ for _ in ()).throw(
            AssertionError("pinned run must not resolve latest revisions")
        )

        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "model").mkdir()
            with patch.dict("sys.modules", {"model": model_module, "huggingface_hub": hub_module}):
                runtime = load_kronos_predictor(
                    directory,
                    model_revision="model-commit",
                    tokenizer_revision="tokenizer-commit",
                )

        self.assertEqual(runtime.model_revision, "model-commit")
        self.assertEqual(runtime.tokenizer_revision, "tokenizer-commit")
        self.assertEqual(runtime.predictor[0][1]["revision"], "model-commit")
        self.assertEqual(runtime.predictor[1][1]["revision"], "tokenizer-commit")


if __name__ == "__main__":
    unittest.main()
