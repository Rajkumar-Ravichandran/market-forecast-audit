import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import prepare_binance_data as fetcher


class LfsDatasetFetcherTests(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("certifi"),
        "requires the optional market-data extra",
    )
    def test_ssl_context_verifies_public_certificates_and_hostnames(self):
        context = fetcher._ssl_context()

        self.assertEqual(context.verify_mode, fetcher.ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)

    def test_parses_valid_lfs_pointer(self):
        payload = b"example parquet bytes"
        pointer = (
            "version https://git-lfs.github.com/spec/v1\n"
            f"oid sha256:{hashlib.sha256(payload).hexdigest()}\n"
            f"size {len(payload)}\n"
        ).encode()

        self.assertEqual(
            fetcher.parse_lfs_pointer(pointer),
            (hashlib.sha256(payload).hexdigest(), len(payload)),
        )

    def test_rejects_invalid_pointer(self):
        with self.assertRaisesRegex(ValueError, "valid Git LFS pointer"):
            fetcher.parse_lfs_pointer(b"not a pointer")

    def test_pinned_file_manifest_has_expected_scope(self):
        paths = fetcher._relative_files()

        self.assertEqual(len(paths), 360)
        self.assertIn(
            "data/interval_id=1d/symbol_id=BTCUSDT/year=2024/month=01/BTCUSDT-1d-2024-01.parquet",
            paths,
        )
        self.assertIn(
            "data/interval_id=1d/symbol_id=BCHUSDT/year=2026/month=12/BCHUSDT-1d-2026-12.parquet",
            paths,
        )

    def test_download_verifies_sha256_and_uses_cache(self):
        data = b"minimal parquet fixture"
        digest = hashlib.sha256(data).hexdigest()
        pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {len(data)}\n".encode()
        relative = "data/one.parquet"
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(fetcher, "_fetch", return_value=pointer),
            patch.object(
                fetcher, "_ssl_context", return_value=fetcher.ssl.create_default_context()
            ),
            patch.object(fetcher.urllib.request, "urlopen") as urlopen,
        ):
            urlopen.return_value.__enter__.return_value.read.side_effect = [data, b""]
            path = fetcher._verified_download(relative, Path(directory))
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(fetcher._verified_download(relative, Path(directory)), path)
            urlopen.assert_called_once()

    def test_rejects_corrupt_download(self):
        data = b"expected"
        pointer = (
            "version https://git-lfs.github.com/spec/v1\n"
            f"oid sha256:{hashlib.sha256(data).hexdigest()}\nsize {len(data)}\n"
        ).encode()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(fetcher, "_fetch", return_value=pointer),
            patch.object(
                fetcher, "_ssl_context", return_value=fetcher.ssl.create_default_context()
            ),
            patch.object(fetcher.urllib.request, "urlopen") as urlopen,
        ):
            urlopen.return_value.__enter__.return_value.read.side_effect = [
                b"corrupt",
                b"",
                b"corrupt",
                b"",
                b"corrupt",
                b"",
            ]
            with self.assertRaisesRegex(RuntimeError, "checksum or size mismatch"):
                fetcher._verified_download("data/bad.parquet", Path(directory))
            self.assertFalse((Path(directory) / "data/bad.parquet").exists())


if __name__ == "__main__":
    unittest.main()
