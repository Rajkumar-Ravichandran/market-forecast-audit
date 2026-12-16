"""Download and verify the pinned CC0 Binance daily candle snapshot."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import ssl
import tempfile
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

SOURCE_REPOSITORY = "Speirsy11/crypto-dataset"
SOURCE_COMMIT = "841a927536188d93d0e7d982654d7672d6c850a1"
SYMBOLS = (
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "TRXUSDT", "DOGEUSDT", "ZECUSDT", "ADAUSDT", "BCHUSDT",
)
YEARS = range(2024, 2027)
MONTHS = range(1, 13)
USER_AGENT = "market-forecast-audit/0.1 (public research dataset fetcher)"


@lru_cache(maxsize=1)
def _ssl_context() -> ssl.SSLContext:
    """Use certifi roots when the Python installation has no CA bundle."""
    try:
        import certifi
    except ImportError as error:
        raise RuntimeError("install the optional [market-data] dependencies first") from error
    return ssl.create_default_context(cafile=certifi.where())


def parse_lfs_pointer(pointer: bytes) -> tuple[str, int]:
    """Read the content hash and size from a Git LFS pointer."""
    text = pointer.decode("ascii", errors="strict")
    digest = re.search(r"^oid sha256:([0-9a-f]{64})$", text, re.MULTILINE)
    size = re.search(r"^size (\d+)$", text, re.MULTILINE)
    if not text.startswith("version https://git-lfs.github.com/spec/v1\n") or not digest or not size:
        raise ValueError("source did not return a valid Git LFS pointer")
    return digest.group(1), int(size.group(1))


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60, context=_ssl_context()) as response:
        return response.read()


def _verified_download(relative_path: str, cache_dir: Path) -> Path:
    base = f"https://raw.githubusercontent.com/{SOURCE_REPOSITORY}/{SOURCE_COMMIT}"
    pointer = _fetch(f"{base}/{relative_path}")
    expected_hash, expected_size = parse_lfs_pointer(pointer)
    target = cache_dir / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and _hash_file(target) == expected_hash and target.stat().st_size == expected_size:
        return target

    media = f"https://media.githubusercontent.com/media/{SOURCE_REPOSITORY}/{SOURCE_COMMIT}/{relative_path}"
    last_error: Exception | None = None
    for attempt in range(3):
        temporary_name: str | None = None
        try:
            request = urllib.request.Request(media, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120, context=_ssl_context()) as response:
                digest = hashlib.sha256()
                size = 0
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
                    temporary_name = temp.name
                    while chunk := response.read(1024 * 1024):
                        digest.update(chunk)
                        size += len(chunk)
                        temp.write(chunk)
            if size != expected_size or digest.hexdigest() != expected_hash:
                raise ValueError(f"download checksum or size mismatch for {relative_path}")
            os.replace(temporary_name, target)
            return target
        except (OSError, urllib.error.URLError, ValueError) as error:
            last_error = error
            if temporary_name and os.path.exists(temporary_name):
                os.unlink(temporary_name)
    raise RuntimeError(f"could not fetch {relative_path}: {last_error}")


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_files() -> list[str]:
    return [
        f"data/interval_id=1d/symbol_id={symbol}/year={year}/month={month:02d}/{symbol}-1d-{year}-{month:02d}.parquet"
        for symbol in SYMBOLS
        for year in YEARS
        for month in MONTHS
    ]


def prepare_dataset(output: Path, cache_dir: Path) -> dict[str, object]:
    try:
        import pandas as pd
    except ImportError as error:
        raise RuntimeError("install the optional [market-data] dependencies first") from error

    cache_dir.mkdir(parents=True, exist_ok=True)
    relative_files = _relative_files()
    fetched: dict[str, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(_verified_download, relative, cache_dir): relative
            for relative in relative_files
        }
        for future in concurrent.futures.as_completed(futures):
            relative = futures[future]
            fetched[relative] = future.result()

    frames = []
    for symbol in SYMBOLS:
        files = [fetched[relative] for relative in relative_files if f"symbol_id={symbol}/" in relative]
        frame = pd.concat((pd.read_parquet(path) for path in files), ignore_index=True)
        if frame.empty or frame["symbol"].nunique() != 1 or frame["symbol"].iloc[0] != symbol:
            raise ValueError(f"unexpected rows in the downloaded {symbol} partitions")
        frames.append(
            frame.rename(columns={"symbol": "asset"})[
                ["timestamp", "asset", "open", "high", "low", "close", "volume"]
            ]
        )

    data = pd.concat(frames, ignore_index=True).sort_values(["asset", "timestamp"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", newline="", encoding="utf-8", dir=output.parent, delete=False
    ) as temp:
        temporary_csv = Path(temp.name)
        data.to_csv(temp, index=False, date_format="%Y-%m-%dT%H:%M:%S%z")
    os.replace(temporary_csv, output)

    manifest = {
        "dataset": f"https://github.com/{SOURCE_REPOSITORY}",
        "dataset_commit": SOURCE_COMMIT,
        "data_license": "CC0-1.0, as stated by the source repository",
        "symbols": list(SYMBOLS),
        "interval": "1d",
        "partitions": len(relative_files),
        "row_count": len(data),
        "runtime_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "pyarrow": importlib.metadata.version("pyarrow"),
            "certifi": importlib.metadata.version("certifi"),
        },
        "first_timestamp": data["timestamp"].min().isoformat(),
        "last_timestamp": data["timestamp"].max().isoformat(),
        "output_sha256": _hash_file(output),
        "warning": "Verify the source terms and data lineage before reuse. The data is not included in this repository.",
    }
    manifest_path = output.with_suffix(output.suffix + ".source.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="destination CSV path")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "market-forecast-audit" / SOURCE_COMMIT,
    )
    args = parser.parse_args()
    print(json.dumps(prepare_dataset(args.output, args.cache_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
