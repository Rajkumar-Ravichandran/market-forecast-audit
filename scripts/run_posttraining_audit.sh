#!/bin/sh
set -eu

PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
DATA_FILE=${DATA_FILE:-/tmp/market-forecast-audit-binance-2024-2026.csv}
OUTPUT_DIR=${OUTPUT_DIR:-/tmp/market-forecast-audit-run}
KRONOS_DIR=${KRONOS_DIR:-$OUTPUT_DIR/upstream-Kronos}
KRONOS_COMMIT=67b630e67f6a18c9e9be918d9b4337c960db1e9a
MODEL_REVISION=f4e68697d9d5aed55cef5c96aabc3376bcad9f81
TOKENIZER_REVISION=26966d0035065a0cae0ebad7af8ece35bc1fb51c

cd "$PROJECT_ROOT"
python scripts/prepare_binance_data.py --output "$DATA_FILE"

if [ -d "$KRONOS_DIR/.git" ]; then
    CURRENT_COMMIT=$(git -C "$KRONOS_DIR" rev-parse HEAD)
    if [ "$CURRENT_COMMIT" != "$KRONOS_COMMIT" ]; then
        echo "Kronos checkout has commit $CURRENT_COMMIT, expected $KRONOS_COMMIT." >&2
        echo "Set KRONOS_DIR to a new, dedicated path. The existing checkout was not changed." >&2
        exit 2
    fi
elif [ -e "$KRONOS_DIR" ]; then
    echo "KRONOS_DIR exists and is not a Git checkout: $KRONOS_DIR" >&2
    exit 2
else
    mkdir -p "$(dirname -- "$KRONOS_DIR")"
    git clone --no-checkout git@github.com:shiyu-coder/Kronos.git "$KRONOS_DIR"
    git -C "$KRONOS_DIR" checkout --detach "$KRONOS_COMMIT"
fi

mkdir -p "$OUTPUT_DIR"
market-audit kronos "$DATA_FILE" "$OUTPUT_DIR/kronos.csv" \
    --upstream-repo "$KRONOS_DIR" \
    --model-revision "$MODEL_REVISION" \
    --tokenizer-revision "$TOKENIZER_REVISION" \
    --lookback 90 \
    --horizon 5 \
    --stride 5 \
    --evaluation-start 2024-07-01 \
    --evaluation-end 2026-12-08 \
    --sample-count 1 \
    --temperature 0.6 \
    --top-p 0.9 \
    --device cpu \
    --seed 113
market-audit baseline "$DATA_FILE" "$OUTPUT_DIR/baselines.csv" \
    --lookback 90 \
    --horizon 5 \
    --stride 5 \
    --evaluation-start 2024-07-01 \
    --evaluation-end 2026-12-08
market-audit evaluate "$OUTPUT_DIR/baselines.csv" "$OUTPUT_DIR/kronos.csv" \
    --report "$OUTPUT_DIR/report.json" \
    --block-length 4 \
    --sensitivity-block-lengths 1 2 4 8 16 \
    --resamples 10000 \
    --seed 113

python - "$OUTPUT_DIR/report.json" <<'PY'
import json
import sys
from pathlib import Path

report_path = Path(sys.argv[1])
report = json.loads(report_path.read_text(encoding="utf-8"))
report["analysis_notes"] = [
    "Block-length sensitivity was added after the original four-date result was available. "
    "Treat it as exploratory, not as a confirmatory test."
]
report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
