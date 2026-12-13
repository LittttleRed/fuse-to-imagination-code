#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
TEST_TIMEOUT_SECONDS="${TEST_TIMEOUT_SECONDS:-}"

cd "$REPO_ROOT"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python executable not found or not executable: $PYTHON_BIN" >&2
    exit 1
fi

run_with_timeout() {
    if [[ -n "$TEST_TIMEOUT_SECONDS" ]] && command -v timeout >/dev/null 2>&1; then
        timeout "$TEST_TIMEOUT_SECONDS" "$@"
    else
        "$@"
    fi
}

echo "[check] provider and combine_bev unit tests"
run_with_timeout "$PYTHON_BIN" -m pytest \
    tests/provider/test_sam2.py \
    tests/provider/test_vlm.py \
    tests/provider/test_seedream.py \
    tests/data/combine_bev \
    tests/data/utils/test_artifact_store.py \
    tests/data/utils/test_vision.py \
    "$@"

echo "[check] ok"
