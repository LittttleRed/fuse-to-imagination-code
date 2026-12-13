#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$WORKSPACE_ROOT/tools/third_party/Qwen-Image-2.1/.venv-standalone/bin/python}"
MODEL_ID="Qwen/Qwen-Image-2.1"
MODEL_REVISION="790c92633540aa0cb11d9abf19eb46d861714758"
MANIFEST_PATH="${MANIFEST_PATH:-$WORKSPACE_ROOT/checkpoints/Qwen-Image-2.1/download-manifest.json}"
MAX_DOWNLOAD_ATTEMPTS="${MAX_DOWNLOAD_ATTEMPTS:-8}"
XET_ATTEMPTS="${XET_ATTEMPTS:-1}"
RETRY_DELAY_SECONDS="${RETRY_DELAY_SECONDS:-5}"
HF_MAX_WORKERS="${HF_MAX_WORKERS:-2}"

export HF_HOME="${QWEN_IMAGE_HF_HOME:-${HF_HOME:-$HOME/.cache/huggingface}}"
export HF_HUB_CACHE="${QWEN_IMAGE_HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_XET_CACHE="${QWEN_IMAGE_HF_XET_CACHE:-$HF_HOME/xet}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-600}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-0}"
export HF_XET_NUM_CONCURRENT_RANGE_GETS="${HF_XET_NUM_CONCURRENT_RANGE_GETS:-4}"

if [[ ! -x "$PYTHON_BIN" ]]; then
    printf 'Qwen runtime is missing: %s\nRun make qwen-image first.\n' \
        "$PYTHON_BIN" >&2
    exit 1
fi
for variable_name in \
    MAX_DOWNLOAD_ATTEMPTS \
    XET_ATTEMPTS \
    RETRY_DELAY_SECONDS \
    HF_MAX_WORKERS; do
    value="${!variable_name}"
    if [[ ! "$value" =~ ^[0-9]+$ ]]; then
        printf '%s must be a non-negative integer, got %s\n' \
            "$variable_name" "$value" >&2
        exit 1
    fi
done
if (( MAX_DOWNLOAD_ATTEMPTS < 1 || HF_MAX_WORKERS < 1 )); then
    printf 'MAX_DOWNLOAD_ATTEMPTS and HF_MAX_WORKERS must be positive.\n' >&2
    exit 1
fi

mkdir -p "$(dirname -- "$MANIFEST_PATH")" "$HF_HUB_CACHE" "$HF_XET_CACHE"
printf 'Qwen checkpoint manifest: %s\n' "$MANIFEST_PATH"
printf 'Hugging Face cache: %s\n' "$HF_HOME"

download_once() {
    local disable_xet="$1"
    HF_HUB_DISABLE_XET="$disable_xet" "$PYTHON_BIN" - \
        "$MODEL_ID" \
        "$MODEL_REVISION" \
        "$HF_MAX_WORKERS" \
        "$MANIFEST_PATH" <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from huggingface_hub import snapshot_download


model_id = sys.argv[1]
revision = sys.argv[2]
max_workers = int(sys.argv[3])
manifest_path = Path(sys.argv[4]).resolve()
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def validate_snapshot(snapshot: Path) -> tuple[list[Path], int]:
    required = (
        snapshot / "model_index.json",
        snapshot / "transformer/config.json",
        snapshot / "text_encoder/config.json",
        snapshot / "vae/config.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"incomplete Qwen checkpoint; missing: {missing}")
    weights = sorted(snapshot.rglob("*.safetensors"))
    size = sum(path.stat().st_size for path in weights)
    if size < 25 * 1024**3:
        raise RuntimeError(
            f"Qwen weights are unexpectedly small: {size / 1024**3:.2f} GiB"
        )
    return weights, size


if manifest_path.is_file():
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    snapshot_value = existing.get("snapshot_path")
    if (
        existing.get("model_id") == model_id
        and existing.get("resolved_revision") == revision
        and isinstance(snapshot_value, str)
    ):
        snapshot = Path(snapshot_value)
        try:
            weights, size = validate_snapshot(snapshot)
        except RuntimeError:
            pass
        else:
            print(f"Reusing Qwen checkpoint: {snapshot}")
            print(f"Safetensors: {len(weights)} files, {size / 1024**3:.2f} GiB")
            raise SystemExit(0)

snapshot = Path(
    snapshot_download(
        repo_id=model_id,
        revision=revision,
        max_workers=max_workers,
        token=token,
    )
).resolve()
weights, size = validate_snapshot(snapshot)
payload = {
    "schema_version": "qwen_image_2_1/download_manifest/v1",
    "model_id": model_id,
    "requested_revision": revision,
    "resolved_revision": revision,
    "snapshot_path": str(snapshot),
    "safetensors_files": len(weights),
    "safetensors_size_bytes": size,
}
temporary = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
temporary.write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
temporary.replace(manifest_path)
print(f"Checkpoint ready: {snapshot}")
print(f"Safetensors: {len(weights)} files, {size / 1024**3:.2f} GiB")
PY
}

unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
success=0
for ((attempt = 1; attempt <= MAX_DOWNLOAD_ATTEMPTS; attempt++)); do
    disable_xet="${HF_HUB_DISABLE_XET:-0}"
    if (( attempt > XET_ATTEMPTS )); then
        disable_xet=1
    fi
    printf 'Download attempt %d/%d (HF_HUB_DISABLE_XET=%s).\n' \
        "$attempt" "$MAX_DOWNLOAD_ATTEMPTS" "$disable_xet"
    if download_once "$disable_xet"; then
        success=1
        break
    fi
    if (( attempt < MAX_DOWNLOAD_ATTEMPTS )); then
        delay=$((RETRY_DELAY_SECONDS * 2 ** (attempt - 1)))
        if (( delay > 120 )); then
            delay=120
        fi
        printf 'Download failed; retrying in %ds with partial cache retained.\n' \
            "$delay" >&2
        sleep "$delay"
    fi
done
if (( success == 0 )); then
    printf 'Qwen checkpoint download failed after %d attempts.\n' \
        "$MAX_DOWNLOAD_ATTEMPTS" >&2
    exit 1
fi
