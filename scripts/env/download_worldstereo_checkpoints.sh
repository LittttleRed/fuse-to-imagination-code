#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$WORKSPACE_ROOT/tools/third_party/WorldStereo-official/.venv/bin/python}"
MODEL_ROOT="${MODEL_ROOT:-$WORKSPACE_ROOT/checkpoints/WorldStereo}"
MODEL_REVISION="${MODEL_REVISION:-ac2ad97ecb043fe80c2f19cd1898006becb9d66e}"
MAX_DOWNLOAD_ATTEMPTS="${MAX_DOWNLOAD_ATTEMPTS:-8}"
XET_ATTEMPTS="${XET_ATTEMPTS:-1}"
RETRY_DELAY_SECONDS="${RETRY_DELAY_SECONDS:-5}"
HF_MAX_WORKERS="${HF_MAX_WORKERS:-2}"

WORLDSTEREO_HF_HOME="${WORLDSTEREO_HF_HOME:-${HF_HOME:-$HOME/.cache/huggingface}}"
export HF_HOME="$WORLDSTEREO_HF_HOME"
export HF_HUB_CACHE="${WORLDSTEREO_HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_XET_CACHE="${WORLDSTEREO_HF_XET_CACHE:-$HF_HOME/xet}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-600}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-0}"
export HF_XET_NUM_CONCURRENT_RANGE_GETS="${HF_XET_NUM_CONCURRENT_RANGE_GETS:-4}"

if [[ ! -x "$PYTHON_BIN" ]]; then
    printf 'Project Python environment is missing: %s\n' "$PYTHON_BIN" >&2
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

unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
mkdir -p "$MODEL_ROOT" "$HF_HUB_CACHE" "$HF_XET_CACHE"
printf 'WorldStereo model root: %s\n' "$MODEL_ROOT"
printf 'Hugging Face cache: %s\n' "$HF_HOME"

download_once() {
    local disable_xet="$1"
    HF_HUB_DISABLE_XET="$disable_xet" "$PYTHON_BIN" - \
        "$MODEL_ROOT" "$MODEL_REVISION" "$HF_MAX_WORKERS" <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

from huggingface_hub import snapshot_download


WORLDSTEREO_REPO = "hanshanxue/WorldStereo"
CHECKPOINTS = ("worldstereo-memory", "worldstereo-memory-dmd")


def load_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"checkpoint config is not an object: {path}")
    return payload


model_root = Path(sys.argv[1]).resolve()
revision = sys.argv[2]
max_workers = int(sys.argv[3])
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
patterns = ["README.md"]
for checkpoint in CHECKPOINTS:
    patterns.extend(
        (f"{checkpoint}/config.json", f"{checkpoint}/model.safetensors")
    )
snapshot_download(
    repo_id=WORLDSTEREO_REPO,
    revision=revision,
    allow_patterns=patterns,
    local_dir=model_root,
    max_workers=max_workers,
    token=token,
)

checkpoints: list[dict[str, Any]] = []
base_models: set[str] = set()
for checkpoint in CHECKPOINTS:
    directory = model_root / checkpoint
    config_path = directory / "config.json"
    weights_path = directory / "model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise RuntimeError(f"incomplete WorldStereo checkpoint: {directory}")
    config = load_object(config_path)
    base_model = config.get("base_model")
    if not isinstance(base_model, str) or not base_model:
        raise RuntimeError(f"base_model is missing from {config_path}")
    base_models.add(base_model)
    checkpoints.append(
        {
            "name": checkpoint,
            "size_bytes": weights_path.stat().st_size,
            "base_model": base_model,
        }
    )

runtime_snapshots = {
    repo_id: snapshot_download(
        repo_id=repo_id,
        max_workers=max_workers,
        token=token,
    )
    for repo_id in sorted(base_models)
}
manifest = {
    "repo_id": WORLDSTEREO_REPO,
    "requested_revision": revision,
    "checkpoints": checkpoints,
    "runtime_snapshots": runtime_snapshots,
}
(model_root / "download-manifest.json").write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
for checkpoint in checkpoints:
    print(
        f"Checkpoint ready: {checkpoint['name']} "
        f"({checkpoint['size_bytes'] / 1024**3:.2f} GiB)"
    )
for repo_id, path in runtime_snapshots.items():
    print(f"Runtime dependency ready: {repo_id} -> {path}")
PY
}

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
        printf 'Download failed; retrying in %ds with partial files retained.\n' \
            "$delay" >&2
        sleep "$delay"
    fi
done
if (( success == 0 )); then
    printf 'WorldStereo download failed after %d attempts.\n' \
        "$MAX_DOWNLOAD_ATTEMPTS" >&2
    exit 1
fi
