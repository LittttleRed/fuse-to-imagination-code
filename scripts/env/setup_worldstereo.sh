#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    printf 'usage: %s WORLDSTEREO_SOURCE UV_BIN\n' "$0" >&2
    exit 2
fi

source_root="$(cd -- "$1" && pwd)"
uv_bin="$2"
runtime_venv="$source_root/.venv"
index=https://pypi.org/simple

if [[ ! -f "$source_root/requirements.txt" ]]; then
    printf 'WorldStereo source checkout is incomplete: %s\n' "$source_root" >&2
    exit 1
fi
if [[ -L "$runtime_venv" ]]; then
    printf 'Refusing to use a linked WorldStereo runtime: %s\n' "$runtime_venv" >&2
    exit 1
fi
if [[ ! -x "$runtime_venv/bin/python" ]]; then
    env -u UV_INDEX -u UV_INDEX_URL -u UV_EXTRA_INDEX_URL -u UV_FIND_LINKS -u UV_NO_INDEX \
        "$uv_bin" venv --no-config --managed-python --python 3.11 "$runtime_venv"
fi
if grep -Eiq '^include-system-site-packages[[:space:]]*=[[:space:]]*true' \
    "$runtime_venv/pyvenv.cfg"; then
    printf 'WorldStereo runtime must not inherit system packages: %s\n' "$runtime_venv" >&2
    exit 1
fi

if ! "$runtime_venv/bin/python" -c \
    'import cv2, decord, diffusers, imageio, torch, torchvision, transformers' \
    >/dev/null 2>&1; then
    env -u UV_INDEX -u UV_INDEX_URL -u UV_EXTRA_INDEX_URL -u UV_FIND_LINKS -u UV_NO_INDEX \
        -u PIP_INDEX_URL -u PIP_EXTRA_INDEX_URL \
        "$uv_bin" pip install --no-config --default-index "$index" \
        --python "$runtime_venv/bin/python" -r "$source_root/requirements.txt"
fi

"$runtime_venv/bin/python" - <<'PY'
import torch
import diffusers
import transformers

print(f"WorldStereo runtime: torch={torch.__version__}, CUDA={torch.version.cuda}")
print(f"transformers={transformers.__version__}, diffusers={diffusers.__version__}")
print("Attention backend: PyTorch SDPA (no FlashAttention extension)")
PY
