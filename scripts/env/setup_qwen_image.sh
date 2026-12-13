#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    printf 'usage: %s QWEN_IMAGE_SOURCE UV_BIN\n' "$0" >&2
    exit 2
fi

source_root="$(cd -- "$1" && pwd)"
uv_bin="$2"
runtime_venv="$source_root/.venv-standalone"
diffusers_revision="9f1246971270c84dcbe71233edb7a519596a5d02"
index=https://pypi.org/simple

if [[ ! -f "$source_root/README.md" ]]; then
    printf 'Qwen-Image-2.1 source checkout is incomplete: %s\n' "$source_root" >&2
    exit 1
fi
if [[ -L "$runtime_venv" ]]; then
    printf 'Refusing to use a linked Qwen runtime: %s\n' "$runtime_venv" >&2
    exit 1
fi
if [[ ! -x "$runtime_venv/bin/python" ]]; then
    env -u UV_INDEX -u UV_INDEX_URL -u UV_EXTRA_INDEX_URL -u UV_FIND_LINKS -u UV_NO_INDEX \
        "$uv_bin" venv --no-config --managed-python --python 3.12 "$runtime_venv"
fi
if grep -Eiq '^include-system-site-packages[[:space:]]*=[[:space:]]*true' \
    "$runtime_venv/pyvenv.cfg"; then
    printf 'Qwen runtime must not inherit system packages: %s\n' "$runtime_venv" >&2
    exit 1
fi

if ! "$runtime_venv/bin/python" -c \
    'import torch; from diffusers import QwenImage21Pipeline; from transformers import Qwen3VLForConditionalGeneration' \
    >/dev/null 2>&1; then
    env -u UV_INDEX -u UV_INDEX_URL -u UV_EXTRA_INDEX_URL -u UV_FIND_LINKS -u UV_NO_INDEX \
        -u PIP_INDEX_URL -u PIP_EXTRA_INDEX_URL \
        "$uv_bin" pip install --no-config --default-index "$index" \
        --python "$runtime_venv/bin/python" \
        'torch==2.7.0' 'torchvision==0.22.0' \
        'transformers==5.17.0' 'accelerate==1.15.0' \
        'huggingface-hub==1.33.0' 'safetensors==0.8.0' \
        'pillow==12.3.0' 'numpy==2.5.4' \
        "git+https://github.com/huggingface/diffusers.git@$diffusers_revision"
fi

"$runtime_venv/bin/python" - <<'PY'
from pathlib import Path
import sys

import diffusers
import torch
import transformers
from diffusers import QwenImage21Pipeline
from transformers import Qwen3VLForConditionalGeneration

del Qwen3VLForConditionalGeneration, QwenImage21Pipeline
if not Path(torch.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise RuntimeError("Qwen Torch is not installed inside its standalone runtime")
print(f"Qwen runtime: torch={torch.__version__}, CUDA={torch.version.cuda}")
print(f"transformers={transformers.__version__}, diffusers={diffusers.__version__}")
PY
