.PHONY: help dev lock sync test vggt sam2 orientanything worldstereo qwen-image

################################################################################
# Variables
################################################################################

UV ?= uv
VENV ?= .venv
PYTHON := $(VENV)/bin/python
ABS_PYTHON := $(CURDIR)/$(PYTHON)
PYPI_INDEX := https://pypi.org/simple
UV_PYPI := env -u UV_INDEX -u UV_INDEX_URL -u UV_EXTRA_INDEX_URL -u UV_FIND_LINKS -u UV_NO_INDEX -u PIP_INDEX_URL -u PIP_EXTRA_INDEX_URL
PIP_TIMEOUT ?= 300
PIP_RETRIES ?= 8
TOOLS_DIR ?= tools/third_party
WORLDSTEREO_DIR := $(TOOLS_DIR)/WorldStereo-official
WORLDSTEREO_REVISION ?= 5ba8dc3d37c48ecef99bbd603815ced513a4a431
WORLDSTEREO_CHECKPOINT_DIR ?= checkpoints/WorldStereo
WORLDSTEREO_REUSE_CHECKPOINTS ?=
WORLDSTEREO_CHECKPOINT_PATH := $(abspath $(WORLDSTEREO_CHECKPOINT_DIR))
QWEN_IMAGE_DIR := $(TOOLS_DIR)/Qwen-Image-2.1
QWEN_IMAGE_REVISION ?= fb7ae1d1f9611cd91524d03c53c5246b36ac8577

################################################################################
# Development Environment Management
################################################################################

help:
	@echo "Common targets:"
	@echo "  make dev              Sync the project and dev dependencies from uv.lock"
	@echo "  make lock             Refresh uv.lock from the official PyPI index"
	@echo "  make sync             Same locked environment as make dev"
	@echo "  make test             Run the full pytest suite"
	@echo "  make vggt             Install pinned VGGT source and model weights"
	@echo "  make sam2             Install pinned SAM2 source and large checkpoint"
	@echo "  make orientanything   Prepare pinned Orient Anything and DINOv2 assets"
	@echo "  make worldstereo      Install official WorldStereo and its weights"
	@echo "  make qwen-image       Install isolated Qwen-Image-2.1 and its weights"

dev: sync
	@echo "Development environment is ready: source $(VENV)/bin/activate"

lock:
	$(UV_PYPI) $(UV) lock --no-config --default-index $(PYPI_INDEX) --managed-python --python 3.12

sync:
	@if [ -f "$(VENV)/pyvenv.cfg" ] && \
		grep -Eiq '^include-system-site-packages[[:space:]]*=[[:space:]]*true' "$(VENV)/pyvenv.cfg"; then \
		echo "$(VENV) inherits system packages; move it aside before locked uv sync." >&2; \
		exit 1; \
	fi
	$(UV_PYPI) UV_PROJECT_ENVIRONMENT="$(VENV)" UV_HTTP_TIMEOUT=$(PIP_TIMEOUT) UV_HTTP_RETRIES=$(PIP_RETRIES) \
		$(UV) sync --no-config --default-index $(PYPI_INDEX) --locked --inexact --group dev --python 3.12 --managed-python

################################################################################
# Optional third-party model packages
################################################################################

vggt: dev
	$(UV_PYPI) UV_HTTP_TIMEOUT=$(PIP_TIMEOUT) UV_HTTP_RETRIES=$(PIP_RETRIES) \
		$(PYTHON) scripts/env/prepare_geometry_model.py vggt source --uv $(UV) --python $(ABS_PYTHON)
	$(PYTHON) scripts/env/prepare_geometry_model.py vggt weights

sam2: dev
	$(UV_PYPI) UV_HTTP_TIMEOUT=$(PIP_TIMEOUT) UV_HTTP_RETRIES=$(PIP_RETRIES) \
		$(PYTHON) scripts/env/prepare_geometry_model.py sam2 source --uv $(UV) --python $(ABS_PYTHON)
	$(PYTHON) scripts/env/prepare_geometry_model.py sam2 weights

orientanything: dev
	$(UV_PYPI) UV_HTTP_TIMEOUT=$(PIP_TIMEOUT) UV_HTTP_RETRIES=$(PIP_RETRIES) \
		$(PYTHON) scripts/env/prepare_geometry_model.py orientanything source --uv $(UV) --python $(ABS_PYTHON)
	$(PYTHON) scripts/env/prepare_geometry_model.py orientanything weights

worldstereo:
	bash scripts/env/prepare_model_source.sh "$(WORLDSTEREO_DIR)" https://github.com/FuchengSu/WorldStereo.git "$(WORLDSTEREO_REVISION)"
	bash scripts/env/setup_worldstereo.sh "$(WORLDSTEREO_DIR)" "$(UV)"
	@if [ -n "$(WORLDSTEREO_REUSE_CHECKPOINTS)" ]; then \
		reuse_root="$$(cd -- "$(WORLDSTEREO_REUSE_CHECKPOINTS)" && pwd)"; \
		for model in worldstereo-memory worldstereo-memory-dmd; do \
			test -f "$$reuse_root/$$model/config.json"; \
			test -f "$$reuse_root/$$model/model.safetensors"; \
		done; \
		if [ -e "$(WORLDSTEREO_CHECKPOINT_PATH)" ] && \
		   [ ! -L "$(WORLDSTEREO_CHECKPOINT_PATH)" ]; then \
			echo "Refusing to replace existing $(WORLDSTEREO_CHECKPOINT_PATH)" >&2; \
			exit 1; \
		fi; \
		mkdir -p "$$(dirname "$(WORLDSTEREO_CHECKPOINT_PATH)")"; \
		ln -sfn "$$reuse_root" "$(WORLDSTEREO_CHECKPOINT_PATH)"; \
		echo "Reusing WorldStereo checkpoints: $$reuse_root"; \
	else \
		PYTHON_BIN="$(CURDIR)/$(WORLDSTEREO_DIR)/.venv/bin/python" \
		MODEL_ROOT="$(WORLDSTEREO_CHECKPOINT_PATH)" \
		bash scripts/env/download_worldstereo_checkpoints.sh; \
	fi

qwen-image:
	bash scripts/env/prepare_model_source.sh "$(QWEN_IMAGE_DIR)" https://github.com/QwenLM/Qwen-Image-2.1.git "$(QWEN_IMAGE_REVISION)"
	bash scripts/env/setup_qwen_image.sh "$(QWEN_IMAGE_DIR)" "$(UV)"
	bash scripts/env/download_qwen_image_checkpoint.sh

################################################################################
# Test
################################################################################

test: dev
	$(PYTHON) -m pytest
