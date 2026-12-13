# Environment setup

Run the commands below from the repository root. The project uses Python 3.12, `uv`, a CUDA-capable PyTorch installation, and `make`. Model downloads require network access and substantial free disk space. Check the licenses of each upstream model and dataset before use.

## Project environment

Install `uv` first, then create the locked project environment:

```bash
make dev
```

`make dev` and `make sync` use `pyproject.toml` and `uv.lock`, fetch packages from the official PyPI index, and create an isolated `.venv`. They do not inherit Conda or system site-packages. `make test` runs the test suite. Maintainers who change dependencies should update both `pyproject.toml` and `uv.lock` with `make lock`; new users do not need to regenerate the lockfile.

## Third-party models

Install the model packages needed by the complete pipeline:

```bash
make vggt
make sam2
make orientanything
make worldstereo
make qwen-image
```

The targets are independent, so a failed download can be retried. `make vggt`, `make sam2`, and `make orientanything` use the project environment. WorldStereo has an isolated Python 3.11 environment under `tools/third_party/WorldStereo-official/.venv/`; Qwen-Image-2.1 has an isolated environment under `tools/third_party/Qwen-Image-2.1/.venv-standalone/`. Pinned third-party source trees live under `tools/third_party/`. SAM2 weights are stored under `checkpoints/SAM2/`, WorldStereo weights under `checkpoints/WorldStereo/`, and Hugging Face-managed weights in the Hugging Face cache. These downloaded files are not committed.

The open-source WorldStereo target uses upstream code with PyTorch SDPA and does not require FA2/FA3, model compilation, or the project's experimental SSM patches. To reuse an existing compatible WorldStereo checkpoint tree instead of downloading it again:

```bash
make worldstereo WORLDSTEREO_REUSE_CHECKPOINTS=/path/to/WorldStereo
```

Set `HF_HOME` before installation if the default Hugging Face cache is too small. `HF_HUB_CACHE` and `HF_XET_CACHE` can override its subdirectories. These are cache locations, not paths to commit to Git.

## Provider configuration

Create a local `.env` from the tracked template and fill in your own credentials and supported model IDs:

```bash
cp .env.example .env
```

The provider code loads `.env` at runtime. Do not commit `.env` or put secrets in transform JSON. The four VLM roles each use a `*_VLM_BASE_URL`, `*_VLM_API_KEY`, and `*_VLM_MODEL` group:

| Prefix | Purpose |
| --- | --- |
| `PLANNER_VLM_` | Scene and target-view planning |
| `HARD_CASE_PLANNER_VLM_` | Planning for larger image sets |
| `ANNOTATION_VLM_` | Key-object annotation |
| `WRITE_VLM_` | Verification and interleaved text writing |

The Seedream provider uses `SEEDREAM_API_KEY`, `SEEDREAM_BASE_URL`, `SEEDREAM_MODEL`, and `SEEDREAM_SIZE`. Consult `.env.example` for the exact supported entries and example values. Credentials and endpoint access must be supplied by the user; the repository does not include them. Remote VLM and Seedream generation require network access, while VGGT, SAM2, Orient Anything, WorldStereo, and Qwen-Image run locally.

Device placement and workload controls are documented in [usage.md](usage.md).
