# Dataset preparation

The repository ships five published selection indexes under `data/.cache/index/`. Each `<dataset>.jsonl` has a matching `<dataset>.manifest.json`. These indexes contain selected question references, not the source images or annotations. They combine the inputs used by the production data pipeline without separating them by training round. A record can be present even if a later generation or verifier stage rejected it.

| Dataset | Published records | Installed source root |
| --- | ---: | --- |
| MV-STRIDE | 20,633 | `data/.cache/data/MV-STRIDE/` |
| MindCube | 6,136 | `data/.cache/data/MindCube/data/` |
| SPAR-7M-RGBD | 4,333 | `data/.cache/data/SPAR-7M-RGBD/spar/` |
| SpatialLadder | 1,593 | `data/.cache/data/SpatialLadder/` |
| CA-VQA | 1,111 | `data/.cache/data/CA-VQA/` |

## Download and install

Run the download command once per dataset after [setting up the project environment](env.md):

```bash
.venv/bin/python -m scripts.datasets.download_published_sources --dataset MV-STRIDE
.venv/bin/python -m scripts.datasets.download_published_sources --dataset MindCube
.venv/bin/python -m scripts.datasets.download_published_sources --dataset SPAR-7M-RGBD
.venv/bin/python -m scripts.datasets.download_published_sources --dataset SpatialLadder
.venv/bin/python -m scripts.datasets.download_published_sources --dataset CA-VQA
```

The command downloads the upstream dataset into `data/.cache/data/<dataset>/`, installs the corresponding published index into the native source root's `processed/` directory, and validates the installed index, source files, and referenced images. The raw data directory is ignored by Git; `data/.cache/index/` is tracked. MindCube and SPAR-7M-RGBD have the additional `data/` and `spar/` nesting shown above.

MV-STRIDE and SpatialLadder use pinned Hugging Face revisions. MindCube and SPAR-7M-RGBD currently resolve a mutable upstream `main`; the published manifests still validate the source files and selected media against recorded content. If upstream `main` changes, supply a compatible revision with `--revision`. CA-VQA uses its official shard manifest and a local source sampler, rather than a Hugging Face snapshot. Source downloads can be large and may take significant time.

If the original files are already present in the expected layout, install and validate the published index without downloading again:

```bash
.venv/bin/python -m scripts.datasets.download_published_sources --dataset MV-STRIDE --skip-download
```

Add `--strict` for a full content-hash check of referenced source files; the default validation avoids that extra full-file read. The command also accepts `--data-root` and `--index-root` for non-default locations. If using custom roots, set the launcher `SOURCE_ROOT` to the corresponding native source root; see [usage.md](usage.md).

The source-specific `scripts/datasets/<dataset>/prepare.py` files are historical index-construction tools. They are not required to run the published selections and should not overwrite the installed published indexes.
