<h1 align="center">Fuse-to-Imagination: Geometrically Grounded Progressive Spatial Reasoning</h1>

<p align="center">
  Haoyu Guo<sup>1</sup>, Zeren Chen<sup>1</sup>, Xiaoya Lu<sup>2</sup>, Lehan He<sup>1,3</sup>,<br>
  Guanxu Chen<sup>2</sup>, Jing Shao<sup>4,&dagger;</sup>, Zhelun Shi<sup>1</sup>, Lu Sheng<sup>1,&dagger;</sup>
</p>

<p align="center">
  <sup>1</sup>Beihang University &nbsp; <sup>2</sup>Shanghai Jiao Tong University<br>
  <sup>3</sup>Shanghai Innovation Institute &nbsp; <sup>4</sup>Shanghai Artificial Intelligence Laboratory<br>
  <sup>&dagger;</sup>Corresponding authors
</p>

<p align="center">
    <a href="https://littttlered.github.io/fuse-to-imagination/">🌐 Homepage</a>
    &nbsp;·&nbsp; <a href="https://arxiv.org/abs/2612.23932">arXiv</a>
</p>

<p align="center">
  <img src="asserts/page_teaser.png" alt="Fuse-to-Imagination teaser" width="100%">
</p>

## 🏠 About

**Fuse-to-Imagination** is a progressive interleaved visual reasoning paradigm for multi-view spatial questions. It first fuses complementary observations into a coherent scene view, then imagines a task-relevant target view when the question calls for a specific perspective. Textual planning and generated views alternate, so later reasoning can use the visual states produced earlier.

This repository provides the geometry-guided data pipeline used to construct training trajectories. It reconstructs the source views with VGGT, plans and generates fused and target views, checks candidate views for geometric and object consistency, and writes accepted visual states with interleaved text to Project WDS. The paper trains BAGEL-7B-MoT on approximately 31K such trajectories and reports 47.9% mean accuracy across MMSI-Bench, MindCube-tiny, SPARbench, MV-STRIDE, and SPbench-MV.

## ⚙️ Quick Start

Platform support: Run this pipeline on Linux or WSL2 with NVIDIA CUDA access. Native Windows and macOS are not supported. Installation and launch commands require Bash and GNU Make.

Use Python 3.12, `uv`, `make`, and a CUDA-capable environment. Install the project and the local models required by the complete pipeline:

```bash
make dev
make vggt
make sam2
make orientanything
make worldstereo
make qwen-image
cp .env.example .env
```

Fill in the provider credentials in `.env`, then download a dataset and run its pipeline. For MV-STRIDE:

```bash
.venv/bin/python -m scripts.datasets.download_published_sources --dataset MV-STRIDE
bash scripts/run_mv_stride_pipeline.sh
```

Before running, read the [usage guide](docs/usage.md) to check GPU memory and device placement. Multiple GPUs are recommended so the local models can run on separate devices; the current defaults require at least two visible GPUs.

The other supported sources are MindCube, SPAR-7M-RGBD, SpatialLadder, and CA-VQA. Each launcher writes its Project WDS dataset and run logs under `outputs/`. Source datasets, model weights, and generated outputs are not included in this repository.

## Documentation

- [Environment, model installation, and provider configuration](docs/env.md)
- [Dataset sources and published selection indexes](docs/dataset.md)
- [Pipeline commands, device placement, and resumption](docs/usage.md)

Check upstream dataset, model, and API licenses before downloading or redistributing their assets.

## Citation

```bibtex
@misc{guo2026fusetoimaginationgeometricallygroundedprogressive,
      title={Fuse-to-Imagination: Geometrically Grounded Progressive Spatial Reasoning},
      author={Haoyu Guo and Zeren Chen and Xiaoya Lu and Lehan He and Guanxu Chen and Jing Shao and Zhelun Shi and Lu Sheng},
      year={2026},
      eprint={2612.23932},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.23932},
}
```
