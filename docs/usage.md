# Running the data pipeline

Complete [environment setup](env.md), configure `.env`, and [download the dataset](dataset.md) before running a launcher from the repository root. Runs call remote VLM/Seedream providers and local GPU models.

## GPU placement

**Check available GPU memory before starting.** VGGT, SAM2, and Orient Anything currently default to `cuda:1`; WorldStereo and Qwen default to device `0`. The published launchers therefore require at least two visible GPUs. Multiple GPUs are recommended to separate these models. Device numbers are relative to `CUDA_VISIBLE_DEVICES`.

For example, this places WorldStereo, the in-process models, and Qwen on three different GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 \
WORLDSTEREO_DEVICES_JSON='["0"]' \
COMBINE_QWEN_DEVICE=2 TARGET_QWEN_DEVICE=2 \
bash scripts/run_mv_stride_pipeline.sh
```

Previous runs observed approximately 68 GiB peak PyTorch reserved memory for an optimized WorldStereo worker, 37 GiB for Qwen, and 12 GiB for the shared VGGT/SAM2/Orient Anything process. These are **not minimum hardware requirements**: the published WorldStereo setup may use more memory, and concurrent work or persistent workers can raise total usage. Check `nvidia-smi` and `run.log` on your hardware. The execution gate schedules work but does not cap CUDA memory.

## Launch

| Dataset | Command |
| --- | --- |
| MV-STRIDE | `bash scripts/run_mv_stride_pipeline.sh` |
| MindCube | `bash scripts/run_mindcube_pipeline.sh` |
| SPAR-7M-RGBD | `bash scripts/run_spar_7m_rgbd_pipeline.sh` |
| SpatialLadder | `bash scripts/run_spatialladder_pipeline.sh` |
| CA-VQA | `bash scripts/run_ca_vqa_pipeline.sh` |

Each launcher uses its installed published index and writes the Project WDS to `outputs/<recipe>_<timestamp>/output-wds/`, with `run.log` and intermediate artifacts alongside it. Preview the command without loading models with `DRY_RUN=true bash scripts/run_mv_stride_pipeline.sh`.

## Resume and common settings

Use the same `RUN_ID` to continue an interrupted run:

```bash
RUN_ID=mv_stride_release bash scripts/run_mv_stride_pipeline.sh
```

Normal resumption requires the same source, transform settings, output path, and code identity. `FORCE_RESUME=true` bypasses code-identity checks for a compatible incomplete run; use a new `RUN_ID` for a different experiment. `MAX_IN_FLIGHT` (default `8`) limits concurrent records; lower it when GPU memory is tight. `ARTIFACT_RETENTION` (default `sampled`) accepts `full`, `sampled`, or `wds_only`. `SOURCE_ROOT`, `RUN_ROOT`, and `OUTPUT_WDS` override the default paths. Additional launch parameters are defined in [`scripts/dataset_pipeline.sh`](../scripts/dataset_pipeline.sh).
