#!/usr/bin/env bash

# Shared implementation for the five published dataset entrypoints.
run_dataset_pipeline() {
    local recipe="$1"
    local dataset="$2"
    local project_root
    project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
    cd "$project_root"

    local source_root="$project_root/data/.cache/data/$dataset"
    case "$dataset" in
        MindCube) source_root="$source_root/data" ;;
        SPAR-7M-RGBD) source_root="$source_root/spar" ;;
    esac
    source_root="${SOURCE_ROOT:-$source_root}"
    local source_index="$source_root/processed/$dataset.jsonl"
    local source_manifest="$source_root/processed/$dataset.manifest.json"
    if [[ ! -f "$source_index" || ! -f "$source_manifest" ]]; then
        printf 'Missing published index: %s\n' "$source_index" >&2
        printf 'Prepare the source with: .venv/bin/python -m scripts.datasets.download_published_sources --dataset %s\n' "$dataset" >&2
        return 1
    fi
    if [[ ! -x "$project_root/.venv/bin/python" ]]; then
        printf 'Missing project Python: %s\n' "$project_root/.venv/bin/python" >&2
        return 1
    fi

    local run_id="${RUN_ID:-${recipe}_$(date +%Y%m%d_%H%M%S)}"
    local run_root="${RUN_ROOT:-$project_root/outputs/$run_id}"
    local artifact_root="${ARTIFACT_ROOT:-$run_root/artifacts}"
    local output_wds="${OUTPUT_WDS:-$run_root/output-wds}"
    local event_log="${PROVIDER_EVENT_LOG:-$run_root/provider-attempts.jsonl}"
    local batch_size="${BATCH_SIZE:-4}"
    local max_in_flight="${MAX_IN_FLIGHT:-8}"
    local target_bytes="${TARGET_BYTES:-4G}"
    local artifact_retention="${ARTIFACT_RETENTION:-sampled}"
    local max_planner_steps="${MAX_PLANNER_STEPS:-3}"
    local worldstereo_devices="${WORLDSTEREO_DEVICES_JSON:-[\"0\"]}"
    local combine_qwen_device="${COMBINE_QWEN_DEVICE:-0}"
    local target_qwen_device="${TARGET_QWEN_DEVICE:-0}"
    local force_resume="${FORCE_RESUME:-false}"
    local -a resume_args=()
    case "${force_resume,,}" in
        true | 1 | yes) resume_args=(--force-resume) ;;
        false | 0 | no) ;;
        *) printf 'FORCE_RESUME must be true or false: %s\n' "$force_resume" >&2; return 1 ;;
    esac

    local worldstereo_config="{\"worker_cuda_visible_devices\":$worldstereo_devices}"
    local combine_config="{\"artifact_root\":\"$artifact_root\",\"loop\":{\"max_planner_steps\":$max_planner_steps},\"worldstereo\":$worldstereo_config,\"qwen_image\":{\"cuda_visible_devices\":\"$combine_qwen_device\"}}"
    local target_config="{\"artifact_root\":\"$artifact_root\",\"worldstereo\":$worldstereo_config,\"qwen_image\":{\"cuda_visible_devices\":\"$target_qwen_device\"}}"

    local -a command=(
        "$project_root/.venv/bin/python" -m data.cli
        --recipe "$recipe"
        --source "$source_root"
        --transform classify_static_scene_compatibility '{"enabled":false}'
        --transform prepare_vggt_evidence "{\"artifact_root\":\"$artifact_root\"}"
        --transform plan_bev_trajectory "$combine_config"
        --transform generate_target_view "$target_config"
        --transform write_interleave_reasoning "{\"artifact_root\":\"$artifact_root\"}"
        --artifact-retention "$artifact_retention"
        --output "$output_wds"
        --target-bytes "$target_bytes"
        --batch-size "$batch_size"
        --max-in-flight "$max_in_flight"
        "${resume_args[@]}"
    )
    if [[ "${DRY_RUN:-false}" == true ]]; then
        printf '%q ' "${command[@]}"
        printf '\n'
        return 0
    fi

    mkdir -p "$run_root"
    printf '[%s] source=%s output=%s\n' "$recipe" "$source_root" "$output_wds"
    env PYTHONWARNINGS=ignore \
        MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}" \
        PROVIDER_EVENT_LOG="$event_log" \
        "${command[@]}" 2>&1 | tee -a "$run_root/run.log"
}
