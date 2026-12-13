#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
    printf 'usage: %s SOURCE_DIR REPOSITORY_URL REVISION\n' "$0" >&2
    exit 2
fi

source_dir="$1"
repository_url="$2"
revision="$3"

if [[ -L "$source_dir" ]]; then
    printf 'Refusing to modify a linked source checkout: %s\n' "$source_dir" >&2
    exit 1
fi
if [[ ! -e "$source_dir" ]]; then
    mkdir -p "$(dirname -- "$source_dir")"
    git clone --filter=blob:none "$repository_url" "$source_dir"
elif [[ ! -d "$source_dir/.git" ]]; then
    printf 'Source path is not a Git checkout: %s\n' "$source_dir" >&2
    exit 1
fi

current="$(git -C "$source_dir" rev-parse HEAD)"
if [[ "$current" != "$revision" ]]; then
    if [[ -n "$(git -C "$source_dir" status --porcelain)" ]]; then
        printf 'Refusing to change a modified source checkout: %s\n' "$source_dir" >&2
        exit 1
    fi
    git -C "$source_dir" checkout --detach "$revision"
fi
printf 'Pinned source: %s @ %s\n' "$source_dir" "$revision"
