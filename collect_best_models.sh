#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    printf 'Usage: bash %s RUNS_DIR DESTINATION\n' "$0" >&2
    exit 2
fi

runs_dir=$1
destination=$2
if [[ ! -d "$runs_dir" ]]; then
    printf 'Runs directory does not exist: %s\n' "$runs_dir" >&2
    exit 2
fi

mkdir -p -- "$destination"
shopt -s nullglob
copied=0
for run in "$runs_dir"/exp_*; do
    [[ -d "$run" ]] || continue
    run_name=${run##*/}
    checkpoint="$run/weights/best.pt"
    if [[ ! -f "$checkpoint" ]]; then
        printf 'Skipping %s (missing weights/best.pt)\n' "$run_name" >&2
        continue
    fi

    output="$destination/${run_name#exp_}_best.pt"
    cp -pT -- "$checkpoint" "$output"
    printf 'Copied %s -> %s\n' "$checkpoint" "$output"
    copied=$((copied + 1))
done

printf 'Copied %d best checkpoint(s)\n' "$copied"
