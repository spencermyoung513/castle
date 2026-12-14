#!/usr/bin/env bash
set -eo pipefail

usage() {
    echo "Usage: $0 DATASET [--jobs N] [--dry-run]"
    echo "Example: $0 cifar-10-1shot --jobs 2"
}

case ${1:-} in
    -h|--help) usage; exit 0 ;;
    ""|-*|*/*|.|..) usage >&2; exit 2 ;;
esac

dataset=$1
shift
jobs=1
dry_run=false
while (( $# )); do
    case $1 in
        -j|--jobs)
            if ! [[ ${2:-} =~ ^[1-9][0-9]*$ ]]; then
                echo "--jobs requires a positive integer" >&2
                exit 2
            fi
            jobs=$2
            shift 2
            ;;
        --dry-run) dry_run=true; shift ;;
        *) usage >&2; exit 2 ;;
    esac
done

cd "$(dirname "$0")/.."
shopt -s nullglob
configs=("configs/$dataset"/*/tune/*.yaml)
if (( ${#configs[@]} == 0 )); then
    echo "No tuning configs found under configs/$dataset/*/tune/" >&2
    exit 1
fi

echo "Found ${#configs[@]} searches for $dataset (up to $jobs at a time)"
if "$dry_run"; then
    printf 'uv run tune --config %q --resume-if-exists\n' "${configs[@]}"
    exit 0
fi

mkdir -p runs/logs
log_dir=$(mktemp -d "runs/logs/$dataset.XXXXXX")
echo "Logs: $log_dir"

# xargs keeps the worker pool full on macOS Bash 3.2, which lacks wait -n.
printf '%s\0' "${configs[@]}" | xargs -0 -n 1 -P "$jobs" bash -c '
    config=$2
    source_dir=${config%/tune/*}
    log="$1/${source_dir##*/}-${config##*/}.log"
    echo "Starting $config ($log)"
    if uv run tune --config "$config" --resume-if-exists >"$log" 2>&1; then
        echo "Finished $config"
    else
        echo "Failed $config (see $log)" >&2
        exit 1
    fi
' tune-worker "$log_dir"
