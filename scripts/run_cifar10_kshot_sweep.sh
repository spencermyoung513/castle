#!/usr/bin/env bash
# Sequentially train the CIFAR-10 k-shot sweeps:
# unconstrained, class-name regularization, and concept regularization
# at gamma in {1e3, 1e4, 1e5, 1e6, 1e7} for k in {1, 2, 4, 8, 16}.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

KS=(1 2 4 8 16)
GAMMAS=(1e3 1e4 1e5 1e6 1e7)

CONFIGS=()
for k in "${KS[@]}"; do
  dir="configs/cifar10/${k}-shot"
  CONFIGS+=("${dir}/unconstrained.yaml")
  for gamma in "${GAMMAS[@]}"; do
    CONFIGS+=("${dir}/class-names-gamma-${gamma}.yaml")
  done
  for gamma in "${GAMMAS[@]}"; do
    CONFIGS+=("${dir}/concepts-gamma-${gamma}.yaml")
  done
done

for config in "${CONFIGS[@]}"; do
  if [[ ! -f "$config" ]]; then
    echo "Missing config: $config" >&2
    exit 1
  fi
done

LOG_DIR="${LOG_DIR:-logs/cifar10_kshot_sweep}"
mkdir -p "$LOG_DIR"

total=${#CONFIGS[@]}
echo "Queued ${total} runs. Logs: $LOG_DIR"

print_progress() {
  local done=$1
  local width=40
  local filled=0
  if ((done > 0)); then
    filled=$(((done * width + total - 1) / total))
  fi
  local empty=$((width - filled))
  local bar pad
  printf -v bar '%*s' "$filled" ''
  bar=${bar// /#}
  printf -v pad '%*s' "$empty" ''
  pad=${pad// /-}
  echo "[${bar}${pad}] ${done}/${total} done, $((total - done)) left"
}

failed=()
done_count=0
print_progress 0
for config in "${CONFIGS[@]}"; do
  # e.g. 2-shot/class-names-gamma-1e4
  name="${config#configs/cifar10/}"
  name="${name%.yaml}"
  name="${name//\//_}"
  log="$LOG_DIR/${name}.log"
  echo "==> [$((done_count + 1))/${total}] [$name] starting (log: $log)"
  if uv run train --config "$config" 2>&1 | tee "$log"; then
    echo "==> [$name] done"
  else
    echo "==> [$name] FAILED (exit $?)"
    failed+=("$config")
  fi
  done_count=$((done_count + 1))
  print_progress "$done_count"
done

if ((${#failed[@]})); then
  echo
  echo "Failed runs (${#failed[@]}):"
  printf '  %s\n' "${failed[@]}"
  exit 1
fi

echo
echo "All ${#CONFIGS[@]} runs completed successfully."
