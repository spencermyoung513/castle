#!/usr/bin/env bash
# Sequentially train all CIFAR-10 regularization sweep configs.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIGS=(
  configs/cifar10/unconstrained/lambda-1e-7.yaml
  configs/cifar10/unconstrained/lambda-1e-5.yaml
  configs/cifar10/unconstrained/lambda-1e-3.yaml
  configs/cifar10/concepts-reg/gamma-1-lambda-1e-7.yaml
  configs/cifar10/concepts-reg/gamma-10-lambda-1e-7.yaml
  configs/cifar10/concepts-reg/gamma-100-lambda-1e-7.yaml
  configs/cifar10/concepts-reg/gamma-1000-lambda-1e-7.yaml
  configs/cifar10/class-names-reg/gamma-1-lambda-1e-7.yaml
  configs/cifar10/class-names-reg/gamma-10-lambda-1e-7.yaml
  configs/cifar10/class-names-reg/gamma-100-lambda-1e-7.yaml
  configs/cifar10/class-names-reg/gamma-1000-lambda-1e-7.yaml
)

LOG_DIR="${LOG_DIR:-logs/cifar10_reg_sweep}"
mkdir -p "$LOG_DIR"

failed=()
for config in "${CONFIGS[@]}"; do
  # e.g. unconstrained/lambda-1e-7
  name="${config#configs/cifar10/}"
  name="${name%.yaml}"
  name="${name//\//_}"
  log="$LOG_DIR/${name}.log"
  echo "==> [$name] starting (log: $log)"
  if uv run train --config "$config" 2>&1 | tee "$log"; then
    echo "==> [$name] done"
  else
    echo "==> [$name] FAILED (exit $?)"
    failed+=("$config")
  fi
done

if ((${#failed[@]})); then
  echo
  echo "Failed runs (${#failed[@]}):"
  printf '  %s\n' "${failed[@]}"
  exit 1
fi

echo
echo "All ${#CONFIGS[@]} runs completed successfully."
