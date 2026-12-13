#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source setup_uv_env.sh
source setup_navsim.sh v1
model="$1"
recipe="$2"
shift 2
case "$model" in rae|wm|wam) ;; *) echo 'Expected rae, wm or wam' >&2; exit 2 ;; esac
[[ -f "configs/${recipe}.yaml" ]] || { echo "Unknown config: ${recipe}" >&2; exit 2; }
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-${recipe}}"
python -m torch.distributed.run --standalone --nproc-per-node="${NPROC_PER_NODE:-1}" \
  "scripts/train_${model}.py" --config-name "$recipe" "$@"
