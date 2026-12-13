#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source setup_uv_env.sh
source setup_navsim.sh v1
representation="$1"
shift
if [[ "${NPROC_PER_NODE:-1}" == 1 ]]; then
  exec python scripts/rollout.py --config-name "rollout_${representation}" "$@"
fi
exec python -m torch.distributed.run --standalone --nproc-per-node="${NPROC_PER_NODE}" \
  scripts/rollout.py --config-name "rollout_${representation}" "$@"
