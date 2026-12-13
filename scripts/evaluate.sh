#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source setup_uv_env.sh
benchmark="$1"
representation="$2"
shift 2
case "$benchmark" in
  pdms) source setup_navsim.sh v1 ;;
  epdms|navhard) source setup_navsim.sh v2 ;;
  *) echo 'Expected pdms, epdms or navhard' >&2; exit 2 ;;
esac
nproc_per_node="${NPROC_PER_NODE:-1}"
if [[ "$nproc_per_node" =~ ^[0-9]+$ ]] && (( 10#$nproc_per_node > 1 )); then
  visible_gpus="$(python -c 'import torch; print(torch.cuda.device_count())')"
  if (( 10#$nproc_per_node > visible_gpus )); then
    printf 'NPROC_PER_NODE=%s requires more GPUs than PyTorch can see (%s, CUDA_VISIBLE_DEVICES=%q). Set NPROC_PER_NODE to the visible GPU count or expose more GPUs.\n' \
      "$nproc_per_node" "$visible_gpus" "${CUDA_VISIBLE_DEVICES-<unset>}" >&2
    exit 2
  fi
fi
python -m torch.distributed.run --standalone --nproc-per-node="$nproc_per_node" \
  scripts/evaluate_wam.py --benchmark "$benchmark" \
  --config "configs/wam_${representation}_eval.yaml" "$@"
