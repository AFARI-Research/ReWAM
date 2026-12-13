#!/usr/bin/env bash
# Select a backend for subsequent Python processes. Launchers select it per run.
case "${1:-v1}" in
  v1) navsim_release_backend=navsim_v1 ;;
  v2) navsim_release_backend=navsim_v2 ;;
  *) echo 'Expected v1 or v2' >&2; return 2 ;;
esac
export PYTHONPATH="${REWAM_ROOT}/third_party/${navsim_release_backend}:${PYTHONPATH}"
unset navsim_release_backend
