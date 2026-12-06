#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
state="${EMBODIEDAR_STATE:-$HOME/.local/state/embodied-ar}"
export NUMBA_CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/embodied-ar/numba"
mkdir -p "$state" "$NUMBA_CACHE_DIR"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${EMBODIEDAR_OMP_THREADS:-2}" OPENBLAS_NUM_THREADS="${EMBODIEDAR_OMP_THREADS:-2}"
case "${1:-}" in
    perception) exec bash scripts/perception.sh >>"$state/perception.log" 2>&1 ;;
    isaac) exec "${EMBODIEDAR_ISAAC_PYTHON:-$HOME/miniforge3/envs/isaac_sim_env/bin/python}" -u -m server.main \
        --host 127.0.0.1 --port "${EMBODIEDAR_ISAAC_PORT:-18784}" --gpu "${EMBODIEDAR_ISAAC_GPU:-1}" \
        --output "$state/isaac" >>"$state/isaac.log" 2>&1 ;;
    gateway) exec "${EMBODIEDAR_VISION_PYTHON:-$HOME/miniforge3/envs/drive/bin/python}" -u -m scripts.gateway \
        --host "${EMBODIEDAR_HOST:-0.0.0.0}" --port "${EMBODIEDAR_PORT:-18859}" \
        --perception-port "${EMBODIEDAR_VISION_PORT:-18838}" --isaac-port "${EMBODIEDAR_ISAAC_PORT:-18784}" \
        >>"$state/gateway.log" 2>&1 ;;
    *) echo "Usage: bash scripts/service.sh {perception|isaac|gateway}" >&2; exit 2 ;;
esac
