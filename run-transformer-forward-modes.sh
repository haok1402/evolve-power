#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$POWER_ROOT"
out="runs/transformer-modes-$SLURM_JOB_ID"
mkdir -p -- "$out"
nvidia-smi --query-gpu=pci.bus_id,uuid,name,driver_version --format=csv >"$out/driver.csv"
exec "$POWER_PYTHON" transformer_forward_modes.py "$out" "$@"
