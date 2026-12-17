#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$POWER_ROOT"
out="runs/validation-$SLURM_JOB_ID"
mkdir -p -- "$out"
nvidia-smi --query-gpu=pci.bus_id,uuid,name,driver_version --format=csv >"$out/driver.csv"
exec "$POWER_PYTHON" validate_local.py "$out" "${POWER_PREDICTIONS:-runs/local-predictions.json}" runs/kernel-profiles.json "$@"
