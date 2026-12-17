#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$POWER_ROOT"
out="$POWER_ROOT/runs/trace-$SLURM_JOB_ID"
mkdir -p -- "$out"
nvidia-smi --query-gpu=pci.bus_id,uuid,name,driver_version --format=csv >"$out/driver.csv"
metrics=()
if [[ -n "${POWER_METRICS_RATE:-}" ]]; then
    metrics=(--gpu-metrics-devices=cuda-visible --gpu-metrics-set=gh100
             "--gpu-metrics-frequency=$POWER_METRICS_RATE")
fi
exec nsys profile --discard-environment=true "${metrics[@]}" --sample=none --cpuctxsw=none --trace=cuda --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
    --output="$out/replay" "$POWER_PYTHON" trace_local.py "$out" "$@"
