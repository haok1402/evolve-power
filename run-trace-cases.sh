#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$POWER_ROOT"
section=${1:?expected calibration or held_out}
shift
out="$POWER_ROOT/runs/per-op-$section-$SLURM_JOB_ID"
mkdir -p -- "$out"
nvidia-smi --query-gpu=pci.bus_id,uuid,name,driver_version --format=csv >"$out/driver.csv"
exec nsys profile --discard-environment=true --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=repeat \
    --gpu-metrics-devices=cuda-visible --gpu-metrics-set=gh100 \
    "--gpu-metrics-frequency=${POWER_METRICS_RATE:-50000}" \
    --output="$out/case" "$POWER_PYTHON" trace_cases.py "$out" \
    schedules/per-operation-holdout.json "$section" "$@"
