#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$POWER_ROOT"
prefix=ring-attention
program=ring_attention_power.py
config=schedules/ring-attention-power.json
if [[ "${1:-}" == model ]]; then
    shift
    prefix=ring-model
    program=validate_ring_power.py
    config="${POWER_RING_MODEL_SPEC:-schedules/ring-power-holdout.json}"
fi
out="$POWER_ROOT/runs/$prefix-$SLURM_JOB_ID"
mkdir -p -- "$out"
nvidia-smi --query-gpu=pci.bus_id,uuid,name,driver_version --format=csv >"$out/driver.csv"
nvidia-smi topo -m >"$out/topology.txt"
nccl_lib="$(dirname -- "$POWER_PYTHON")/../lib/python3.12/site-packages/nvidia/nccl/lib"
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$nccl_lib"
export NCCL_ALGO=Ring NCCL_DEBUG=TRACE NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P,COLL,TUNING
export NCCL_DEBUG_FILE="$out/nccl-%h-%p.log"
exec srun --ntasks=2 --gpu-bind=none --kill-on-bad-exit=1 "$POWER_PYTHON" \
    "$program" "$out" "$config" "$@"
