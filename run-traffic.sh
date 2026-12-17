#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$POWER_ROOT"
mode=${1:?expected peer or allreduce}
shift
out="$POWER_ROOT/runs/$mode-$SLURM_JOB_ID"
mkdir -p -- "$out"
nvidia-smi --query-gpu=pci.bus_id,uuid,name,driver_version --format=csv >"$out/driver.csv"
nvidia-smi topo -m >"$out/topology.txt"
if [[ "$mode" == allreduce ]]; then
    nccl_lib="$(dirname -- "$POWER_PYTHON")/../lib/python3.12/site-packages/nvidia/nccl/lib"
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$nccl_lib"
    export NCCL_ALGO=Ring NCCL_DEBUG=TRACE NCCL_DEBUG_SUBSYS=COLL,TUNING
    export NCCL_DEBUG_FILE="$out/nccl-%h-%p.log"
    exec srun --ntasks=2 --gpu-bind=none --kill-on-bad-exit=1 \
        "$POWER_PYTHON" traffic.py "$mode" "$out" "$@"
fi
exec "$POWER_PYTHON" traffic.py "$mode" "$out" "$@"
