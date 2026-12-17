#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$POWER_ROOT"
run=${1:?expected run directory}
python3 -B gpc_trace.py "$run/case-metadata.json" --export-reports --raw-output "$run/activities" "$run"/case.*.nsys-rep \
    > "$run/gpc-summary.json"
