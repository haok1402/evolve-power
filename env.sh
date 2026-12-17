#!/usr/bin/env bash
export POWER_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export CUDA_HOME="$POWER_ROOT/../local/cuda-13.2"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/compat:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$POWER_ROOT/tmp${SLURM_JOB_ID:+/$SLURM_JOB_ID}"
export CUDA_CACHE_PATH="$TMPDIR/cuda"
export XDG_CACHE_HOME="$TMPDIR/cache"
export POWER_PYTHON="${POWER_PYTHON:-$POWER_ROOT/../spec-evolve/.venv-cu132/bin/python}"
mkdir -p -- "$TMPDIR"
