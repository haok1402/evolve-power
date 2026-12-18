# Predicting free-running H200 clocks

The target is 2% absolute error on each unseen schedule, with per-operation timing
also reported. A new kernel should cost seconds on one GPU and a reordering of
known kernels should need no GPU. Each workload uses seeded random inputs.

## First experiment

Run identical 4096³ BF16 GEMMs on three separately allocated GPUs. A graph
contains 48 GEMMs with CUDA counter markers at its ends. The host queues eight
graph replays per batch for 24 seconds on each GPU. CUDA events measure the
batch, and counter markers measure its final graph. A counter difference is
valid only when both markers report the same SM. Report the fraction of usable
samples. Consecutive 2-second blocks show drift and repeatability. Compare
blocks after 4 seconds across devices. A 24-second window cannot establish
repeatability at thermal equilibrium.

From this directory, with CUDA 13.2 and the shared PyTorch environment selected
by [env.sh](env.sh):

```bash
sbatch -A nvr_elm_llm -p batch -q interactive --gpus=1 --cpus-per-task=2 \
  --mem=8G --time=00:02:00 --array=1-3 -J power-noise \
  --output=runs/slurm-%A_%a.log --wrap='bash run-noise.sh'
python3 -B summarize_noise.py --ignore-incomplete runs/noise-*/ > runs/noise-summary.json
```

Each job writes a device UUID, SM and memory clock, CUDA timing, on-device
timing, board power, cumulative energy, cap, temperature, and clock event
flags. NVIDIA documents a 1-second reporting average for the board power
query on H200-class devices. We will measure the clock response to duty-cycle
changes separately to study the cap controller's time scale.
[NVML device queries](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)

## Planned comparisons

1. Measure sequential kernel profiles, then apply isolated timing to schedules.
2. Test an additive power balance using energy slopes at observed clocks.
   Interpolate only within observed operating points. Mark the clock
   unidentifiable if the power balance has no measured bracket.
3. Measure the clock transient after load changes and idle gaps. Compare
   a steady power balance to a controller model calibrated on those steps.
4. On two GPUs, measure peer copy and NCCL alone and with compute. Contrast
   compute lost to SM occupancy with shifts in on-device clock.
5. Compare to a short replay, with disjoint later timing windows for evaluation.

Locking clocks requires privileges through NVML, so the experiments use
free-running clocks. This loses independent control over frequency. Data
collected by varying duty cycle and background traffic can confound frequency,
cache behavior, temperature, and contention. The corresponding context is
recorded with each sample. [NVML device commands](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceCommands.html)

[Joule](https://arxiv.org/abs/2611.32440) models an energy balance with measured
event counts and voltage scaling. [Dédale](https://arxiv.org/abs/2612.19598)
models shared-resource contention and controller dynamics for concurrent
kernels. These are candidate designs for comparison on this cluster.

## Predict a new schedule

`predict.py` uses only the Python standard library. The input is a JSON
object with a `streams` array. Each stream contains operation names from
the supplied profile or objects such as `{"op":"gemm","id":"a"}`.
An operation can depend on a different stream's ID with `"after":["a"]`.
An `{"idle_us":1000}` node represents a timed gap on its stream.

```bash
python3 -B predict.py schedules/split.json runs/all-kernel-profiles.json \
  --name serial_order --validation runs/residuals-isolated.json

python3 -B predict.py schedules/energy-holdout.json runs/kernel-profiles.json \
  --name dense_memory_mix --energy-profile runs/duty-profile.json \
  --validation runs/residuals-steady-energy-balance.json
```

For a standalone schedule JSON, omit `--name`. The output gives an ordered
list of predicted intervals, estimated active clock when available, and
a total period. Pass matching validation residuals for an empirical range.
The included residuals are scoped to the measured one-GPU workloads.
The default predictor assumes independent progress on concurrent streams.
Its NCCL example documents how far this assumption can fail.

The experimental runners, raw logs, predictions, and scores are in
[the report](REPORT.md) and [run directory](runs/). The approach ledger
separates per-operation measurement time from per-schedule replay time.
For these runs, the short slice times exclude the CUDA and Python
initialization cost measured by Slurm.

The `validate_local.py` runner compares a short replay to a separate
longer sample. It accepts a schedule file with named entries in the
`held_out` object and a JSON file of predictions keyed by those names.
Use Slurm and the provided launch wrapper for GPU measurements.

The [per-operation follow-up](PER-OPERATION.md) describes the hardware
clock traces and the experimental clock-ratio predictor.

The [transformer forward power study](TRANSFORMER-POWER.md) profiles board
energy and tests composition for serial, interleaved, and concurrent forward
schedules. The power-budget CLI accepts new mixtures of profiled operations.

The [ring-attention follow-up](RING-ATTENTION-POWER.md) compares preloaded
K/V, a serialized NCCL exchange, overlapped exchange, and AllGather on two
H200s.

The [ring power model study](RING-POWER-MODEL.md) scores shape and layout
interpolation against short replay on unseen sequence lengths.

The [one-GPU power curve test](ONE-GPU-POWER-CURVE.md) holds the operator
sequence fixed and changes buffer reuse to measure the uncertainty in an
operator-only forecast.
