# Operator-only power curves on one H200

An operator schedule identifies what work is requested. To predict board
power we also need enough information to identify the operating state.
This experiment changes buffer reuse while keeping operator type, shape,
dtype, numerical inputs, order, and call count fixed. It uses one H200
throughout, with clocks and power limits left at their configured settings.

## Matched workloads

Each candidate runs the same sequence of LayerNorm, GEMM, Flash Attention,
LayerNorm, Flash Attention, and GEMM segments. A segment contains a fixed
number of calls established from an isolated profile before the sequence
runs. LayerNorm uses a 1,024-by-4,096 BF16 input. Causal attention uses
16 heads, 2,048 tokens, and head width 128. GEMM uses the same inputs
in both cases. For the other operations, one variant reuses its buffers.
The second rotates eight distinct allocations with identical data.
Each variant ran twice in reuse, rotate, rotate, reuse order, interleaved
with a reference GEMM. This changes the memory reuse context seen by
the same logical schedule. It does not isolate the relative contributions
of cache, DRAM, and frequency.
[Experiment specification](schedules/onegpu-power-curve.json) · [Exact operation counts](runs/onegpu-power-curve-2092261/operations.json)

| Operation | Reused buffers | Rotated buffers | Difference |
|---|---:|---:|---:|
| LayerNorm | 421 W | 449 W | 29 W |
| Flash Attention | 483 W | 498 W | 15 W |
| GEMM | 695 W | 695 W | Within the control spread |

These are median late-phase board-power estimates from cumulative energy.
LayerNorm repeats occupied 420.2–422.7 W with reuse and 447.0–451.0 W
with rotation. If the predictor sees identical inputs for two operating
states at watts `a` and `b`, its best possible worst relative error for
those two values is `abs(a-b)/(a+b)`. The measured LayerNorm medians
imply 3.28%. Even the closest repeats imply 2.79%. The operator-only
input is therefore insufficient for a 2% guarantee on these measured
states, independently of timeline alignment.
[Scores and measurement ranges](runs/onegpu-power-curve-2092261/score.json)

## Predicting the curve

The model predicts a piecewise power curve from isolated board watts,
operation counts, and measured elapsed time per call. The operator-only
version uses the reused-buffer profiles for both cases. The buffer-aware
version selects the calibration for the supplied pattern. Both forecasts
were written before running any held-out sequence. Power differences
were scored in one-second wall-time bins over the common measured and
predicted duration. The reference is the observed change in NVML
cumulative board energy within each bin. NVIDIA's standard H200 power
query reports a one-second average. These instruments give no validation
of the shape or peaks of a microsecond-scale power waveform.
[NVML documentation](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)

| Buffer pattern | Operator-only mean error | Pattern-aware mean error | Operator-only worst error |
|---|---:|---:|---:|
| Reuse | 2.34% | 2.34% | 4.16% |
| Rotation | 10.45% | 2.06% | 27.85% |

The exact same operation count finished in about 15.03 seconds with
reuse and 16.17 seconds with rotation. The operator-only forecast used
15.00 seconds for both, shifting predicted transition times for the
rotated case. Giving the model the actual buffer pattern improved the
curve and still left bins outside 2%. Knowing approximate
memory reuse is useful for both power and throughput. Accurate changes
across operation boundaries also depend on thermal and clock history.
[Predictions](runs/onegpu-power-curve-2092261/predictions.json) · [Per-bin errors](runs/onegpu-power-curve-2092261/score.json)

![Measured and forecast board power on one H200](runs/onegpu-power-curve-2092261/curve.svg)

## Scope of a one-GPU estimate

One GPU can measure local compute and memory power for controlled
workloads. The tool can turn that calibration into an envelope for
the measured cache-reuse alternatives. It can also forecast a specific
pattern when it is known. The envelope reflects only the measured
patterns. A reliable forecast for an arbitrary schedule needs execution
details such as reuse, launch timing, overlap, and initial power state.

For ring attention, a one-GPU test with resident peer K/V gives the
compute side of a forecast. The power and timing of remote K/V arrivals
require link and peer-state information or a measured communication
model. For example, the earlier two-H200 2,048-token test measured
428 W per GPU when serializing an exchange and 467 W when overlapping
the same calls. An unordered list of the operations loses that distinction.
[Two-GPU ring measurements](RING-ATTENTION-POWER.md)

If the curve of interest is power versus clock, a one-GPU duty sweep
supplies conditional points at the observed clocks. Temperature, data
movement, and active duty still specify those points. A cap-limited sweep
gives limited evidence for unconstrained frequencies.
[Free-clock duty sweep](runs/duty-profile.json)

```bash
python3 -B power_curve.py predict runs/onegpu-power-curve-2092261/profiles.json \
  runs/onegpu-power-curve-2092261/operations.json
```

Pass `--buffer-pattern reuse` or `--buffer-pattern rotate` for a specific
forecast. The default emits the two calibrated curves and a per-phase
envelope over watts and time.
