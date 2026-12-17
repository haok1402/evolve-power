# Measuring clocks at operation boundaries

The initial study found that a mixed-period clock was a poor proxy for
each operation. This follow-up keeps the original CUDA 13.2 and PyTorch
environment. It compares two ways to observe clock changes within a period
and tests a revised zero-GPU activity model on a frozen serial suite.

## One-thread sampler

We expected a sampling kernel on one SM to be cheap enough for timing.
The graph, tensors, and atomically stopped sampling thread were held
constant within each trial. Baseline runs bracketed two sampled runs on
the same GPU. The sampler used a high-priority stream and recorded
`%clock64` and `%globaltimer`.

| Workload | Median baseline period | Median sampled period | Relative change |
|---|---:|---:|---:|
| BF16 GEMM | 208.28 µs | 234.07 µs | +12.4% |
| Serial mix | 679.63 µs | 727.59 µs | +7.1% |

The clock measured by the graph markers rose while GEMM cycles per period
increased. The sampling kernel and its associated batch work disrupt the
system enough to reject this method for timing. The experiment did not
isolate the contributions of sampler occupancy and between-batch work.
[Timing and telemetry](runs/sampler-2087080/) · [Phase summary](runs/sampler-first-summary.json)

## Hardware counter sampling

Nsight Systems captures GPU activities and GPC frequency samples on a
common timeline. At 50 kHz the samples are roughly 20 µs apart. We apply
each sample over its preceding interval and integrate the fraction that
overlaps an activity. Short kernel intervals have limited clock resolution.
The clock on a copy's interval measures the GPC domain and is unrelated to
the copy engine's own rate. [NVIDIA GPU metrics guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics)

The first serial capture measured the two GEMMs at approximately 1.63 and
1.65 GHz, while attention ran at 1.85 GHz. The GEMM durations were 175
and 172 µs, with roughly equal GPC cycle estimates. Starting this short
capture changed the measured overall period by 4.35%. This is exploratory
evidence about clock differences and motivates a longer traced control.
[First clock trace](runs/trace-2087169/gpc-summary.json)

The longer calibration captures sampled five isolated operations and two
mixes on the same H200. The two GEMMs in the dense mix took 185 and 181 µs,
compared with 201 µs in isolation. Their measured GPC cycle estimates
were 281k and 278k compared with 277k in isolation. Attention used 178k
cycles in isolation, 184k in the dense mix, and 191k in the light mix.
Using only hardware samples fully inside attention intervals, median
DRAM read throughput rose from 1.0% to 3.8% and 4.5% of the metric's
reference peak. These observations support a context-dependent memory
cost for attention alongside its clock response. The traces do not
identify the cache hit rate or separate the cause of every cycle.
[Calibration traces](runs/per-op-calibration-2087210/gpc-summary.json) · [Interior DRAM samples](runs/attention-interior-dram.json)

Calibration trace timing differed from the untraced window by −1.68% to
+2.23% depending on the workload. The two shortest SM activities, layer
norm and elementwise work, were at the high end of that range.
[Paired timings](runs/per-op-calibration-2087210/case-metadata.json)

## Frozen clock-ratio model

The model obtains a GEMM clock from the earlier duty sweep and energy
balance. For GEMM and attention, it divides measured isolated GPC cycles
by a predicted active clock. The attention clock scales from two measured
attention-to-GEMM ratios in the calibration mixes. Measured durations stay
fixed for the other activities. Measured dispatch and auxiliary work
is charged as the isolated difference between period time and primary
activity time. This uses no measured held-out timing. The earlier power
curve came from a different H200. [Profiles](runs/operation-clock-profiles.json) · [Predictions](runs/operation-clock-predictions.json)

## Held-out results

The validation job replayed each new schedule for ten seconds before
sampling activities. It used one H200 and finished in 126 Slurm seconds
including initialization, baseline runs, and report generation. Capture
shifted period times by −1.61% to +0.15% relative to the preceding window.

| Activity timing method | Within 2% | Mean absolute error | Worst absolute error |
|---|---:|---:|---:|
| Isolated activity times | 7/25 | 7.53% | 17.99% |
| Predicted energy clock and measured clock ratios | 11/25 | 3.71% | 9.79% |
| Actual activity clock, diagnostic for GEMM and attention | 9/15 | 2.44% | 5.79% |

The diagnostic uses clocks measured during validation and is excluded
from the prospective prediction count. It uses the same isolated cycle
estimates and evaluates the residual from that assumption. Seven of nine
GEMMs were within 2% when given their measured clock. Four of six
attention activities still missed, with errors of 3.7–5.8%. Those errors
are consistent with the extra cycles and higher DRAM read throughput
observed in the calibration mixes.

| Held-out period | Measured | Isolated error | Clock-ratio error |
|---|---:|---:|---:|
| Clustered dense | 1,168 µs | +4.42% | +5.20% |
| Alternating attention | 856 µs | +4.86% | +2.93% |
| Clustered memory traffic | 1,092 µs | +3.87% | +3.82% |

The revised model improved activity-level estimates and missed the
whole-period target on all three cases. During the clustered dense
schedule, successive GEMMs ran at approximately 1.48–1.56 GHz. The model
used one GEMM estimate of 1.40 GHz and missed three GEMMs by nearly 10%.
The observed clock trajectory and the changing cost of memory accesses
are distinct sources of error for a scheduler. Accelerating the short
replay remains more promising for whole-period timing on the tested
workloads than using the zero-GPU estimate alone.
[Signed per-activity scores](runs/operation-clock-score.json) · [Held-out traces](runs/per-op-held_out-2087418/) · [Slurm accounting](runs/per-operation-accounting.psv)

The GitHub run directories contain compressed activity timelines, clock
samples, and DRAM samples. Original Nsight archives remain in the
workspace. The launcher limits the environment passed to the profiler
while preserving the selected CUDA device and CUDA 13.2 library path.
