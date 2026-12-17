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
