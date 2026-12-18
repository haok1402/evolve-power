# H200 free-clock schedule prediction

A 1.5-second single-GPU replay predicted four new synthetic schedule periods
within 1.69%. The 0.5-second version passed nine of ten, with a worst error of
2.10%. The zero-GPU models missed the target on some schedules, and the
per-kernel target remains unmet. A measured power balance and a clock inferred
from the whole mixed period both gave less reliable timing than direct replay.

## Repeatability

We expected baseline time to drift with warming while GEMM cycles remained
approximately stable. Three H200s ran the same random 4096³ BF16 GEMM for
24 seconds each. Two were on the same node. After the first four seconds,
two-second block medians gave these results.

| GPU placement | GEMM time | Within-run span | First-to-last block change |
|---|---:|---:|---:|
| Node A | 211.09 µs | 0.71% | +2.01% |
| Node B, GPU 1 | 209.72 µs | 0.59% | +2.04% |
| Node B, GPU 2 | 210.01 µs | 0.66% | +1.97% |

The between-run median span was 0.65%. On node A, time rose from 207.17 to
211.34 µs while the counter difference per GEMM went from 280,900 to 280,283
cycles. The sampled temperature went from 45 to 57 °C. This supports a changing
effective clock during this warmup and leaves repeatability beyond 24 seconds
undetermined. NVIDIA's sampled SM clock ran about 10% higher than the
in-graph estimate during this load. The counter estimate covers closely
queued work and includes the graph's device-side dispatch intervals.
[Raw windows](runs/noise-summary.json)

## Held-out predictions

Each static prediction file was written before validation. Replay predictions
were written after a short slice and before the separate validation run,
with a baseline GEMM phase between the two. Validation used the median of
the latter half of a 3- or 5-second replay. The model never used held-out
times to fit parameters. The transformer and MoE fixtures are synthetic
operation mixes with fixed random data and reusable buffers.

| Approach | Within 2% | Mean absolute error | Worst absolute error |
|---|---:|---:|---:|
| Isolated operation times, one GPU | 9/14 | 1.56% | 3.35% |
| Steady energy balance, one GPU | 2/4 | 2.29% | 3.21% |
| 0.5-second replay | 9/10 | 0.86% | 2.10% |
| 1.5-second replay, separate holdout | 4/4 | 0.59% | 1.68% |
| GEMMs scaled by mixed-period replay clock | 0/8 | 6.18% | 7.73% |
| Measured restart curve, total gap and compute | 3/3 | 0.56% | 1.19% |

There is no paired comparison of replay length on the same holdouts. The longer
replay covered four additional schedules. Its measured slice costs were
1.50–1.56 GPU seconds. The isolated profile took about 3 seconds of sampling
per operation, with three GEMM baselines. The full Slurm allocation took
81 seconds including startup and measurement setup. Energy calibration added
21 seconds of sweep time and used a different H200 from the isolated profiles.
The cluster ledger records 1,071 GPU seconds in completed research jobs and
237 in failed attempts, including startup and multiplying by card count.
[Approach ledger](approaches.csv) · [Slurm accounting](runs/slurm-accounting.psv)

In one serial schedule, Nsight Systems changed the period by 0.34%, within
the noise observed in the repeatability experiment. The primary GEMM
activities took 183 and 178 µs, compared with 208 µs per isolated operation.
Attention took 114 µs against 98 µs in isolation. Timing the grouped operation
and the primary CUDA activity has different boundaries, but including the
preceding dispatch interval still leaves GEMM errors above 10%. Smaller
whole-period errors can conceal substantial timing errors for individual
activities. Separate CUDA event markers around every operation increased
observed periods by 3–10% in the first validation set.
[Trace comparison](runs/serial-trace-score.json) · [Initial scores](runs/local-score.json)

The energy model charges one measured idle board draw across a schedule and
adds incremental operation energies. On the duty sweep, the board averaged
690–691 W at roughly 1.33–1.35 GHz effective clock during continuous GEMM.
At a 60% measured duty fraction it averaged 639 W at 1.60 GHz during active
GEMMs. Using a 127 W measured idle baseline, the inferred incremental GEMM
energy went from about 119–121 mJ to 152 mJ. The model linearly interpolates
these GEMM energy points. The other operations retain their measured
duration and incremental energy. The model uses the reported 700 W limit
and the observed frequency range, with no voltage curve or fitted schedule
offset. Runtime uses normal free clocks throughout. Independent fixed-clock
measurements would separate frequency effects from duty cycle and cache or
temperature changes. [Duty sweep](runs/duty-profile.json) · [Energy scores](runs/energy-score.json)

## Power-cap history and idle gaps

We expected the first GEMMs after sufficiently long gaps to speed up. The
GPU counter tracks active four-GEMM groups without spanning the idle gap.
A follow-up measured 128 such groups per restart, about 100 ms of work.
Controls include the natural gap between graph submissions.

| Observed gap | First group, per GEMM | Group 17 | Group 65 | Group 128 |
|---|---:|---:|---:|---:|
| 0.080 ms | 213.4 µs | 208.3 µs | 207.6 µs | 209.2 µs |
| 10.19 ms | 219.3 µs | 182.6 µs | 198.6 µs | 213.4 µs |
| 59.22 ms | 178.5 µs | 175.7 µs | 202.7 µs | 202.7 µs |

The response changes over tens of milliseconds and still differs from
the control near 100 ms after the 59 ms gap. The 10 ms probe shows a
delayed speedup. This distinguishes the effective clock response from
NVML's documented one-second reporting average and leaves the internal
averaging window unidentified. A lookup that linearly interpolates the
measured restart curves passed all three held-out gap-plus-compute totals.
Its first four GEMMs after the unseen 24 ms gap missed by 11.3%. This
lookup applies to the measured GEMM prelude and restart shape.
[Long recovery trace](runs/idle-2086637/timing.csv) · [Unseen gaps](runs/controller-score.json)

## Copies and collectives

These measurements vary one traffic type around repeated GEMMs, rerunning
the baseline at the start, middle, and end. Pair periods join both streams
before repeating. Power is measured per GPU.

| Traffic | Alone per call | GPU board power alone | GEMM plus traffic period | GPU board power together |
|---|---:|---:|---:|---:|
| 256 MiB device-local copy | 126.8 µs | 617 W | — | — |
| 32 MiB host to device | 609.5 µs | 140 W | 609.6 µs | 379 W |
| 32 MiB device to host | 707.3 µs | 141 W | 707.5 µs | 349 W |
| 64 MiB NVLink peer copy | 172.0 µs | 217 W | 219.8 µs | 693 W |
| 64 MiB two-rank NCCL AllReduce | 243.8 µs | 328 W | 420.0 µs | 615 W |

The host copies remained the critical path for these pairs. The copy tail
can leave the SMs idle, so a clock ratio spanning a whole pair is not
a measurement of the GEMM's active clock. The peer-copy destination drew
about 208 W in isolation versus 127–128 W in the GEMM-only phases. On the
source, GEMM alone took 206 µs in the middle baseline. With peer traffic,
the 220 µs pair ran at about 1.29 GHz effective clock versus 1.37 GHz in the
baseline. This is consistent with a substantial clock cost in that pair.

The AllReduce pair took 420 µs, between the 244 µs isolated maximum and the
451 µs isolated sum. Its board power was lower than in the GEMM-only phases.
An independent-progress model predicted 538 µs for the separate NCCL
holdout versus 783 µs measured on the slowest rank, a 31.3% miss. The same
model missed the peer holdout by 1.3%. These timings reject the use of
isolated durations and additive energy alone to predict NCCL overlap. They
leave the precise split between SM occupancy, launch ordering, bandwidth
contention, and clock effects unresolved. NCCL runtime logs confirm
Ring/Simple for the 64 MiB AllReduce, following the SpecRSI pilot's
dispatch checks. There is no cross-node or real-training validation in this
dataset. [Host phases](runs/host-summary.json) · [Peer phases](runs/peer-summary.json) · [AllReduce phases](runs/allreduce-rank0-summary.json) · [SpecRSI notes](spec-rsi.md)

## Scope of the predictor

Use the zero-GPU model to compare coarse candidate schedules, then measure a
brief replay of promising schedules when the ordering changes enough to
matter. For NCCL, capture the actual algorithm and overlap on the target
topology. The current Python CLI gives operation intervals, estimates of
effective clock where the profile supports them, and a historical residual
range when supplied. A residual range describes its validation set and
does not establish a future coverage probability. Schedule makespan and
individual activity timing need separate evidence. [CLI and schema](README.md)

## GPU power literature for infra-RSI

The board governor responds to power from the whole workload. For a repeated
region that sustains the cap, `time = board energy / average board power`
gives `time ≈ board energy / enforced cap`. A candidate can run the same
number of compute cycles faster by reducing memory traffic and sustaining a
higher clock. When the region has idle time or mixed cap states, measure time
and energy together. For attention and collective overlap, charge extra work
and stalls as well as changes in clock. [Joule, §2–3](https://arxiv.org/html/2611.32440v1)

| Study | What it established and under which conditions |
|---|---|
| Joule (Liu et al., 2026 preprint) | A calibrated voltage/frequency and data-path model obtained **0.69% mean and 2.39% worst** held-out-family energy error on B200 given measured events. It demonstrates the value of reducing traffic even when its latency is hidden. The error describes the tested kernel families with hardware counters. [Paper, §5.2](https://arxiv.org/html/2611.32440v1) |
| Dédale-Sim (Jiang et al., 2026 preprint) | An event-driven model tracks shared resources, power-control delays, and temperature-dependent leakage. On 700 W H100, mean time and energy errors were **3.4% and 3.5%** for GEMM beside all-reduce, and **3.0% and 2.9%** for distributed training steps. The method used calibration across clocks and a trace per workload. [Paper, §4–5](https://arxiv.org/html/2612.19598v1) |
| H100/H200 power-capping study (Ujeniya et al., 2026 preprint) | The 200–700 W sweep compared DGEMM, a memory-bandwidth benchmark, and ViT. H200 memory draw consumed a meaningful part of the board budget, and limiting power affected SM clock and performance differently by workload. These cap sweeps establish the mechanism across Hopper cards. The local measurements below use the cluster's existing cap. [Paper, §3–5](https://arxiv.org/html/2604.11391v1) |
| Wattchmen (Tran et al., ICS 2026) | Instruction energies from microbenchmarks plus measured instruction counts, cache behavior, and duration gave **12% mean absolute percentage energy error** on H100 across the study workloads. Useful for attribution and coarse screening. [Paper](https://arxiv.org/abs/2603.26435) |
| ET (Tran et al., AsHES 2026) | Estimates collective energy per byte using component measurements and network profiling across devices and message sizes. This is a starting point for calibrating a particular transport. Compute/collective overlap still needs a timing and shared-power model. [Paper](https://impact.ornl.gov/en/publications/et-bridging-the-gap-on-energy-telemetry-for-multi-gpu-communicati/) |
| Part-time Power Measurements (Yang et al., 2024) | External measurements and pulse workloads found that `nvidia-smi` missed parts of the activity on the tested A100s and H100s. NVIDIA documents a one-second board-power reporting average on H200-class GPUs and a cumulative energy query. Use the cumulative counter over repeated windows and validate timing separately. A reporting window gives no measurement of the governor's response time. [Paper](https://arxiv.org/abs/2312.02741) · [NVML telemetry](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) |
| Not All GPUs Are Created Equal (Sinha et al., 2022) | Large-scale measurements show performance variation among nominally identical devices. Use the same GPU or same rank placement when measuring a small software speedup. [Paper](https://arxiv.org/abs/2208.11035) |

### What the local measurements add

- A continuous GEMM warmed enough to slow by about **2%** in 24 seconds at
  nearly constant measured cycles. Within-run warm block medians spanned
  **0.59–0.71%** across the three GPUs tested above. An apparent speedup at
  that scale needs a paired repeatability interval. A measured active clock
  explains many GEMM changes, while some attention activities still miss by
  **3.7–5.8%** with their observed clocks and isolated cycle estimates.
  [Per-operation measurements](PER-OPERATION.md)
- On one H200, changing only buffer reuse raised LayerNorm from **421 W to
  449 W** with the same operation sequence and data values. Shape and op name
  leave out memory-system state. For cost predictions, include the actual
  implementation, shape, buffer reuse, and concurrent activity.
  [One-GPU test](ONE-GPU-POWER-CURVE.md)
- At 8,192 tokens on two H200s, overlapping the NCCL exchange raised average
  power from **664 to 692 W per GPU** and lowered time from **1.347 to 1.240
  ms**. Additive composition got the overlapped case's watts within **0.21%**
  and predicted a period **8.4% too short**. A two-second replay on an actual
  pair had at most **1.66%** error in mean power against longer windows on the
  tested holdouts. That compares averages on matched two-rank NVLink layouts.
  [Ring measurements](RING-ATTENTION-POWER.md) · [Replay holdouts](RING-POWER-MODEL.md)

### Proposed infra-RSI evaluation

1. **Screen changes in the execution graph.** Keep streams, dependencies,
   and buffer reuse. Use measured cycles where stable, cache and HBM traffic
   where relevant, and a conservative residual range for free-clock timing.
   For collective nodes include the actual algorithm, protocol, rank layout,
   link traffic, and overlap. The single GPU can measure local kernels and
   memory effects. Link and contention measurements must come from the target
   path or a previously characterized equivalent. Trace-based graph
   transformations and topology modeling have independent precedents.
   [Daydream](https://www.usenix.org/conference/atc20/presentation/zhu-hongyu) · [ASTRA-sim 2.0](https://arxiv.org/abs/2303.14006) · [SpecRSI dispatch checks](spec-rsi.md)
2. **Rank close candidates with paired, free-clock timings.** Alternate
   warmed baseline and candidate blocks on the same device or rank placement
   (for example ABBA), under the same data, prelude, and operational load.
   Record unprofiled step or serving latency, joules per unit of work, and
   baseline drift. Measure active clock and traffic in a separate diagnostic
   run when needed. Nsight Compute's default clock and cache controls can
   change the measurement context. For in-context counters use
   `--clock-control none` and, when cache reuse matters, `--cache-control none`
   with an appropriate application or range replay.
   [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#clock-control)
3. **Accept measured critical-path gains.** Report the paired speedup and its
   repeatability interval at the clocks the workload actually gets. Treat a
   higher clock caused by lower energy per unit of work as a genuine gain.
   If the interval overlaps zero, call the ranking unresolved for that
   context. Confirm changes to the collective path with a short replay using
   the intended topology when available. A 2% error claim for board energy,
   elapsed time, or individual kernels requires validation for that metric.
