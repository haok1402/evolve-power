# Testing a power model for ring attention

This experiment asks whether measurements of a two-rank BF16 causal
attention ring predict average active board power on unseen sequence
lengths. It scores energy and time alongside watts, since workloads
at the cap can draw similar power and still have different throughput.

Calibration uses the 2,048- and 8,192-token measurements from the previous
NVLink run. The same Flash Attention pieces, zigzag causal partition,
NCCL transport options, and softmax merge are used at new lengths of
3,072, 4,096, and 6,144. Each length has four scheduled variants.
The results estimate the mean of both GPU boards under a repeated
period. Individual launch peaks and per-rank prediction errors are
outside the accuracy claims. [Calibration run](RING-ATTENTION-POWER.md)

The zero-GPU forecasts were recorded before the held-out run.

- **Isolated composition** interpolates the measured operation times and
  incremental energies, then composes them with dependencies and the
  prior cap budget. Attention uses linear and quadratic work terms.
  Exchange, AllGather, and the memory-heavy merge use affine scaling with
  token count.
- **Layout-conditioned energy and time** interpolates the measured
  period and incremental energy of a matched layout. For each quantity
  `y`, it linearly interpolates `y / tokens` between the two calibration
  points and multiplies by the new length. This represents a linear
  traffic term and a quadratic attention term, with coefficients
  determined entirely by the anchors. It adds the measured idle draw
  over the predicted time, then divides energy by time to get watts.
- **Watts-only baselines** interpolate measured average watts for the
  layout or return the enforced board cap. These have no energy or
  timing forecast.

An additional measurement takes a short replay of the new schedule, saves
the estimate, and compares it with a separate four-second replay. Each
measurement discards the first second before taking the slope of
cumulative NVML energy. This approach needs GPU time for the new
schedule and captures the interaction between compute and K/V traffic
directly. The GPU allocation includes setup, correctness checks, baseline
controls, and later validation.

This is an interpolation experiment within a single attention family.
Changing the number of ranks, link, tensor shape, or overlap layout
requires separate calibration and validation. Models that aim for that
generalization need event and bandwidth accounting, shared-resource
contention, and a model of the GPU's clock response.
[Joule](https://arxiv.org/abs/2611.32440) · [Dédale](https://arxiv.org/abs/2612.19598)

[Held-out specification](schedules/ring-power-holdout.json) · [Frozen predictions](runs/ring-power-model-predictions.json)

## First holdout set

Calibration and validation were on different H200 pairs, each connected
by NVLink. The test covered twelve schedules and included power below
the cap. The fixed-cap baseline missed all twelve at the 2% target.

| Method | Mean power error | Worst power error | Within 2% |
|---|---:|---:|---:|
| Isolated composition | 7.71% | 13.06% | 1/12 |
| Layout-conditioned energy and time | 4.62% | 7.84% | 1/12 |
| Interpolated watts | 7.84% | 11.52% | 0/12 |
| Always report the cap | 20.45% | 42.32% | 0/12 |
| Two-second replay | 0.72% | 1.66% | 12/12 |

Conditioning on the layout reduced the mean time error to 1.33% and
the mean energy error to 3.75%. At 4,096 tokens the conditioned model
predicted 565 W for overlap, compared with 613 W measured. Thus even
the improved timing model still underestimated power at this shape.

The short replay's worst errors were 0.59% for time and 1.65% for energy.
These are differences between short and longer measured windows and
include repeatability and telemetry error. They do not represent a
calibration of the physical sensor accuracy.
[Scores and signed residuals](runs/ring-model-2091984/score.json)

## Cap headroom on a second holdout set

The first attempt underestimated power as the workload approached the
cap. The follow-up interpolates `log(cap - watts)` between measured
points, then converts the result back to watts. This empirical
interpolation represents diminishing power headroom as load rises.
The period still uses the linear and quadratic work terms, and energy
is the predicted watts times the period across both GPUs.

We froze one variant using the original two anchors and one using an
additional 4,096-token anchor from the first study's short replay.
The added anchor costs roughly two seconds per layout on each of two
GPUs. The second suite sets aside 2,560, 5,120, and 7,168 tokens for
validation. None of these sizes informed the coefficients or the
choice of measurement anchors.
[Second holdouts](schedules/ring-power-saturation-holdout.json) · [Frozen forecasts](runs/ring-power-saturation-predictions.json)
