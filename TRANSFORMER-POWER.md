# Transformer forward power on one H200

We can measure an average board-power and energy operating point for a
repeated operation with known shape, data, and execution context. We can
use those points to predict whole-schedule power provisionally. A kernel
name alone carries insufficient information about its clock, residency,
and memory traffic.

## Measurement and model

The fixture uses random BF16 data and weights, width 4096, 32 attention
heads, pre-layer normalization, causal Flash Attention, residual
connections, and an 8192-wide GELU MLP. Forward schedules pass actual
activations through the block. Calibration repeatedly runs each operation
with its own fixed random input tensors of the same shapes. An operation
may include several CUDA activities, for example projection setup or
attention layout handling.

The H200 exposes cumulative board energy through NVML. We estimate watts
from its slope after discarding the first second of each three-second
phase. The regular NVML power query is a separate check and is averaged
over one second on H200. These measurements do not resolve the power
waveform of an individual launch. Each benchmark run measures its
own idle board power and uses the same GPU for its isolated profiles
and forward schedules. [NVML device queries](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)

For each isolated operation, we subtract measured idle board power and
derive incremental energy per call. Measured device and host times account
for gaps between graph batches. For a new schedule with predicted duration
`T`, the additive model is `P_idle + sum(incremental energy) / T`. The
schedule timing uses isolated operation times and independent progress on
concurrent streams. The cap variant lengthens the predicted duration if
unchanged incremental energy would exceed the reported limit. All
predictions are written before constructing the held-out forward graphs.
A separate diagnostic supplies the measured schedule duration to isolate
energy additivity. It is excluded from prospective results.

## Isolated operation power

Selected estimates of active board power, in watts. Full profiles include
per-call energy, effective clock over graph windows, temperature, and activity duty.

| Operation | 1,024 tokens | 4,096 tokens |
|---|---:|---:|
| First layer norm | 397 W | 654 W |
| QKV projection | 698 W | 693 W |
| Causal attention | 450 W | 678 W |
| Output projection | 699 W | 688 W |
| MLP up projection | 698 W | 691 W |
| MLP down projection | 696 W | 692 W |

The isolated 1,024-token attention call took 53.9 µs and consumed about
24 mJ of board energy during its active window. At 4,096 tokens it took
500 µs and consumed about 339 mJ. A different activation or cache
footprint can change the operating point even at the same shape.
[Isolated profiles](runs/transformer-power-2088065/profiles.json)

## Serial and overlapping transformer work

| Held-out period | Predicted power | Measured power | Incremental energy error | Time error |
|---|---:|---:|---:|---:|
| Attention path, 1,024 tokens | 638 W | 690 W | −9.0% | +0.2% |
| Full forward, 1,024 tokens | 655 W | 694 W | −7.7% | −0.9% |
| Full forward, 4,096 tokens | 686 W | 691 W | −0.5% | +0.3% |
| Two serial microbatches | 686 W | 692 W | −0.7% | +0.3% |
| Attention and MLP interleaved across two microbatches | 686 W | 694 W | −0.9% | +0.4% |
| Two data-dependent layers | 686 W | 692 W | −0.6% | +0.4% |
| Two microbatches on different streams | 700 W | 694 W | +1.1% | +0.1% |

The table uses active board power and the constant-energy cap model.
All seven measured schedules were close to the cap. Reporting 700 W
without a model achieved 1.1% mean power error on this subset, compared
with 2.5% for composition. That success at estimating average watts does
not establish accurate energy or time estimates. The additive model
underestimated the incremental energy of both 1,024-token schedules
even when supplied the measured duration. The order-only effect between
the two serial microbatch layouts was within the control variation.

For the overlapped case, independent progress at the isolated timings
would imply 1,255 W. The constant-energy cap model predicted 4.496 ms
and the observed period was 4.492 ms. The close agreement is specific
to this saturating workload and within the timing control span. It
does not establish that energy adds under arbitrary overlap and does
not identify where the two microbatches contended for GPU resources.
[Predictions and signed errors](runs/transformer-power-2088065/score.json)

## Shorter prefill made composition worse

The 128-token test calibrated the same block shapes on a second H200
before running its four held-out schedules. Shorter operation times
gave a wider spread of isolated steady-loop power. Isolated causal
attention drew about 195 W after accounting for replay duty. End-to-end
forward periods still ran near the cap.

| Held-out period | Predicted power | Measured power | Predicted board energy | Measured board energy |
|---|---:|---:|---:|---:|
| Attention path | 552 W | 677 W | 33.6 mJ | 45.3 mJ |
| Full forward | 588 W | 701 W | 71.2 mJ | 89.3 mJ |
| Two data-dependent layers | 588 W | 698 W | 142.4 mJ | 178.5 mJ |
| Two microbatches on different streams | 700 W | 701 W | 136.7 mJ | 153.7 mJ |

Power shown here is the active-window estimate. The full forward's
direct measured wall-phase average was 695.6 W. The short-context
model missed time by 5.0–11.0% and underestimated incremental energy
by 11.1–29.5%. Even with the measured time supplied, its mean power
error was 18.0%. These errors exceed the observed baseline variation
and point to a difference between isolated-operation energy and the
actual forward context. Possible contributors include reuse, memory
traffic, and clock behavior. This experiment did not separate them.
[Short isolated profiles](runs/transformer-power-2088169/profiles.json) · [Short held-out scores](runs/transformer-power-2088169/score.json)

Across all eleven forward schedules, the nominal 700 W cap gave a
power estimate within 2% on ten cases because the workloads were
generally near saturation. That shortcut gives no estimate of how
much work fits into a second, and the experiment provides limited
evidence for workloads far below the cap.
[GPU accounting](runs/transformer-power-accounting.psv)

## Grad-free and training forward

On the same H200, we alternated a grad-free forward and a grad-enabled
forward that retained the activations for backward. The operations and
inputs used the same block, BF16 weights, and token counts.

| Tokens | Inference W | Training-forward W | Inference J per forward | Training-forward J per forward |
|---|---:|---:|---:|---:|
| 1,024 | 690.9 | 689.5 | 0.3543 | 0.3531 |
| 4,096 | 691.5 | 691.3 | 1.5904 | 1.5930 |

Energy differences were at most 0.34% in these paired runs. The test
supports reusing these forward profiles as a starting point when training
executes the same forward kernels. Backward, recomputation, weight
updates, and collectives need their own profiles. Decode also needs a
separate workload because KV-cache traffic, token and batch shapes, and
available parallelism differ from prefill.
[Paired forward measurements](runs/transformer-modes-2088131/forward-modes.json)

## Predict another mixture

`power_budget.py` uses the measured profile set and accepts a schedule
with named operations in each stream. These are the same streams and
optional dependencies supported by `predict.py`. A small attention path
schedule is valid JSON.

```json
{"streams":[["norm1","qkv","sdpa","out","resid1"]]}
```

```bash
python3 -B power_budget.py predict runs/transformer-power-2088065 schedule.json --tokens 4096
```

The model is useful for screening known operation mixtures with similar
clocks and memory behavior. For a new cache regime, overlap pattern, or
hardware configuration, a short replay gives a direct calibration of the
combined load. Energy and throughput carry more information than watts
alone once a workload reaches the cap. More general power models need
conditional operation energy and shared-resource behavior.
[Joule](https://arxiv.org/abs/2611.32440) · [Dédale](https://arxiv.org/abs/2612.19598)
