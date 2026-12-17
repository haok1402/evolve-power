# Lessons from the SpecRSI preliminary experiment

The independent FP8 experiment stores its graph, prediction, timing,
and trace audit for each revision. The standalone graph cost was a
device critical-path estimate. The paired runner measures the slowest
rank and audits overlap using recorded GPU timestamps. For this study,
the predictor should accept graph dependencies and stream assignments
and provide predicted intervals, so the same audit can compare predicted
and observed overlap as well as makespan.

The one-GPU projection probes identified promising kernel changes and
the paired eight-GPU timings measured the net step impact. This is the
precedent for using cheap kernel profiles as predictor inputs and
reserving measured whole-schedule checks for validation.

The Ring/NVLS probe measured 3.348 and 2.609 ms on the model's 640 MiB
BF16 payload. Both dispatch paths shared a CUDA kernel name. A
communication profile needs separate keys for the actual algorithm,
payload, rank count, and topology, with the runtime algorithm checked
using NCCL trace metadata. This eight-rank latency comparison gives no
independent H200 power measurement. It validates the role of dispatch
metadata and gives a future end-to-end check for the model.

Local sources in the SpecRSI workspace:

- `spec-evolve-fp8-isolated/ITERATIONS.md`
- `spec-evolve-fp8-isolated/results/bench/r2-probe/summary.json`
- `spec-evolve-fp8-isolated/results/bench/r1/profile/schedule.json`
- `spec-evolve/experiments/qwen/bench/ITERATIONS.md`
