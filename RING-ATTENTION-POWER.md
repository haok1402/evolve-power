# Power and timing with K/V traffic between attention tiles

The earlier transformer-forward experiment used one GPU and omitted
communication. The earlier two-GPU experiment paired unchanged GEMMs
with a peer copy or NCCL AllReduce. This test instead places actual K/V
traffic inside a causal attention computation. Each rank keeps its
queries, sends one packed BF16 K/V shard, computes partial attention
against local and incoming keys, and merges the partial softmax results.
The forward ring uses grouped send/receive; an AllGather materialization
is a separate comparison. [Ring Attention](https://arxiv.org/abs/2310.01889) · [NCCL point-to-point operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/p2p.html)

## Experiment

The two H200s share an NV18 connection. Each rank owns two sequence
quarters in a balanced zigzag partition. With 32 heads and a 128-wide
head, each rank sends 16 MiB of K/V at 2,048 tokens and 64 MiB at 8,192
tokens, and receives the same amount. The benchmark checks each causal
output against an ordinary Flash Attention call over the unpartitioned
sequence. Both ranks time the same number of graph periods. Makespan
uses the slowest rank and energy sums the estimates of both boards.

| Schedule | Work |
|---|---|
| Preloaded control | Local attention, preloaded peer attention, merge |
| Serialized ring | Local attention, grouped K/V send/receive, peer attention, merge |
| Overlapped ring | Send/receive and local attention on separate streams, then peer attention and merge |
| AllGather first | NCCL AllGather of both K/V shards, then the same attention and merge |

Each rank profiles its own local attention, exchange, peer attention,
merge, and AllGather on the same GPU pair. The predictions compose
isolated operation times and incremental board energies, assume
independent progress across streams, and enforce the measured 700 W
limit in the constant-energy model. Each prediction is saved before any
corresponding held-out graph runs. The measured energy uses NVML's
cumulative counter over repeated schedules after the first second.
Separate event-instrumented replays check overlap and are excluded from
the main timing and energy samples.

## Reproduce

```bash
sbatch -A nvr_elm_llm -p batch -q interactive --nodes=1 --ntasks=2 --gpus=2 \
  --cpus-per-task=2 --mem=16G --time=00:04:00 -J power-ring-attention \
  --output=runs/slurm-%j.log --wrap='bash run-ring-attention-power.sh'
python3 -B score_ring_attention.py runs/ring-attention-<job>
```

## Results

The output matched unpartitioned causal attention at both lengths and on
both ranks. Across the four layouts, the worst normalized RMS difference
was 0.301%, and the largest absolute BF16 output difference was 0.00196.
NCCL logged P2P/CUMEM in both directions and Ring/Simple for AllGather at
both payload sizes. [Correctness](runs/ring-attention-2088408/rank-0/correctness.json) · [Transport evidence](runs/ring-attention-2088408/transport-evidence.txt)

| Tokens | Schedule | Slowest-rank time | Avg. active board W per GPU | Energy across both GPUs |
|---:|---|---:|---:|---:|
| 2,048 | Preloaded peer K/V | 150 µs | 494 W | 148 mJ |
| 2,048 | Serialized ring | 232 µs | 428 W | 199 mJ |
| 2,048 | Overlapped ring | 203 µs | 467 W | 189 mJ |
| 2,048 | AllGather first | 243 µs | 438 W | 212 mJ |
| 8,192 | Preloaded peer K/V | 1,120 µs | 683 W | 1,530 mJ |
| 8,192 | Serialized ring | 1,347 µs | 664 W | 1,789 mJ |
| 8,192 | Overlapped ring | 1,240 µs | 692 W | 1,716 mJ |
| 8,192 | AllGather first | 1,408 µs | 648 W | 1,824 mJ |

Putting communication between the two attention tiles reduced average
board watts and increased both time and total energy compared with
preloaded K/V. Overlapping the exchange raised average watts relative to
the serialized schedule and shortened time by 12.7% and 7.9% at the two
lengths. Energy fell by 4.8% and 4.1%. Event-instrumented checks show
overlap between the transfer and local attention. At 2,048 tokens the
measured overlap was about 63 µs per rank. The extra markers changed
period times by several percent, so the overlap intervals are qualitative
support for the untimed stream structure.

The isolated 64 MiB K/V exchange added 93 mJ of incremental energy
across both GPUs in its own loop. Inserting that exchange between the
attention tiles added 202 mJ relative to the preloaded schedule, after
subtracting idle board draw over the longer duration. The 16 MiB case
gave 23 mJ in isolation and 30 mJ when inserted. These differences
include changes to the surrounding compute and memory behavior. They
cannot be attributed solely to the bytes on the link.

The independent-progress energy model predicted the overlapped
schedules 15.7% and 8.4% too fast. For the 8,192-token overlap it
predicted average board power within 0.21% and underestimated energy
by 8.2%. Matching average watts near saturation therefore leaves
substantial schedule error. A scheduler needs communication profiles
conditioned on the concurrent compute and on placement, or a short
replay of the exchange and attention together.

This is a two-rank forward attention subgraph with one K/V exchange
round. Multi-hop rings, inter-node links, tensor-parallel reductions,
and backward passes remain outside these measurements. The test used
two GPUs for 140 Slurm seconds, including setup, controls, and timing.
[Predicted and measured scores](runs/ring-attention-2088408/score.json) · [Run directory](runs/ring-attention-2088408/)
