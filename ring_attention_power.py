"""Measure order, overlap and power of a causal two-rank attention ring."""

import argparse
import ctypes as C
from functools import partial
import math
import os
from pathlib import Path
import socket
import time

import torch

from gpu_clock import Clock
from power_budget import compose
from predict import read_json
from replay import Replay, external_event, write_rows
from traffic import NcclCommunicator, save
from transformer_power import PowerTelemetry, idle_reference, phase_statistics, random
from workloads import LOCAL_OPERATIONS


NCCL_BFLOAT16 = 9


def flash(q, k, v, causal):
    result = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, causal, False)
    return result[0], result[1]


class Regions:
    """Separate instrumented replay for checking GPU-stream overlap."""

    def __init__(self):
        self.anchor = external_event()
        self.events = {name: (external_event(), external_event())
                       for name in ("local", "transport", "remote", "merge")}

    def call(self, name, operation):
        start, end = self.events[name]
        start.record()
        value = operation()
        end.record()
        return value

    def intervals(self):
        return {name: [1000 * self.anchor.elapsed_time(start), 1000 * self.anchor.elapsed_time(end)]
                for name, (start, end) in self.events.items()}


class RingAttention:
    def __init__(self, config, tokens, rank, comm):
        self.rank = rank
        self.peer = 1 - rank
        self.chunk = tokens // 4
        self.comm = comm
        torch.manual_seed(config["seed"])
        shape = (1, config["heads"], tokens, config["head_dim"])
        q, k, v = (random(shape) for _ in range(3))
        partition = config["sequence_partition"]

        def select(tensor, device_rank):
            return torch.cat([tensor[:, :, i * self.chunk:(i + 1) * self.chunk, :]
                              for i in partition[device_rank]], dim=-2)

        self.q = select(q, rank)
        self.local = torch.stack((select(k, rank), select(v, rank)))
        self.template = torch.stack((select(k, self.peer), select(v, self.peer)))
        self.expected = select(flash(q, k, v, True)[0], rank)
        self.received = torch.empty_like(self.local)
        self.gathered = torch.empty((2, *self.local.shape), device="cuda", dtype=self.local.dtype)
        self.communication_stream = torch.cuda.Stream()
        self.count = C.c_size_t(self.local.numel())
        self.src = C.c_void_p(self.local.data_ptr())
        self.dst = C.c_void_p(self.received.data_ptr())
        self.gather = C.c_void_p(self.gathered.data_ptr())

    def local_attention(self):
        return flash(self.q, self.local[0], self.local[1], True)

    def remote_attention(self, incoming):
        if self.rank == 0:
            # The earliest local query chunk cannot see either remote chunk.
            return flash(self.q[:, :, self.chunk:, :], incoming[0], incoming[1], False)
        # The final remote chunk is future context for both local query chunks.
        return flash(self.q, incoming[0, :, :, :self.chunk, :],
                     incoming[1, :, :, :self.chunk, :], False)

    def merge(self, own, peer):
        local, local_lse = own
        remote, remote_lse = peer
        if self.rank == 0:
            prefix, local = local.split(self.chunk, dim=-2)
            local_lse = local_lse[..., self.chunk:]
        logsum = torch.logaddexp(local_lse, remote_lse)
        local_weight = torch.exp(local_lse - logsum).unsqueeze(-1)
        remote_weight = torch.exp(remote_lse - logsum).unsqueeze(-1)
        result = (local_weight * local + remote_weight * remote).to(local.dtype)
        return torch.cat((prefix, result), dim=-2) if self.rank == 0 else result

    def exchange(self):
        stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.comm.call("ncclGroupStart")
        try:
            self.comm.call("ncclRecv", self.dst, self.count, NCCL_BFLOAT16, self.peer,
                           self.comm.comm, stream)
            self.comm.call("ncclSend", self.src, self.count, NCCL_BFLOAT16, self.peer,
                           self.comm.comm, stream)
        finally:
            self.comm.call("ncclGroupEnd")

    def allgather(self):
        self.comm.call("ncclAllGather", self.src, self.gather, self.count, NCCL_BFLOAT16,
                       self.comm.comm, C.c_void_p(torch.cuda.current_stream().cuda_stream))

    def forward(self, layout, regions=None):
        if regions:
            regions.anchor.record()

        def execute(name, function):
            return regions.call(name, function) if regions else function()

        if layout == "allgather_first":
            execute("transport", self.allgather)
            own = execute("local", self.local_attention)
            incoming = self.gathered[self.peer]
        elif layout == "overlapped_ring":
            stream = torch.cuda.current_stream()
            self.communication_stream.wait_stream(stream)
            with torch.cuda.stream(self.communication_stream):
                execute("transport", self.exchange)
            own = execute("local", self.local_attention)
            stream.wait_stream(self.communication_stream)
            incoming = self.received
        else:
            own = execute("local", self.local_attention)
            if layout == "serial_ring":
                execute("transport", self.exchange)
                incoming = self.received
            else:
                incoming = self.template
        other = execute("remote", partial(self.remote_attention, incoming))
        return execute("merge", partial(self.merge, own, other))

    def isolated(self):
        own = self.local_attention()
        other = self.remote_attention(self.template)
        return {
            "local": self.local_attention, "exchange": self.exchange,
            "remote": partial(self.remote_attention, self.template),
            "merge": partial(self.merge, own, other), "allgather": self.allgather,
        }

    def check(self, layout, config):
        actual = self.forward(layout).float()
        expected = self.expected.float()
        difference = actual - expected
        relative_rms = difference.square().mean().sqrt() / expected.square().mean().sqrt()
        maximum = difference.abs().max()
        result = {"relative_rms": relative_rms.item(), "max_absolute": maximum.item()}
        if (result["relative_rms"] > config["max_relative_rms_error"]
                or result["max_absolute"] > config["max_absolute_error"]):
            raise RuntimeError(f"Incorrect distributed causal attention for {layout}: {result}")
        return result


def paired_count(sync, name, rank, elapsed, seconds):
    path = sync / f"{name}-{rank}.json"
    temporary = path.with_suffix(".tmp")
    save(temporary, elapsed)
    temporary.replace(path)
    peer = sync / f"{name}-{1 - rank}.json"
    deadline = time.monotonic() + 20
    while not peer.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Other rank did not reach {name}")
        time.sleep(0.004)
    return math.ceil(seconds / max(elapsed, read_json(peer)))


def measure(graph, name, rank, sync, seconds, telemetry, idle_w, rows):
    queue = 8
    graph.measure(queue)
    pilot = graph.measure(queue)
    elapsed = (pilot["host_end_ns"] - pilot["host_start_ns"]) * 1e-9
    count = paired_count(sync, name, rank, elapsed, seconds)
    batch = [{"phase": name, **graph.measure(queue)} for _ in range(count)]
    rows.extend(batch)
    return phase_statistics(batch, graph.periods_per_graph * queue, telemetry, idle_w)


def collect(config, seconds, trace, comm, clock, rank, sync, output, telemetry):
    idle = idle_reference(telemetry)
    save(output / "idle.json", idle)
    baseline = Replay(clock, [[LOCAL_OPERATIONS["gemm"]()]], 32)
    rows, controls, profiles, predictions, validation, checks, intervals = [], {}, {}, {}, {}, {}, {}

    def capture(graph, name):
        return measure(graph, name, rank, sync, seconds, telemetry, idle["power_w"], rows)

    controls["start"] = capture(baseline, "baseline-start")
    for tokens in config["global_tokens"]:
        suffix = str(tokens)
        ring = RingAttention(config, tokens, rank, comm)
        profile = {}
        for name, operation in ring.isolated().items():
            graph = Replay(clock, [[operation]], 16)
            profile[name] = capture(graph, f"{tokens}-isolated-{name}")
        profiles[suffix] = profile
        save(output / "profiles.json", profiles)
        predictions[suffix] = {name: compose(schedule, profile, idle)
                               for name, schedule in config["held_out"].items()}
        save(output / "predictions.json", predictions)

        cases, proof, samples, scenes = {}, {}, {}, {}
        for idx, name in enumerate(config["validation_order"]):
            if name not in cases:
                proof[name] = ring.check(name, config)
                cases[name] = Replay(clock, [[partial(ring.forward, name)]], 8)
            result = capture(cases[name], f"{tokens}-validate-{idx}-{name}")
            samples.setdefault(name, []).append(result)
            validation[suffix] = samples
            checks[suffix] = proof
            save(output / "validation.json", validation)
            save(output / "correctness.json", checks)
        if trace:
            for name in ("serial_ring", "overlapped_ring", "allgather_first"):
                regions = Regions()
                graph = Replay(clock, [[partial(ring.forward, name, regions)]], 1)
                scenes[name] = [dict(graph.measure(4), intervals_us=regions.intervals()) for _ in range(5)]
            intervals[suffix] = scenes
            save(output / "instrumented-intervals.json", intervals)
        controls[f"after-{tokens}"] = capture(baseline, f"baseline-after-{tokens}")
        save(output / "controls.json", controls)
        write_rows(output / "timing.csv", rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--no-intervals", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    rank = int(os.environ["SLURM_PROCID"])
    output = args.output / f"rank-{rank}"
    output.mkdir(parents=True, exist_ok=True)
    sync = Path(os.environ["TMPDIR"])
    torch.cuda.set_device(rank)
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    clock = Clock(rank)
    comm = NcclCommunicator(sync / "ring-rendezvous.bin", rank)
    device = torch.cuda.get_device_properties(rank)
    save(output / "metadata.json", {
        "job_id": os.environ["SLURM_JOB_ID"], "node": socket.gethostname(), "rank": rank,
        "uuid": str(device.uuid), "gpu": device.name, "torch": torch.__version__,
        "config": config, "phase_target_seconds": args.seconds,
    })
    telemetry = PowerTelemetry(clock.pci_bus.value)
    telemetry.start(output / "telemetry.csv")
    try:
        collect(config, args.seconds, not args.no_intervals, comm, clock, rank, sync, output, telemetry)
    finally:
        telemetry.close()
        comm.close()


if __name__ == "__main__":
    main()
