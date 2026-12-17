"""Collect isolated free-clock profiles and a single-variable idle transient probe."""

import argparse
import json
import os
from pathlib import Path
import socket
import time

import torch

from gpu_clock import Clock
from replay import Replay, write_rows
from telemetry import Telemetry
from workloads import LOCAL_OPERATIONS


def isolated(args, clock, operations):
    graphs = {key: Replay(clock, [[operation]], 32) for key, operation in operations.items()}
    names = list(graphs.keys() - {"gemm"})
    names.sort()
    trials = ["gemm", *names[: len(names) // 2], "gemm", *names[len(names) // 2 :], "gemm"]
    rows = []
    for index, name in enumerate(trials):
        phase = f"{index:02d}-{name}"
        rows.extend(graphs[name].measure_for(queue=8, seconds=args.seconds, phase=phase))
    return rows


class Burst:
    """Measure four-GEMM groups inside one uninterrupted replay."""

    def __init__(self, clock, operation, groups=8, gemms=4):
        self.stream = torch.cuda.Stream()
        self.graph = torch.cuda.CUDAGraph()
        self.gemms = gemms
        marks = torch.empty((groups + 1, 3), device="cuda", dtype=torch.int64)
        self.marks = marks
        self.host_marks = torch.empty_like(marks, device="cpu", pin_memory=True)
        pointers = [mark.data_ptr() for mark in marks]
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph, stream=self.stream):
            clock.stamp(pointers[0], self.stream.cuda_stream)
            for pointer in pointers[1:]:
                for _ in range(gemms):
                    operation()
                clock.stamp(pointer, self.stream.cuda_stream)

    def measure(self, *, phase, requested_gap_us, load_end_ns):
        host_start = time.monotonic_ns()
        with torch.cuda.stream(self.stream):
            self.graph.replay()
            self.host_marks.copy_(self.marks, non_blocking=True)
            self.stream.synchronize()
        host_end = time.monotonic_ns()
        points = self.host_marks.tolist()
        rows = []
        for position, (begin, end) in enumerate(zip(points, points[1:])):
            tick_start, gpu_start, sm_start = begin
            tick_end, gpu_end, sm_end = end
            rows.append({
                "phase": phase, "host_start_ns": host_start, "host_end_ns": host_end,
                "gpu_start_ns": gpu_start, "gpu_end_ns": gpu_end,
                "event_us_per_period": None,
                "stamp_ns_per_period": (gpu_end - gpu_start) / self.gemms,
                "stamp_cycles_per_period": (tick_end - tick_start) / self.gemms
                if sm_start == sm_end and tick_end > tick_start else None,
                "sm_start": sm_start, "sm_end": sm_end,
                "requested_gap_us": requested_gap_us,
                "observed_gap_us": (points[0][1] - load_end_ns) / 1000,
                "position": position,
            })
        return rows


def idle(args, clock, operations):
    load = Replay(clock, [[operations["gemm"]]], 48)
    burst = Burst(clock, operations["gemm"], groups=args.burst_groups)
    gaps_us = args.gaps_us
    rows = []
    for trial in range(args.repeats):
        for index, gap_us in enumerate(gaps_us):
            phase = f"{trial:02d}-{index:02d}-{gap_us}us"
            conditioning = load.measure_for(queue=4, seconds=args.seconds, phase=phase)
            rows.extend({
                **row, "requested_gap_us": None, "observed_gap_us": None, "position": None,
            } for row in conditioning)
            if gap_us:
                time.sleep(gap_us * 1e-6)
            rows.extend(burst.measure(phase=phase, requested_gap_us=gap_us,
                                      load_end_ns=conditioning[-1]["gpu_end_ns"]))
    return rows


def duty(args, clock, operations):
    graph = Replay(clock, [[operations["gemm"]]], 16)
    rows = []
    for index, gap_us in enumerate([0, 400, 1800, 0, 6000, 10000, 0]):
        phase = f"{index:02d}-{gap_us}us"
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            rows.append({"phase": phase, **graph.measure(1), "requested_gap_us": gap_us})
            if gap_us:
                time.sleep(gap_us * 1e-6)
    return rows


def host_overlap(args, clock, operations):
    gemm = Replay(clock, [[operations["gemm"]]], 32)
    graphs = {
        "baseline-start": gemm,
        "h2d": Replay(clock, [[operations["h2d"]]], 16),
        "gemm-h2d": Replay(clock, [[operations["gemm"]], [operations["h2d"]]], 16),
        "baseline-middle": gemm,
        "d2h": Replay(clock, [[operations["d2h"]]], 16),
        "gemm-d2h": Replay(clock, [[operations["gemm"]], [operations["d2h"]]], 16),
        "baseline-end": gemm,
    }
    rows = []
    for phase, graph in graphs.items():
        rows.extend(graph.measure_for(queue=4, seconds=args.seconds, phase=phase))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["isolated", "idle", "duty", "host"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--burst-groups", type=int, default=8)
    parser.add_argument("--gaps-us", type=int, nargs="+", default=[0, 100, 1000, 0, 10000, 59000, 0])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(749)
    names = {
        "isolated": LOCAL_OPERATIONS, "idle": ("gemm",), "duty": ("gemm",),
        "host": ("gemm", "h2d", "d2h"),
    }[args.mode]
    operations = {name: LOCAL_OPERATIONS[name]() for name in names}
    torch.cuda.synchronize()
    clock = Clock()
    properties = torch.cuda.get_device_properties(0)
    metadata = {
        "mode": args.mode, "node": socket.gethostname(), "pci_bus": clock.pci_bus.value.decode(),
        "uuid": str(properties.uuid), "gpu": properties.name, "job_id": os.environ.get("SLURM_JOB_ID"),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "seed": 749,
        "seconds_per_phase": args.seconds, "repeats": args.repeats, "operations": list(names),
        "burst_groups": args.burst_groups, "gaps_us": args.gaps_us if args.mode == "idle" else None,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    telemetry = Telemetry(clock.pci_bus.value)
    telemetry.start(args.output / "telemetry.csv")
    try:
        benchmark = {"isolated": isolated, "idle": idle, "duty": duty, "host": host_overlap}[args.mode]
        rows = benchmark(args, clock, operations)
    finally:
        telemetry.close()
    write_rows(args.output / "timing.csv", rows)
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
