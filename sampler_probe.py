"""Measure whether an SM clock sampler changes the schedule it observes."""

import argparse
import json
import os
from pathlib import Path
import socket
from statistics import median
import time

import torch

from clock_sampler import ClockSampler, clock_window
from gpu_clock import Clock
from replay import Replay, write_rows
from telemetry import Telemetry
from workloads import LOCAL_OPERATIONS


def phase(graph, sampler, *, name, seconds):
    deadline = time.monotonic() + seconds
    rows = []
    last_samples = []
    while time.monotonic() < deadline:
        if sampler:
            row, sm, last_samples = sampler.measure(graph, 4)
            window = clock_window(last_samples, row["gpu_start_ns"], row["gpu_end_ns"])
            intervals = window["sample_intervals_ns"]
        else:
            row = graph.measure(4)
            sm = None
            window = {}
            intervals = []
        rows.append({
            "phase": name, **row, "sampler_sm": sm,
            "sampler_mhz": window.get("clock_mhz"), "coverage": window.get("coverage"),
            "sample_median_ns": median(intervals) if intervals else None,
            "sample_max_ns": max(intervals) if intervals else None,
        })
    return rows, last_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(749)
    mixed = ["gemm", "norm", "gemm", "hbm_copy", "attention", "elementwise"]
    operations = {name: LOCAL_OPERATIONS[name]() for name in sorted(set(mixed))}
    torch.cuda.synchronize()
    clock = Clock()
    sampler = ClockSampler(clock)
    properties = torch.cuda.get_device_properties(0)
    info = {
        "job_id": os.environ.get("SLURM_JOB_ID"), "node": socket.gethostname(),
        "uuid": str(properties.uuid), "gpu": properties.name, "torch": torch.__version__,
        "delay_ns": sampler.delay_ns, "seed": 749, "seconds_per_phase": args.seconds,
    }
    (args.output / "metadata.json").write_text(json.dumps(info, indent=2) + "\n")
    graphs = {
        "dense": Replay(clock, [[operations["gemm"]]], 32),
        "mixed": Replay(clock, [[operations[key] for key in mixed]], 10),
    }
    telemetry = Telemetry(clock.pci_bus.value)
    telemetry.start(args.output / "telemetry.csv")
    rows = []
    try:
        for workload, graph in graphs.items():
            for index, enabled in enumerate([False, True, False, True, False]):
                name = f"{workload}-{index:02d}-{'on' if enabled else 'off'}"
                part, samples = phase(graph, sampler if enabled else None, name=name, seconds=args.seconds)
                rows.extend(part)
                if samples:
                    (args.output / f"{name}.json").write_text(json.dumps({
                        "timing": part[-1], "samples": samples,
                    }) + "\n")
            write_rows(args.output / "timing.csv", rows)
    finally:
        telemetry.close()
    print(json.dumps(info))


if __name__ == "__main__":
    main()
